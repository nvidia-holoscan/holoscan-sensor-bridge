/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "control_event_ring.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <tuple>

#include <fmt/format.h>

#include <hololink/module/logging.hpp>

namespace hololink::module::core_pcie {

namespace regs = ::hololink::pcie;

namespace {
    uint32_t be32(const uint8_t* p)
    {
        return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16)
            | (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
    }
} // namespace

ControlEventRing::ControlEventRing(PcieEndpointInterface& endpoint, Handler handler)
    : endpoint_(endpoint)
    , handler_(std::move(handler))
{
}

ControlEventRing::~ControlEventRing()
{
    stop();
}

bool ControlEventRing::decode(const uint8_t* slot, Record& record)
{
    const uint32_t active = be32(slot);
    if (active == 0) {
        return false;
    }
    record.interrupt_active = active;
    record.interrupt_state = be32(slot + 4);
    uint64_t seconds = 0;
    for (int i = 0; i < 6; i++) {
        seconds = (seconds << 8) | slot[8 + i];
    }
    record.timestamp_s = seconds;
    record.timestamp_ns = be32(slot + 14);
    return true;
}

void ControlEventRing::write_word(uint32_t offset, uint32_t value, const char* name)
{
    const auto status = endpoint_.bar_write32(offset, value);
    if (status != PcieEndpointInterface::Status::SUCCESS) {
        throw std::runtime_error(fmt::format(
            "ControlEventRing: writing {} (BAR0 {:#x}) = {:#x} failed: {}", name, offset, value,
            to_string(status)));
    }
}

uint32_t ControlEventRing::read_word(uint32_t offset, const char* name)
{
    uint32_t value = 0;
    const auto status = endpoint_.bar_read32(offset, value);
    if (status != PcieEndpointInterface::Status::SUCCESS) {
        throw std::runtime_error(fmt::format(
            "ControlEventRing: reading {} (BAR0 {:#x}) failed: {}", name, offset, to_string(status)));
    }
    return value;
}

void ControlEventRing::copy_slot(uint32_t slot, uint8_t* out) const
{
    // The FPGA writes the slot by DMA; read it through a volatile view so the compiler
    // re-reads it on every drain, after the acquire that the interrupt wait implies.
    const volatile uint8_t* source
        = static_cast<const volatile uint8_t*>(region_.cpu) + static_cast<size_t>(slot) * STRIDE;
    std::atomic_thread_fence(std::memory_order_acquire);
    for (uint32_t i = 0; i < RECORD_BYTES; i++) {
        out[i] = source[i];
    }
}

void ControlEventRing::clear_slot(uint32_t slot)
{
    volatile uint8_t* target = static_cast<volatile uint8_t*>(region_.cpu) + static_cast<size_t>(slot) * STRIDE;
    for (uint32_t i = 0; i < STRIDE; i++) {
        target[i] = 0;
    }
    std::atomic_thread_fence(std::memory_order_release);
}

void ControlEventRing::program_endpoint()
{
    // Destination first, enable last: the FPGA must never see MSIX_ENABLE with a stale
    // address.
    write_word(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO, static_cast<uint32_t>(region_.iova & 0xFFFFFFFFull),
        "CTRL_BUS_EVT_MEMWR_ADDR_LO");
    write_word(regs::CTRL_BUS_EVT_MEMWR_ADDR_HI, static_cast<uint32_t>(region_.iova >> 32),
        "CTRL_BUS_EVT_MEMWR_ADDR_HI");
    write_word(regs::CTRL_BUS_EVT_PCIE_CTRL,
        (endpoint_.requester_id() & regs::CTRL_BUS_EVT_PCIE_CTRL_REQUESTER_ID_MASK)
            | regs::CTRL_BUS_EVT_PCIE_CTRL_MSIX_ENABLE_MASK,
        "CTRL_BUS_EVT_PCIE_CTRL");
}

void ControlEventRing::disarm_endpoint()
{
    write_word(regs::CTRL_BUS_EVT_PCIE_CTRL, 0, "CTRL_BUS_EVT_PCIE_CTRL");
    write_word(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO, 0, "CTRL_BUS_EVT_MEMWR_ADDR_LO");
    write_word(regs::CTRL_BUS_EVT_MEMWR_ADDR_HI, 0, "CTRL_BUS_EVT_MEMWR_ADDR_HI");
}

void ControlEventRing::acknowledge(uint32_t interrupt_active)
{
    // CLEAR is edge-triggered per bit: write the mask, wait for ACTIVE_EVENTS to drop it,
    // then write 0 so the next acknowledge is an edge again. Until the bits drop the FPGA
    // holds them active and records nothing new for them.
    if (interrupt_active == 0) {
        return;
    }
    write_word(regs::CTRL_BUS_EVT_CLEAR, interrupt_active, "CTRL_BUS_EVT_CLEAR");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ACK_TIMEOUT_MS);
    while (read_word(regs::CTRL_BUS_EVT_ACTIVE_EVENTS, "CTRL_BUS_EVT_ACTIVE_EVENTS") & interrupt_active) {
        if (std::chrono::steady_clock::now() >= deadline) {
            acknowledge_timeouts_++;
            HSB_LOG_ERROR("ControlEventRing: ACTIVE_EVENTS still shows {:#x} {} ms after CLEAR on {}; "
                          "the endpoint is not acknowledging control events",
                interrupt_active, ACK_TIMEOUT_MS, endpoint_.bdf());
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    write_word(regs::CTRL_BUS_EVT_CLEAR, 0, "CTRL_BUS_EVT_CLEAR");
}

void ControlEventRing::start()
{
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (running_) {
        return;
    }
    // running_ is also cleared by a worker that exited on its own (an MSI-X wait failure),
    // which leaves the thread joinable and the ring, the vector enable and the endpoint
    // programming in place. Reclaim all of that before arming again.
    release_locked();
    const PcieIdentity id = endpoint_.identity();
    if (VECTOR >= id.num_msix_vectors) {
        throw std::runtime_error(fmt::format(
            "ControlEventRing: MSI-X vector {} (control events) is not allocated on {} ({} of {} "
            "advertised vectors allocated); control events cannot be delivered",
            VECTOR, endpoint_.bdf(), id.num_msix_vectors, id.num_msix_vectors_advertised));
    }
    auto status = endpoint_.dma_alloc(RING_BYTES, region_);
    if (status != PcieEndpointInterface::Status::SUCCESS) {
        throw std::runtime_error(fmt::format(
            "ControlEventRing: could not allocate the {}-byte control-event ring on {}: {}",
            RING_BYTES, endpoint_.bdf(), to_string(status)));
    }
    try {
        std::memset(region_.cpu, 0, region_.size);
        have_consumer_ = false;
        consumer_ = 0;
        events_ = 0;
        interrupts_ = 0;
        acknowledge_timeouts_ = 0;
        // Anything still active from a previous owner is acknowledged before we arm, so the
        // first record we see is one raised for us.
        acknowledge(read_word(regs::CTRL_BUS_EVT_ACTIVE_EVENTS, "CTRL_BUS_EVT_ACTIVE_EVENTS"));
        status = endpoint_.msix_enable(VECTOR, true);
        if (status != PcieEndpointInterface::Status::SUCCESS) {
            throw std::runtime_error(fmt::format(
                "ControlEventRing: could not enable MSI-X vector {} on {}: {}", VECTOR, endpoint_.bdf(),
                to_string(status)));
        }
        vector_enabled_ = true;
        // Baseline the interrupt count before the endpoint can raise one.
        uint32_t count = 0;
        status = endpoint_.msix_wait(VECTOR, 0, 0, count);
        if (status != PcieEndpointInterface::Status::SUCCESS && status != PcieEndpointInterface::Status::TIMEOUT) {
            throw std::runtime_error(fmt::format(
                "ControlEventRing: could not baseline MSI-X vector {} on {}: {}", VECTOR, endpoint_.bdf(),
                to_string(status)));
        }
        last_count_ = count;
        program_endpoint();
    } catch (...) {
        if (vector_enabled_) {
            endpoint_.msix_enable(VECTOR, false);
            vector_enabled_ = false;
        }
        endpoint_.dma_free(region_);
        throw;
    }
    stop_ = false;
    running_ = true;
    thread_ = std::thread(&ControlEventRing::thread_main, this);
    HSB_LOG_INFO("ControlEventRing: armed on {}: ring iova={:#x} ({} slots of {} bytes), MSI-X vector {}",
        endpoint_.bdf(), region_.iova, ENTRIES, STRIDE, VECTOR);
}

void ControlEventRing::stop()
{
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    release_locked();
}

void ControlEventRing::release_locked()
{
    if (thread_.joinable()) {
        stop_ = true;
        thread_.join();
    }
    running_ = false;
    if (region_.cpu) {
        try {
            disarm_endpoint();
        } catch (const std::exception& e) {
            HSB_LOG_WARN("ControlEventRing: could not disarm the endpoint: {}", e.what());
        }
    }
    if (vector_enabled_) {
        endpoint_.msix_enable(VECTOR, false);
        vector_enabled_ = false;
    }
    if (region_.cpu) {
        endpoint_.dma_free(region_);
        HSB_LOG_DEBUG("ControlEventRing: released on {} after {} events / {} interrupts", endpoint_.bdf(),
            events_.load(), interrupts_.load());
    }
}

void ControlEventRing::reprogram()
{
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (!running_) {
        return;
    }
    program_endpoint();
    HSB_LOG_INFO("ControlEventRing: re-armed on {} after reset", endpoint_.bdf());
}

bool ControlEventRing::synchronize()
{
    // The FPGA's write pointer is wherever the last owner left it, not slot 0: the first
    // time a record shows up, start consuming at the oldest valid record in the ring.
    bool found = false;
    uint64_t oldest_s = 0;
    uint32_t oldest_ns = 0;
    uint32_t oldest_slot = 0;
    uint8_t bytes[RECORD_BYTES];
    for (uint32_t slot = 0; slot < ENTRIES; slot++) {
        copy_slot(slot, bytes);
        Record record;
        if (!decode(bytes, record)) {
            continue;
        }
        if (!found || std::tie(record.timestamp_s, record.timestamp_ns) < std::tie(oldest_s, oldest_ns)) {
            found = true;
            oldest_s = record.timestamp_s;
            oldest_ns = record.timestamp_ns;
            oldest_slot = slot;
        }
    }
    if (!found) {
        return false;
    }
    consumer_ = oldest_slot;
    have_consumer_ = true;
    HSB_LOG_DEBUG("ControlEventRing: synchronized at slot {}", consumer_);
    return true;
}

void ControlEventRing::drain()
{
    uint8_t bytes[RECORD_BYTES];
    while (!stop_) {
        if (!have_consumer_ && !synchronize()) {
            return;
        }
        copy_slot(consumer_, bytes);
        Record record;
        if (!decode(bytes, record)) {
            return;
        }
        clear_slot(consumer_);
        try {
            acknowledge(record.interrupt_active);
        } catch (const std::exception& e) {
            HSB_LOG_ERROR("ControlEventRing: acknowledge failed: {}", e.what());
        }
        consumer_ = (consumer_ + 1) % ENTRIES;
        events_++;
        HSB_LOG_TRACE("ControlEventRing: event active={:#x} state={:#x} timestamp={}.{:09}",
            record.interrupt_active, record.interrupt_state, record.timestamp_s, record.timestamp_ns);
        try {
            handler_(record);
        } catch (const std::exception& e) {
            HSB_LOG_ERROR("ControlEventRing: handler exception: {}", e.what());
        } catch (...) {
            HSB_LOG_ERROR("ControlEventRing: handler unknown exception");
        }
    }
}

void ControlEventRing::thread_main()
{
    HSB_LOG_TRACE("ControlEventRing: thread starting on {}", endpoint_.bdf());
    while (!stop_) {
        uint32_t count = last_count_;
        const auto status = endpoint_.msix_wait(VECTOR, WAIT_MS, last_count_, count);
        if (status == PcieEndpointInterface::Status::SUCCESS) {
            interrupts_ += static_cast<uint32_t>(count - last_count_);
            last_count_ = count;
            drain();
            continue;
        }
        if (status == PcieEndpointInterface::Status::TIMEOUT) {
            // Nothing signalled. A record can still be sitting in the ring if an interrupt
            // was lost (the vector was briefly masked, say); one cheap look keeps the ring
            // from stalling behind it.
            drain();
            continue;
        }
        // Never throw out of a thread body; losing event delivery is not worth the process.
        HSB_LOG_ERROR("ControlEventRing: MSI-X wait on vector {} failed ({}); control events stop "
                      "being delivered on {}",
            VECTOR, to_string(status), endpoint_.bdf());
        break;
    }
    running_ = false;
    HSB_LOG_TRACE("ControlEventRing: thread exiting");
}

} // namespace hololink::module::core_pcie
