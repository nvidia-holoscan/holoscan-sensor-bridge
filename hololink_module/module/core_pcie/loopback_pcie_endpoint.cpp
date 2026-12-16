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

// In-memory BAR0 model; BAR-only port of hsb_pcie/driver/src/cpnxversa_100/loopback_pcie.cpp.

#include "loopback_pcie_endpoint.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "pcie_regs.hpp"

namespace hololink::module::core_pcie {

namespace {
    // Plausible stand-ins so identity validation and the smoke paths behave like hardware.
    constexpr uint32_t LOOPBACK_HSB_DATE = 20260219u;
    constexpr uint32_t LOOPBACK_MSIX_VECTORS = 72u;

    /// (bus << 8) | devfn from "DDDD:BB:DD.F"; 0 when the string does not parse.
    uint16_t requester_id_from_bdf(const std::string& bdf)
    {
        unsigned domain = 0, bus = 0, device = 0, function = 0;
        if (std::sscanf(bdf.c_str(), "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4) {
            return 0;
        }
        return static_cast<uint16_t>(((bus & 0xFFu) << 8) | ((device & 0x1Fu) << 3) | (function & 0x7u));
    }
} // namespace

const char* to_string(PcieEndpointInterface::Status status)
{
    switch (status) {
    case PcieEndpointInterface::Status::SUCCESS:
        return "SUCCESS";
    case PcieEndpointInterface::Status::INVALID_ADDRESS:
        return "INVALID_ADDRESS";
    case PcieEndpointInterface::Status::READ_FAILED:
        return "READ_FAILED";
    case PcieEndpointInterface::Status::WRITE_FAILED:
        return "WRITE_FAILED";
    case PcieEndpointInterface::Status::NOT_ATTACHED:
        return "NOT_ATTACHED";
    case PcieEndpointInterface::Status::INVALID_VECTOR:
        return "INVALID_VECTOR";
    case PcieEndpointInterface::Status::TIMEOUT:
        return "TIMEOUT";
    case PcieEndpointInterface::Status::FAILED:
        return "FAILED";
    case PcieEndpointInterface::Status::UNSUPPORTED:
        return "UNSUPPORTED";
    }
    return "UNKNOWN";
}

void LoopbackPcieEndpoint::set_msix_vectors(uint32_t allocated, uint32_t advertised)
{
    std::lock_guard<std::mutex> lock(mutex_);
    identity_.num_msix_vectors = allocated;
    identity_.num_msix_vectors_advertised = advertised;
}

LoopbackPcieEndpoint::LoopbackPcieEndpoint(uint32_t minor, std::string bdf)
{
    identity_.minor = minor;
    identity_.bdf = std::move(bdf);
    identity_.requester_id = requester_id_from_bdf(identity_.bdf);
    identity_.num_msix_vectors = LOOPBACK_MSIX_VECTORS;
    identity_.num_msix_vectors_advertised = LOOPBACK_MSIX_VECTORS;
    identity_.bar0_len = BAR0_LEN;
    seed_identity();
}

void LoopbackPcieEndpoint::seed_identity()
{
    using namespace hololink::pcie;
    registers_[HSB_VER] = REG_MAP_VERSION;
    registers_[HSB_DATE] = LOOPBACK_HSB_DATE;
    registers_[HSB_STAT] = HSB_MAGIC_EXPECT;
    // The board arrives already provisioned with the module UUID (plan decision 3); the
    // registers stay writable so program_uuid round-trips here as on hardware.
    for (size_t i = 0; i < 4; i++) {
        registers_[UUID_REGS[i]] = uuid_to_word(CPNXVERSA_100_MODULE_UUID, i * 4);
    }
}

bool LoopbackPcieEndpoint::open()
{
    std::scoped_lock<std::mutex> lock(mutex_);
    open_ = true;
    return true;
}

void LoopbackPcieEndpoint::close()
{
    std::scoped_lock<std::mutex> lock(mutex_);
    open_ = false;
    // Wake anything parked in msix_wait(), as the driver does on remove.
    msix_cv_.notify_all();
}

PcieIdentity LoopbackPcieEndpoint::identity() const
{
    using namespace hololink::pcie;
    std::scoped_lock<std::mutex> lock(mutex_);
    identity_.hsb_version = read_register(HSB_VER);
    identity_.hsb_date = read_register(HSB_DATE);
    identity_.hsb_status = read_register(HSB_STAT);
    for (size_t i = 0; i < 4; i++) {
        uuid_from_word(read_register(UUID_REGS[i]), identity_.uuid, i * 4);
    }
    identity_.flags = 0;
    if (identity_.hsb_version != 0 && identity_.hsb_version != 0xFFFFFFFFu) {
        identity_.flags |= IDENTITY_VERSION_VALID;
    }
    if (identity_.hsb_status == HSB_MAGIC_EXPECT) {
        identity_.flags |= IDENTITY_MAGIC_VALID;
    }
    bool uuid_nonzero = false;
    for (uint8_t byte : identity_.uuid) {
        uuid_nonzero |= (byte != 0);
    }
    if (uuid_nonzero) {
        identity_.flags |= IDENTITY_UUID_VALID;
    }
    return identity_;
}

uint32_t LoopbackPcieEndpoint::read_register(uint32_t offset) const
{
    auto it = registers_.find(offset);
    return it == registers_.end() ? 0u : it->second;
}

void LoopbackPcieEndpoint::write_register(uint32_t offset, uint32_t value)
{
    using namespace hololink::pcie;
    const uint32_t previous = read_register(offset);
    registers_[offset] = value;
    // Control-event block: a CLEAR write drops the named bits from ACTIVE_EVENTS (the
    // register is edge-triggered per bit; the trailing zero write re-arms it), and a level
    // change on SW_EVENT is an event input like any other -- recorded when its edge is
    // enabled in RISING / FALLING, exactly what the FPGA's self-test exercises.
    if (offset == CTRL_BUS_EVT_CLEAR && value != 0) {
        registers_[CTRL_BUS_EVT_ACTIVE_EVENTS] = read_register(CTRL_BUS_EVT_ACTIVE_EVENTS) & ~value;
    }
    if (offset == CTRL_BUS_EVT_SW_EVENT && ((value ^ previous) & 1u)) {
        const uint32_t bit = 1u << CTRL_BUS_EVT_SW_EVENT_BIT;
        const bool rising = (value & 1u) != 0;
        const uint32_t enabled = rising ? read_register(CTRL_BUS_EVT_RISING) : read_register(CTRL_BUS_EVT_FALLING);
        if (enabled & bit) {
            struct timespec now { };
            ::clock_gettime(CLOCK_REALTIME, &now);
            raise_control_event_locked(bit, rising ? bit : 0u, static_cast<uint64_t>(now.tv_sec),
                static_cast<uint32_t>(now.tv_nsec));
        }
    }

    // Model just enough of the I2C controller that a host driver polling for completion
    // makes progress: a START write completes immediately, and the trailing zero write
    // returns the controller to idle.
    if (offset == I2C_CTRL_BASE + I2C_CONTROL) {
        registers_[I2C_CTRL_BASE + I2C_STATUS]
            = (value & I2C_CONTROL_START_MASK) ? I2C_STATUS_DONE_MASK : 0u;
    }
}

PcieEndpointInterface::Status LoopbackPcieEndpoint::bar_read32(uint32_t offset, uint32_t& value)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    if (!valid_offset(offset)) {
        return Status::INVALID_ADDRESS;
    }
    value = read_register(offset);
    return Status::SUCCESS;
}

PcieEndpointInterface::Status LoopbackPcieEndpoint::bar_write32(uint32_t offset, uint32_t value)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    if (!valid_offset(offset)) {
        return Status::INVALID_ADDRESS;
    }
    write_register(offset, value);
    return Status::SUCCESS;
}

uint32_t LoopbackPcieEndpoint::peek(uint32_t offset) const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return read_register(offset);
}

void LoopbackPcieEndpoint::poke(uint32_t offset, uint32_t value)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    registers_[offset] = value;
}

bool LoopbackPcieEndpoint::has_register(uint32_t offset) const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return registers_.find(offset) != registers_.end();
}

size_t LoopbackPcieEndpoint::register_count() const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return registers_.size();
}

void LoopbackPcieEndpoint::reset_registers()
{
    std::scoped_lock<std::mutex> lock(mutex_);
    registers_.clear();
    seed_identity();
}

// ---- host DMA memory and MSI-X -------------------------------------------------------------

PcieEndpointInterface::Status LoopbackPcieEndpoint::dma_alloc(size_t size, HostDmaRegion& region)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    if (size == 0) {
        return Status::FAILED;
    }
    const size_t rounded = (size + 4095u) & ~size_t { 4095u };
    const uint64_t handle = next_dma_handle_++;
    auto memory = std::make_unique<std::vector<uint8_t>>(rounded, uint8_t { 0 });
    // A stand-in device address: distinct per allocation, above 4 GiB like a real IOVA.
    const uint64_t iova = 0x7f'0000'0000ull + handle * 0x10'0000ull;
    region.iova = iova;
    region.handle = handle;
    region.cpu = memory->data();
    region.size = rounded;
    dma_iova_[handle] = iova;
    dma_[handle] = std::move(memory);
    return Status::SUCCESS;
}

PcieEndpointInterface::Status LoopbackPcieEndpoint::dma_free(HostDmaRegion& region)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    const bool known = dma_.erase(region.handle) != 0;
    dma_iova_.erase(region.handle);
    region = HostDmaRegion {};
    return known ? Status::SUCCESS : Status::FAILED;
}

PcieEndpointInterface::Status LoopbackPcieEndpoint::msix_enable(uint32_t vector, bool enable)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    if (vector >= identity_.num_msix_vectors || vector >= vectors_.size()) {
        return Status::INVALID_VECTOR;
    }
    vectors_[vector].enabled = enable;
    return Status::SUCCESS;
}

PcieEndpointInterface::Status LoopbackPcieEndpoint::msix_wait(uint32_t vector, uint32_t timeout_ms,
    uint32_t last_count, uint32_t& count)
{
    std::unique_lock<std::mutex> lock(mutex_);
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    if (vector >= identity_.num_msix_vectors || vector >= vectors_.size()) {
        return Status::INVALID_VECTOR;
    }
    // Waiting implies wanting the interrupt, as in the driver.
    vectors_[vector].enabled = true;
    const auto fired = [&] { return vectors_[vector].count != last_count || !open_; };
    if (timeout_ms != 0 && !fired()) {
        msix_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), fired);
    }
    count = vectors_[vector].count;
    if (!open_) {
        return Status::NOT_ATTACHED;
    }
    return count != last_count ? Status::SUCCESS : Status::TIMEOUT;
}

// ---- control-event model -------------------------------------------------------------------

std::vector<uint8_t>* LoopbackPcieEndpoint::ring_locked()
{
    using namespace hololink::pcie;
    const uint64_t iova = (static_cast<uint64_t>(read_register(CTRL_BUS_EVT_MEMWR_ADDR_HI)) << 32)
        | read_register(CTRL_BUS_EVT_MEMWR_ADDR_LO);
    for (const auto& [handle, region_iova] : dma_iova_) {
        if (region_iova == iova) {
            auto it = dma_.find(handle);
            if (it != dma_.end() && it->second->size() >= CTRL_BUS_EVT_RING_BYTES) {
                return it->second.get();
            }
        }
    }
    return nullptr;
}

bool LoopbackPcieEndpoint::raise_control_event_locked(uint32_t interrupt_active, uint32_t interrupt_state,
    uint64_t timestamp_s, uint32_t timestamp_ns)
{
    using namespace hololink::pcie;
    if ((read_register(CTRL_BUS_EVT_PCIE_CTRL) & CTRL_BUS_EVT_PCIE_CTRL_MSIX_ENABLE_MASK) == 0) {
        return false;
    }
    std::vector<uint8_t>* ring = ring_locked();
    if (!ring) {
        return false;
    }
    // The record, big-endian, as the Ethernet event datagram lays it out.
    uint8_t* slot = ring->data() + static_cast<size_t>(event_producer_) * CTRL_BUS_EVT_RECORD_STRIDE;
    std::memset(slot, 0, CTRL_BUS_EVT_RECORD_STRIDE);
    const auto put32 = [](uint8_t* p, uint32_t v) {
        p[0] = static_cast<uint8_t>(v >> 24);
        p[1] = static_cast<uint8_t>(v >> 16);
        p[2] = static_cast<uint8_t>(v >> 8);
        p[3] = static_cast<uint8_t>(v);
    };
    put32(slot + 4, interrupt_state);
    for (int i = 0; i < 6; i++) {
        slot[8 + i] = static_cast<uint8_t>(timestamp_s >> (8 * (5 - i)));
    }
    put32(slot + 14, timestamp_ns);
    // The active word last: a consumer that sees it non-zero sees the whole record.
    put32(slot, interrupt_active);
    event_producer_ = (event_producer_ + 1) % CTRL_BUS_EVT_RING_ENTRIES;
    events_raised_++;
    registers_[CTRL_BUS_EVT_ACTIVE_EVENTS] = read_register(CTRL_BUS_EVT_ACTIVE_EVENTS) | interrupt_active;
    vectors_[MSIX_CONTROL_EVENT_VECTOR].count++;
    msix_cv_.notify_all();
    return true;
}

bool LoopbackPcieEndpoint::raise_control_event(uint32_t interrupt_active, uint32_t interrupt_state,
    uint64_t timestamp_s, uint32_t timestamp_ns)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return raise_control_event_locked(interrupt_active, interrupt_state, timestamp_s, timestamp_ns);
}

void LoopbackPcieEndpoint::set_control_event_producer(uint32_t slot)
{
    std::scoped_lock<std::mutex> lock(mutex_);
    event_producer_ = slot % hololink::pcie::CTRL_BUS_EVT_RING_ENTRIES;
}

uint32_t LoopbackPcieEndpoint::control_event_producer() const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return event_producer_;
}

uint32_t LoopbackPcieEndpoint::control_events_raised() const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return events_raised_;
}

bool LoopbackPcieEndpoint::msix_enabled(uint32_t vector) const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return vector < vectors_.size() && vectors_[vector].enabled;
}

uint32_t LoopbackPcieEndpoint::msix_count(uint32_t vector) const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return vector < vectors_.size() ? vectors_[vector].count : 0u;
}

std::vector<uint8_t> LoopbackPcieEndpoint::dma_read(uint64_t iova, size_t offset, size_t length) const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    for (const auto& [handle, region_iova] : dma_iova_) {
        if (region_iova != iova) {
            continue;
        }
        auto it = dma_.find(handle);
        if (it == dma_.end() || offset + length > it->second->size()) {
            break;
        }
        return std::vector<uint8_t>(it->second->begin() + offset, it->second->begin() + offset + length);
    }
    return {};
}

size_t LoopbackPcieEndpoint::dma_regions() const
{
    std::scoped_lock<std::mutex> lock(mutex_);
    return dma_.size();
}

} // namespace hololink::module::core_pcie
