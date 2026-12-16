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

#ifndef HOLOLINK_MODULE_CORE_PCIE_CONTROL_EVENT_RING_HPP
#define HOLOLINK_MODULE_CORE_PCIE_CONTROL_EVENT_RING_HPP

/**
 * @file
 * @brief The control-event ring: how a CertusPro-NX Versa endpoint delivers HSB control
 * events (GPIO edges, SIF frame start / end, the software event) over PCIe.
 *
 * On an Ethernet HSB the FPGA sends one UDP datagram per event to the host port
 * Hololink::start() programmed into CTRL_EVT_HOST_UDP_PORT, and Hololink::async_event_thread
 * parses it and calls the registered AsyncEventListeners. On this endpoint the same block
 * (ctrl_bus_evt, BAR0 0x200) writes the same 18 bytes -- active mask, state, 48-bit seconds,
 * nanoseconds -- as a record into a host ring at CTRL_BUS_EVT_MEMWR_ADDR (one 128-byte slot
 * per event, 32 slots, the FPGA's write pointer wrapping), and raises MSI-X vector 0 when
 * CTRL_BUS_EVT_PCIE_CTRL carries the requester id and MSIX_ENABLE. This class owns that
 * ring: a coherent DMA allocation from the driver, the endpoint programming, the vector-0
 * enable, a thread parked in HL_PCIE_IOC_MSIX_WAIT, and the acknowledge handshake
 * (CTRL_BUS_EVT_CLEAR, then ACTIVE_EVENTS drops the bits, then CLEAR = 0). Every record is
 * handed to the owner's handler -- PcieHololink forwards it to
 * Hololink::dispatch_async_event, so listeners see exactly what they see on Ethernet.
 *
 * It writes only the three ring words (MEMWR_ADDR_LO / _HI, PCIE_CTRL) and CLEAR, straight
 * on the endpoint rather than through the register seam: those offsets are the Ethernet
 * host-address words in the HSB map, which the address policy keeps host-side so
 * configure_hsb()'s broadcast MAC / IP / port never lands on them. RISING / FALLING (which
 * events are recorded) stay the SDK's: configure_apb_event() writes them through the seam
 * and the policy forwards them.
 */

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

#include "pcie_endpoint_interface.hpp"
#include "pcie_regs.hpp"

namespace hololink::module::core_pcie {

class ControlEventRing {
public:
    /// One event record, the words of the Ethernet event datagram.
    struct Record {
        uint32_t interrupt_active { 0 }; ///< events that fired, one bit per Hololink::Event
        uint32_t interrupt_state { 0 }; ///< level of every event input when they fired
        uint64_t timestamp_s { 0 }; ///< FPGA time, 48-bit seconds
        uint32_t timestamp_ns { 0 };
    };
    using Handler = std::function<void(const Record&)>;

    static constexpr uint32_t VECTOR = ::hololink::pcie::MSIX_CONTROL_EVENT_VECTOR;
    static constexpr uint32_t RING_BYTES = ::hololink::pcie::CTRL_BUS_EVT_RING_BYTES;
    static constexpr uint32_t STRIDE = ::hololink::pcie::CTRL_BUS_EVT_RECORD_STRIDE;
    static constexpr uint32_t ENTRIES = ::hololink::pcie::CTRL_BUS_EVT_RING_ENTRIES;
    static constexpr uint32_t RECORD_BYTES = ::hololink::pcie::CTRL_BUS_EVT_RECORD_BYTES;
    /// How long one MSIX_WAIT sleeps before the thread re-checks stop(); also how long
    /// stop() may take to join.
    static constexpr unsigned WAIT_MS = 100;
    /// How long acknowledge() waits for ACTIVE_EVENTS to drop a bit after CLEAR.
    static constexpr unsigned ACK_TIMEOUT_MS = 1000;

    /// `handler` runs on the ring's thread, once per record, in ring order.
    ControlEventRing(PcieEndpointInterface& endpoint, Handler handler);
    ~ControlEventRing();
    ControlEventRing(const ControlEventRing&) = delete;
    ControlEventRing& operator=(const ControlEventRing&) = delete;

    /**
     * @brief Allocate the ring, acknowledge anything stale, enable vector 0, program the
     * endpoint and start the thread. The endpoint must be open.
     * @throws std::runtime_error when vector 0 is not allocated on this endpoint, the
     *      driver refuses the allocation or the vector, or a ring word does not write.
     */
    void start();
    /// Stop the thread, disarm the endpoint (PCIE_CTRL = 0, MEMWR_ADDR = 0), disable
    /// vector 0 and free the ring. Idempotent; safe before start().
    void stop();
    /// Re-program the ring words after the design was reset (SYS_RST clears them); the
    /// thread, the allocation and the vector enable survive the reset.
    void reprogram();

    bool running() const { return running_; }
    /// Records delivered to the handler since start().
    uint64_t events() const { return events_; }
    /// Interrupts the thread has consumed since start().
    uint64_t interrupts() const { return interrupts_; }
    /// Times acknowledge() gave up waiting for ACTIVE_EVENTS to clear.
    uint64_t acknowledge_timeouts() const { return acknowledge_timeouts_; }
    /// Device address of slot 0; 0 before start().
    uint64_t iova() const { return region_.iova; }

    /// Decode one slot. False (and `record` untouched) when its active word is zero, i.e.
    /// the FPGA has not written it (or it was consumed and zeroed).
    static bool decode(const uint8_t* slot, Record& record);

private:
    void program_endpoint();
    void disarm_endpoint();
    void write_word(uint32_t offset, uint32_t value, const char* name);
    uint32_t read_word(uint32_t offset, const char* name);
    void acknowledge(uint32_t interrupt_active);
    bool synchronize();
    void drain();
    void thread_main();
    /// Join the worker (running or already exited), disarm the endpoint, disable the vector
    /// and free the ring, whichever of them exist. Caller holds lifecycle_mutex_.
    void release_locked();
    void copy_slot(uint32_t slot, uint8_t* out) const;
    void clear_slot(uint32_t slot);

    PcieEndpointInterface& endpoint_;
    Handler handler_;
    PcieEndpointInterface::HostDmaRegion region_;
    std::thread thread_;
    std::atomic<bool> stop_ { false };
    std::atomic<bool> running_ { false };
    bool vector_enabled_ { false };
    bool have_consumer_ { false };
    uint32_t consumer_ { 0 };
    uint32_t last_count_ { 0 };
    std::atomic<uint64_t> events_ { 0 };
    std::atomic<uint64_t> interrupts_ { 0 };
    std::atomic<uint64_t> acknowledge_timeouts_ { 0 };
    std::mutex lifecycle_mutex_;
};

} // namespace hololink::module::core_pcie

#endif /* HOLOLINK_MODULE_CORE_PCIE_CONTROL_EVENT_RING_HPP */
