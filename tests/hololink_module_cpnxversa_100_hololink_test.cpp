/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hardware-free tests for PcieHololink (hololink_module/module/core_pcie/pcie_hololink.*):
 * the legacy hololink::Hololink with its read_uint32 / write_uint32 seam dispatched through
 * the address policy onto an in-memory LoopbackPcieEndpoint. Verifies that start() opens no
 * sockets, that configure_hsb() lands where the policy says (CTRL_EVT / APB RAM shadowed for
 * the software sequencer, PTP and host-address words shadowed, I2C timing forwarded), that
 * scalar / batched / block register access and and_uint32 / or_uint32 work unchanged, the
 * batch semantics of the seam (first failure stops the batch keeping earlier writes, the
 * software-sequencer trigger fires once after the whole batch), that send_control /
 * receive_control are no longer a transport, and that reset() really waits for live BAR0
 * identity reads (HSB_VER + UUID) to come back after SYS_RST before reconfiguring --
 * including the case where the design is temporarily unavailable and the case where it
 * never returns.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pcie_regs.hpp"
#include <hololink/core/hololink.hpp>

#include "address_policy.hpp"
#include "hololink_module_cpnxversa_100_test_support.hpp"
#include "loopback_pcie_endpoint.hpp"
#include "pcie_hololink.hpp"
#include "pcie_hololink_v1.hpp"

namespace {

using namespace hololink::module::core_pcie;
using cpnxversa_100_test::Pairs;
using cpnxversa_100_test::Program;
using cpnxversa_100_test::RecordingAsyncEventListener;
namespace regs = hololink::pcie;
using std::chrono::milliseconds;

constexpr const char* PEER_KEY = "/dev/hololink_pcie0";
constexpr const char* BDF = "0000:05:00.0";
constexpr const char* SERIAL = "pcie-0000:05:00.0";

// Register addresses from src/hololink/core/hololink.hpp / the address policy table.
constexpr uint32_t SW_SEN_RST = 0x08;
constexpr uint32_t SYS_RST = 0x04;
constexpr uint32_t PTP_CTRL = hololink::FPGA_PTP_CTRL; // 0x104
constexpr uint32_t PTP_DPLL_CFG1 = hololink::FPGA_PTP_CTRL_DPLL_CFG1; // 0x110
constexpr uint32_t CTRL_EVT_HOST_MAC_LO = hololink::CTRL_EVT_HOST_MAC_ADDR_LO; // 0x210
constexpr uint32_t CTRL_EVT_APB_INT_EN = hololink::CTRL_EVT_APB_INTERRUPT_EN; // 0x224
constexpr uint32_t CTRL_EVT_APB_TIMEOUT = hololink::CTRL_EVT_APB_TIMEOUT; // 0x228
constexpr uint32_t CTRL_EVT_SW_EVENT = hololink::CTRL_EVT_SW_EVENT; // 0x22C
constexpr uint32_t NULL_SEQUENCE = hololink::APB_RAM + 0x80; // 0x2080
constexpr uint32_t APB_TIMEOUT_750US = 0x3937;
constexpr uint32_t I2C_CLK_CNT_BAR0 = 0x4020C;
constexpr uint32_t I2C_TIMEOUT_BAR0 = 0x40210;
constexpr uint32_t HSB_VER = 0x80;
constexpr uint32_t DEAD_WORD = 0xFFFFFFFFu; // what a BAR read returns while the design is in reset

size_t open_fd_count()
{
    size_t count = 0;
    for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        count++;
    }
    return count;
}

class CountingResetController : public hololink::Hololink::ResetController {
public:
    void reset() override { resets++; }
    unsigned resets { 0 };
};

// Delegates to a LoopbackPcieEndpoint but fails every write to one BAR0 offset, so start()
// can be made to throw part-way through (after it opened the endpoint).
class FailingWriteEndpoint : public PcieEndpointInterface {
public:
    FailingWriteEndpoint(std::shared_ptr<LoopbackPcieEndpoint> inner, uint32_t failing_offset)
        : inner_(std::move(inner))
        , failing_offset_(failing_offset)
    {
    }
    bool open() override { return inner_->open(); }
    void close() override { inner_->close(); }
    bool is_open() const override { return inner_->is_open(); }
    uint32_t minor() const override { return inner_->minor(); }
    const std::string& bdf() const override { return inner_->bdf(); }
    uint16_t requester_id() const override { return inner_->requester_id(); }
    PcieIdentity identity() const override { return inner_->identity(); }
    Status dma_alloc(size_t size, HostDmaRegion& region) override { return inner_->dma_alloc(size, region); }
    Status dma_free(HostDmaRegion& region) override { return inner_->dma_free(region); }
    Status msix_enable(uint32_t vector, bool enable) override { return inner_->msix_enable(vector, enable); }
    Status msix_wait(uint32_t vector, uint32_t timeout_ms, uint32_t last_count, uint32_t& count) override
    {
        return inner_->msix_wait(vector, timeout_ms, last_count, count);
    }
    Status bar_read32(uint32_t offset, uint32_t& value) override { return inner_->bar_read32(offset, value); }
    Status bar_write32(uint32_t offset, uint32_t value) override
    {
        if (offset == failing_offset_) {
            return Status::WRITE_FAILED;
        }
        return inner_->bar_write32(offset, value);
    }

private:
    std::shared_ptr<LoopbackPcieEndpoint> inner_;
    uint32_t failing_offset_;
};

// Make the loopback look like a design that is mid-reset: HSB_VER and the UUID words read
// all-ones. Returns the values needed to bring it back.
struct SavedIdentity {
    uint32_t hsb_ver;
    uint32_t uuid[4];
};

SavedIdentity knock_out_identity(LoopbackPcieEndpoint& endpoint)
{
    SavedIdentity saved { endpoint.peek(HSB_VER), {} };
    endpoint.poke(HSB_VER, DEAD_WORD);
    for (size_t i = 0; i < 4; i++) {
        saved.uuid[i] = endpoint.peek(UUID_REGS[i]);
        endpoint.poke(UUID_REGS[i], DEAD_WORD);
    }
    return saved;
}

void restore_identity(LoopbackPcieEndpoint& endpoint, const SavedIdentity& saved)
{
    for (size_t i = 0; i < 4; i++) {
        endpoint.poke(UUID_REGS[i], saved.uuid[i]);
    }
    endpoint.poke(HSB_VER, saved.hsb_ver);
}

class CpnxVersa100Hololink : public ::testing::Test {
protected:
    void SetUp() override
    {
        make();
    }

    void TearDown() override
    {
        if (hololink) {
            hololink->stop();
        }
    }

    void make()
    {
        endpoint = std::make_shared<LoopbackPcieEndpoint>(0, BDF);
        policy = std::make_shared<AddressPolicy>();
        hololink = std::make_shared<PcieHololink>(endpoint, policy, PEER_KEY, SERIAL);
    }

    std::shared_ptr<LoopbackPcieEndpoint> endpoint;
    std::shared_ptr<AddressPolicy> policy;
    std::shared_ptr<PcieHololink> hololink;
};

} // namespace

TEST_F(CpnxVersa100Hololink, ConstructionCapturesIdentityWithoutIo)
{
    EXPECT_FALSE(endpoint->is_open());
    EXPECT_TRUE(hololink->identity_known());
    EXPECT_EQ(hololink->expected_bdf(), BDF);
    for (size_t i = 0; i < UUID_BYTES; i++) {
        EXPECT_EQ(hololink->expected_uuid()[i], CPNXVERSA_100_MODULE_UUID[i]) << "byte " << i;
    }
    // Only the seeded identity block exists so far.
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_TIMEOUT));
}

TEST_F(CpnxVersa100Hololink, StartChecksTheMsixAllocation)
{
    // Full allocation: every sensor interface the table can hold is served.
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(hololink->msix_vectors_allocated(), 72u);
    EXPECT_TRUE(hololink->msix_vector_allocated(0)) << "control events";
    EXPECT_TRUE(hololink->msix_vector_allocated(hololink::pcie::msix_sif_rx_vector(1)));
    EXPECT_TRUE(hololink->msix_vector_allocated(hololink::pcie::msix_sif_rx_vector(31))) << "last sensor interface";
    EXPECT_FALSE(hololink->msix_vector_allocated(72));
    hololink->stop();

    // A host whose MSI budget cut the table at 10 vectors: start() still succeeds (control
    // events and sensor 0 work) and says so at error level; sensor 1's RX vector (10) is
    // reported as not allocated, which is what refuses a receiver on it.
    make();
    endpoint->set_msix_vectors(10, 72);
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(hololink->msix_vectors_allocated(), 10u);
    EXPECT_TRUE(hololink->msix_vector_allocated(hololink::pcie::msix_sif_rx_vector(0)));
    EXPECT_FALSE(hololink->msix_vector_allocated(hololink::pcie::msix_sif_rx_vector(1)));
    EXPECT_EQ(hololink::pcie::msix_sifs_served(10), 1u);
    EXPECT_EQ(hololink::pcie::msix_sifs_served(11), 1u);
    EXPECT_EQ(hololink::pcie::msix_sifs_served(12), 2u);
    EXPECT_EQ(hololink::pcie::msix_sifs_served(8), 0u);
    hololink->stop();

    // No vector at all: nothing can ever complete, so start() refuses and leaves the
    // endpoint closed as a failed start() must.
    make();
    endpoint->set_msix_vectors(0, 72);
    EXPECT_THROW(hololink->start(), std::runtime_error);
    EXPECT_FALSE(endpoint->is_open());
}

TEST_F(CpnxVersa100Hololink, StartOpensNoSocketsAndConfiguresHsb)
{
    const size_t fds_before = open_fd_count();
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(open_fd_count(), fds_before)
        << "start() must not open sockets: control events come over MSI-X vector 0, not UDP";
    EXPECT_TRUE(endpoint->is_open());

    // I2C timing programmed straight onto BAR0.
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u);
    EXPECT_EQ(endpoint->peek(I2C_TIMEOUT_BAR0), 5000000u);

    // configure_hsb(): CTRL_EVT APB words are shadowed for the software sequencer, never
    // forwarded (the endpoint bitfile does not execute sequencer programs) ...
    EXPECT_TRUE(policy->shadow_contains(CTRL_EVT_APB_INT_EN));
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_INT_EN));
    EXPECT_EQ(policy->shadow_read(CTRL_EVT_APB_TIMEOUT), APB_TIMEOUT_750US);
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_TIMEOUT));
    EXPECT_TRUE(policy->shadow_contains(CTRL_EVT_SW_EVENT));
    EXPECT_EQ(policy->shadow_read(CTRL_EVT_SW_EVENT), 0u);
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_SW_EVENT));
    EXPECT_FALSE(policy->sequencer_trigger_pending());
    // ... the null sequence lands in shadow APB RAM ...
    EXPECT_TRUE(policy->shadow_contains(NULL_SEQUENCE));
    EXPECT_FALSE(endpoint->has_register(NULL_SEQUENCE));
    // ... PTP and the hololink-only host-address words are shadowed, never forwarded.
    EXPECT_TRUE(policy->shadow_contains(PTP_CTRL));
    EXPECT_TRUE(policy->shadow_contains(PTP_DPLL_CFG1));
    EXPECT_FALSE(endpoint->has_register(PTP_CTRL));
    EXPECT_FALSE(endpoint->has_register(PTP_DPLL_CFG1));
    EXPECT_TRUE(policy->shadow_contains(CTRL_EVT_HOST_MAC_LO));
    EXPECT_EQ(policy->shadow_read(CTRL_EVT_HOST_MAC_LO), 0xFFFFFFFFu) << "the broadcast MAC stays host-side";
    // On this bitfile that offset is the control-event ring's MEMWR_ADDR_LO, which
    // ControlEventRing programs on the endpoint directly; configure_hsb() did not touch it.
    ASSERT_NE(hololink->control_events(), nullptr);
    EXPECT_EQ(endpoint->peek(CTRL_EVT_HOST_MAC_LO), static_cast<uint32_t>(hololink->control_events()->iova()));

    // Idempotent.
    const size_t registers = endpoint->register_count();
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(endpoint->register_count(), registers);
}

// ---------------------------------------------------------------------------
// Control events: the ring on MSI-X vector 0 is the PCIe counterpart of the Ethernet
// async-event socket, and what it delivers reaches the AsyncEventListeners unchanged.
// ---------------------------------------------------------------------------

TEST_F(CpnxVersa100Hololink, StartArmsTheControlEventRingAndStopDisarmsIt)
{
    ASSERT_NO_THROW(hololink->start());
    ControlEventRing* ring = hololink->control_events();
    ASSERT_NE(ring, nullptr);
    EXPECT_TRUE(ring->running());
    EXPECT_EQ(endpoint->dma_regions(), 1u) << "one coherent allocation: the ring";
    const uint64_t iova = ring->iova();
    EXPECT_NE(iova, 0u);
    // The three ring words, written on the endpoint directly: destination, then requester
    // id + MSIX_ENABLE.
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO), static_cast<uint32_t>(iova));
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_MEMWR_ADDR_HI), static_cast<uint32_t>(iova >> 32));
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_PCIE_CTRL),
        endpoint->requester_id() | regs::CTRL_BUS_EVT_PCIE_CTRL_MSIX_ENABLE_MASK);
    EXPECT_TRUE(endpoint->msix_enabled(ControlEventRing::VECTOR));
    EXPECT_EQ(ControlEventRing::VECTOR, 0u);
    // configure_hsb()'s CLEAR-all reached the FPGA (the word exists on the endpoint, left at 0).
    EXPECT_TRUE(endpoint->has_register(regs::CTRL_BUS_EVT_CLEAR));
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_CLEAR), 0u);
    EXPECT_EQ(ring->events(), 0u);

    hololink->stop();
    EXPECT_EQ(hololink->control_events(), nullptr);
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_PCIE_CTRL), 0u) << "disarmed before the fd went";
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO), 0u);
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_MEMWR_ADDR_HI), 0u);
    EXPECT_FALSE(endpoint->msix_enabled(ControlEventRing::VECTOR));
    EXPECT_EQ(endpoint->dma_regions(), 0u) << "the ring is freed";
    // Nothing is armed, so the model refuses to raise.
    EXPECT_FALSE(endpoint->raise_control_event(1u << 18, 1u << 18, 1, 2));
}

TEST_F(CpnxVersa100Hololink, ControlEventsReachListenersAsOnEthernet)
{
    ASSERT_NO_THROW(hololink->start());
    auto listener = RecordingAsyncEventListener::attach(*hololink);
    ControlEventRing* ring = hololink->control_events();
    ASSERT_NE(ring, nullptr);
    constexpr uint32_t GPIO0 = 1u << hololink::Hololink::GPIO0;
    constexpr uint32_t GPIO1 = 1u << hololink::Hololink::GPIO1;
    constexpr uint32_t SIF0_FRAME_END = 1u << hololink::Hololink::SIF_0_FRAME_END;

    // A rising GPIO0: the FPGA writes the record and fires vector 0; the ring thread
    // acknowledges it, the observer sees the record and the listener hears on_gpio0_event,
    // with the record's words (48-bit seconds carried through).
    ASSERT_TRUE(endpoint->raise_control_event(GPIO0, GPIO0, 0x0001'2345'6789ull, 123456789u));
    ASSERT_TRUE(listener->wait_for(2, milliseconds(2000)));
    {
        const auto calls = listener->calls();
        ASSERT_EQ(calls.size(), 2u);
        EXPECT_EQ(calls[0].name, "event");
        EXPECT_EQ(calls[0].interrupt_active, GPIO0);
        EXPECT_EQ(calls[0].state, GPIO0);
        EXPECT_EQ(calls[0].timestamp_s, 0x0001'2345'6789ull);
        EXPECT_EQ(calls[0].timestamp_ns, 123456789u);
        EXPECT_EQ(calls[1].name, "gpio0");
        EXPECT_EQ(calls[1].state, GPIO0);
        EXPECT_EQ(calls[1].timestamp_ns, 123456789u);
    }
    EXPECT_EQ(ring->events(), 1u);
    EXPECT_EQ(ring->acknowledge_timeouts(), 0u);
    // Acknowledged: ACTIVE_EVENTS dropped the bit (CLEAR written, then re-armed with 0) and
    // the slot was zeroed so the ring never re-delivers it.
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_ACTIVE_EVENTS), 0u);
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_CLEAR), 0u);
    const std::vector<uint8_t> slot0 = endpoint->dma_read(ring->iova(), 0, ControlEventRing::RECORD_BYTES);
    ASSERT_EQ(slot0.size(), ControlEventRing::RECORD_BYTES);
    EXPECT_TRUE(std::all_of(slot0.begin(), slot0.end(), [](uint8_t b) { return b == 0; }));

    // A frame-end event at a low level: the dedicated callback carries the state word.
    ASSERT_TRUE(endpoint->raise_control_event(SIF0_FRAME_END, 0, 1700000001ull, 5u));
    ASSERT_TRUE(listener->wait_for(4, milliseconds(2000)));
    {
        const auto calls = listener->calls("sif0_frame_end");
        ASSERT_EQ(calls.size(), 1u);
        EXPECT_EQ(calls[0].state, 0u);
        EXPECT_EQ(calls[0].timestamp_s, 1700000001ull);
    }

    // A burst of three before the thread runs: all three, in ring order.
    for (uint32_t i = 1; i <= 3; i++) {
        ASSERT_TRUE(endpoint->raise_control_event(GPIO1, i & 1 ? GPIO1 : 0u, 1700000002ull, i));
    }
    ASSERT_TRUE(listener->wait_for(10, milliseconds(2000)));
    {
        const auto calls = listener->calls("gpio1");
        ASSERT_EQ(calls.size(), 3u);
        for (uint32_t i = 1; i <= 3; i++) {
            EXPECT_EQ(calls[i - 1].timestamp_ns, i);
            EXPECT_EQ(calls[i - 1].state, i & 1 ? GPIO1 : 0u);
        }
    }
    EXPECT_EQ(ring->events(), 5u);
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_ACTIVE_EVENTS), 0u);
    EXPECT_EQ(endpoint->control_events_raised(), 5u);
}

TEST_F(CpnxVersa100Hololink, RingSynchronizesToTheOldestRecordAndWraps)
{
    // The FPGA's write pointer is wherever the previous owner left it. Park it near the end
    // of the ring: the first drain must find the oldest record (slot 30), not slot 0, and
    // follow the wrap.
    ASSERT_NO_THROW(hololink->start());
    auto listener = RecordingAsyncEventListener::attach(*hololink);
    constexpr uint32_t GPIO0 = 1u << hololink::Hololink::GPIO0;
    endpoint->set_control_event_producer(ControlEventRing::ENTRIES - 2);
    for (uint32_t i = 1; i <= 3; i++) {
        ASSERT_TRUE(endpoint->raise_control_event(GPIO0, GPIO0, 1700000000ull, i));
    }
    EXPECT_EQ(endpoint->control_event_producer(), 1u) << "slots 30, 31, 0 written";
    ASSERT_TRUE(listener->wait_for(6, milliseconds(2000)));
    const auto calls = listener->calls("event");
    ASSERT_EQ(calls.size(), 3u);
    for (uint32_t i = 1; i <= 3; i++) {
        EXPECT_EQ(calls[i - 1].timestamp_ns, i);
    }
    // And the next one, at slot 1, follows without another synchronization.
    ASSERT_TRUE(endpoint->raise_control_event(GPIO0, 0, 1700000000ull, 4));
    ASSERT_TRUE(listener->wait_for(8, milliseconds(2000)));
    EXPECT_EQ(listener->calls("event").back().timestamp_ns, 4u);
    EXPECT_EQ(hololink->control_events()->events(), 4u);
}

TEST_F(CpnxVersa100Hololink, SoftwareEventToggledOnTheEndpointIsRecorded)
{
    // The FPGA's own self-test: select the software event on both edges (through the seam,
    // which now forwards RISING / FALLING) and toggle CTRL_EVT_SW_EVENT on the endpoint
    // directly (a seam write of that register runs the software sequencer instead). Each
    // edge is a record; the control-event observer is the only hook that sees bit 2 (no
    // AsyncEventListener callback exists for the software event).
    ASSERT_NO_THROW(hololink->start());
    auto listener = RecordingAsyncEventListener::attach(*hololink);
    constexpr uint32_t SW_EVENT = 1u << hololink::Hololink::SW_EVENT;
    ASSERT_TRUE(hololink->write_uint32(hololink::CTRL_EVT_RISING, SW_EVENT));
    ASSERT_TRUE(hololink->write_uint32(hololink::CTRL_EVT_FALLING, SW_EVENT));
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_RISING), SW_EVENT) << "forwarded to the FPGA";
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_FALLING), SW_EVENT);

    // A sequencer program for the software event that would leave a mark: it must not run
    // for a record (the seam runs it for the SDK's own SW_EVENT writes).
    Program program;
    program.wr(0x1000, 0xC0FFEEu);
    program.done();
    for (const auto& [address, value] : program.load_pairs()) {
        ASSERT_TRUE(hololink->write_uint32(address, value));
    }
    EXPECT_EQ(endpoint->peek(0x1000), 0u);

    ASSERT_EQ(endpoint->bar_write32(regs::CTRL_BUS_EVT_SW_EVENT, 1), PcieEndpointInterface::Status::SUCCESS);
    ASSERT_TRUE(listener->wait_for(1, milliseconds(2000)));
    ASSERT_EQ(endpoint->bar_write32(regs::CTRL_BUS_EVT_SW_EVENT, 0), PcieEndpointInterface::Status::SUCCESS);
    ASSERT_TRUE(listener->wait_for(2, milliseconds(2000)));
    const auto calls = listener->calls();
    ASSERT_EQ(calls.size(), 2u) << "observer only: no listener callback for the software event";
    EXPECT_EQ(calls[0].name, "event");
    EXPECT_EQ(calls[0].interrupt_active, SW_EVENT);
    EXPECT_EQ(calls[0].state, SW_EVENT);
    EXPECT_EQ(calls[1].interrupt_active, SW_EVENT);
    EXPECT_EQ(calls[1].state, 0u);
    EXPECT_EQ(endpoint->peek(0x1000), 0u) << "the SW_EVENT program did not run for the record";
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_ACTIVE_EVENTS), 0u);
}

TEST_F(CpnxVersa100Hololink, HardwareEventRunsItsSequencerProgram)
{
    // On Ethernet the FPGA's sequencer runs APB_RAM[event] when CTRL_EVT_APB_INTERRUPT_EN
    // has the event's bit; this bitfile runs none, so the software sequencer runs it from
    // the ring thread before the listeners hear about the event.
    ASSERT_NO_THROW(hololink->start());
    auto listener = RecordingAsyncEventListener::attach(*hololink);
    constexpr uint32_t GPIO0_EVENT = hololink::Hololink::GPIO0; // 18
    Program program;
    program.wr(0x1000, 0xC0FFEEu);
    program.done();
    uint32_t address = 0x2900;
    for (uint32_t word : program.words) {
        ASSERT_TRUE(hololink->write_uint32(address, word));
        address += 4;
    }
    // What configure_apb_event(GPIO0, 0x2900, rising) writes: the vector slot, RISING, the
    // APB interrupt enable.
    ASSERT_TRUE(hololink->write_uint32(hololink::APB_RAM + 4 * GPIO0_EVENT, 0x2900));
    ASSERT_TRUE(hololink->write_uint32(hololink::CTRL_EVT_RISING, 1u << GPIO0_EVENT));
    ASSERT_TRUE(hololink->write_uint32(hololink::CTRL_EVT_APB_INTERRUPT_EN, 1u << GPIO0_EVENT));
    EXPECT_EQ(endpoint->peek(0x1000), 0u);

    ASSERT_TRUE(endpoint->raise_control_event(1u << GPIO0_EVENT, 1u << GPIO0_EVENT, 1700000000ull, 7));
    ASSERT_TRUE(listener->wait_for(2, milliseconds(2000)));
    EXPECT_EQ(endpoint->peek(0x1000), 0xC0FFEEu) << "the program ran on the hardware event";
    const auto& run = hololink->sequencer().last_run();
    EXPECT_TRUE(run.ran);
    EXPECT_FALSE(run.error) << run.message;
    EXPECT_EQ(run.event, GPIO0_EVENT);
    EXPECT_EQ(run.start_address, 0x2900u);
    EXPECT_EQ(listener->calls("gpio0").size(), 1u);
}

TEST_F(CpnxVersa100Hololink, ResetReArmsTheRing)
{
    ASSERT_NO_THROW(hololink->start());
    ControlEventRing* ring = hololink->control_events();
    ASSERT_NE(ring, nullptr);
    const uint64_t iova = ring->iova();
    // Model SYS_RST wiping the ring words (the loopback keeps registers across the pulse).
    endpoint->poke(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO, 0);
    endpoint->poke(regs::CTRL_BUS_EVT_MEMWR_ADDR_HI, 0);
    endpoint->poke(regs::CTRL_BUS_EVT_PCIE_CTRL, 0);
    hololink->set_reset_identity_timeout(1.0);
    ASSERT_NO_THROW(hololink->reset());
    EXPECT_EQ(hololink->control_events(), ring) << "the same ring: allocation, vector and thread survive";
    EXPECT_TRUE(ring->running());
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_MEMWR_ADDR_LO), static_cast<uint32_t>(iova));
    EXPECT_EQ(endpoint->peek(regs::CTRL_BUS_EVT_PCIE_CTRL),
        endpoint->requester_id() | regs::CTRL_BUS_EVT_PCIE_CTRL_MSIX_ENABLE_MASK);
    auto listener = RecordingAsyncEventListener::attach(*hololink);
    constexpr uint32_t GPIO0 = 1u << hololink::Hololink::GPIO0;
    ASSERT_TRUE(endpoint->raise_control_event(GPIO0, GPIO0, 1700000000ull, 9));
    ASSERT_TRUE(listener->wait_for(2, milliseconds(2000)));
    EXPECT_EQ(listener->calls("gpio0").size(), 1u);
}

TEST_F(CpnxVersa100Hololink, StartFailsLoudlyWithoutTheControlEventVector)
{
    // Vector 0 is the first thing the layout needs; with none allocated start() refuses
    // (check_msix_allocation) and leaves the endpoint closed and nothing allocated.
    endpoint->set_msix_vectors(0, 72);
    EXPECT_THROW(hololink->start(), std::runtime_error);
    EXPECT_FALSE(endpoint->is_open());
    EXPECT_EQ(endpoint->dma_regions(), 0u);
    EXPECT_EQ(hololink->control_events(), nullptr);
}

TEST_F(CpnxVersa100Hololink, ScalarBatchedAndBlockAccess)
{
    hololink->start();

    // Scalar write/read onto a forwarded BAR0 offset.
    EXPECT_TRUE(hololink->write_uint32(0x1000, 0xA5A5A5A5u));
    EXPECT_EQ(endpoint->peek(0x1000), 0xA5A5A5A5u);
    EXPECT_EQ(hololink->read_uint32(0x1000), 0xA5A5A5A5u);

    // Batched writes -- the path HololinkV1::write_uint32 uses.
    hololink::Hololink::WriteData batch;
    batch.queue_write_uint32(0x1040, 0x11111111u);
    batch.queue_write_uint32(0x1044, 0x22222222u);
    batch.queue_write_uint32(0x03000204, 0x1u); // I2C alias -> BAR0 0x40204
    EXPECT_TRUE(hololink->write_uint32(batch));
    EXPECT_EQ(endpoint->peek(0x1040), 0x11111111u);
    EXPECT_EQ(endpoint->peek(0x1044), 0x22222222u);
    EXPECT_EQ(endpoint->peek(0x40204), 0x1u);
    EXPECT_FALSE(endpoint->has_register(0x03000204));

    // Block read -- the path HololinkV1::read_uint32 uses for consecutive words.
    auto [ok, values] = hololink->read_uint32(0x80, 3, std::shared_ptr<hololink::Timeout>());
    ASSERT_TRUE(ok);
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], 0x2606u);
    EXPECT_EQ(values[1], 20260219u);
    EXPECT_EQ(values[2], 0x484C5043u);

    // A rejected address (JESD block, absent on PCIe) comes back as RESPONSE_INVALID_ADDR,
    // which the override reports through bad_write_response -> TransactionError.
    EXPECT_THROW(hololink->write_uint32(0x40000000u, 1u, nullptr, /*retry=*/false),
        hololink::TransactionError);
    EXPECT_FALSE(endpoint->has_register(0x40000000u));
}

TEST_F(CpnxVersa100Hololink, AndOrUint32)
{
    hololink->start();
    ASSERT_TRUE(hololink->write_uint32(0x1000, 0xFFFF0000u));
    EXPECT_TRUE(hololink->and_uint32(0x1000, 0x0000FFFFu));
    EXPECT_EQ(endpoint->peek(0x1000), 0u);
    EXPECT_TRUE(hololink->or_uint32(0x1000, 0x1234u));
    EXPECT_EQ(endpoint->peek(0x1000), 0x1234u);
    EXPECT_TRUE(hololink->or_uint32(0x1000, 0x8000u));
    EXPECT_EQ(endpoint->peek(0x1000), 0x9234u);
}

TEST_F(CpnxVersa100Hololink, ResetReidentifiesAndReconfigures)
{
    hololink->start();
    auto controller = std::make_shared<CountingResetController>();
    hololink->on_reset(controller);

    // Knock out state configure_hsb() re-establishes (shadowed APB timeout, forwarded I2C
    // timing), so we can see it run again.
    policy->shadow_write(CTRL_EVT_APB_TIMEOUT, 0);
    endpoint->poke(I2C_CLK_CNT_BAR0, 0);

    ASSERT_NO_THROW(hololink->reset());

    // trigger_reset(): 0x08 <- 0, 0x08 <- 3, 0x04 <- 8 all forwarded.
    EXPECT_EQ(endpoint->peek(SW_SEN_RST), 0x3u);
    EXPECT_EQ(endpoint->peek(SYS_RST), 0x8u);
    // Re-identified against the ctor-time reference and reconfigured.
    EXPECT_TRUE(endpoint->is_open());
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u);
    EXPECT_EQ(policy->shadow_read(CTRL_EVT_APB_TIMEOUT), APB_TIMEOUT_750US);
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_TIMEOUT));
    EXPECT_EQ(controller->resets, 1u);
}

TEST_F(CpnxVersa100Hololink, BringupResetIsOffByDefault)
{
    hololink->start();
    EXPECT_FALSE(hololink->board_options().sys_rst_at_bringup);
    EXPECT_EQ(hololink->bringup_resets(), 0u);
    EXPECT_FALSE(endpoint->has_register(SYS_RST)) << "the Versa's bitfiles do not come back from SYS_RST";
}

TEST_F(CpnxVersa100Hololink, BringupResetPulsesSysRstWhenNoSensorIsArmed)
{
    // A board whose image survives SYS_RST takes the Ethernet bring-up reset: the pulse
    // comes first, so everything start() programs afterwards (I2C timing, SW_SEN_RST) lands
    // on the reset design.
    PcieBoardOptions options;
    options.sys_rst_at_bringup = true;
    hololink->stop();
    hololink = std::make_shared<PcieHololink>(endpoint, policy, PEER_KEY, SERIAL, options);
    endpoint->poke(I2C_CLK_CNT_BAR0, 0);
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(hololink->bringup_resets(), 1u);
    EXPECT_EQ(endpoint->peek(SYS_RST), 0x8u);
    EXPECT_EQ(endpoint->peek(SW_SEN_RST), 0x3u);
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u) << "programmed after the pulse";
    EXPECT_TRUE(endpoint->is_open());
    // A second start() is a no-op, not a second reset.
    hololink->start();
    EXPECT_EQ(hololink->bringup_resets(), 1u);
}

TEST_F(CpnxVersa100Hololink, BringupResetIsSkippedWhileASensorIsArmed)
{
    // DP_PKT_VIP_MASK with a bit set is another process streaming on this endpoint; the
    // reset would cut its stream, so the bring-up leaves the design as it is.
    PcieBoardOptions options;
    options.sys_rst_at_bringup = true;
    hololink->stop();
    hololink = std::make_shared<PcieHololink>(endpoint, policy, PEER_KEY, SERIAL, options);
    endpoint->poke(regs::DP_PKT_BASE + regs::DP_PKT_VIP_MASK, 0x4);
    ASSERT_NO_THROW(hololink->start());
    EXPECT_EQ(hololink->bringup_resets(), 0u);
    EXPECT_FALSE(endpoint->has_register(SYS_RST));
    EXPECT_EQ(endpoint->peek(regs::DP_PKT_BASE + regs::DP_PKT_VIP_MASK), 0x4u) << "untouched";
}

TEST_F(CpnxVersa100Hololink, ResetRejectsIdentityMismatch)
{
    hololink->start();
    hololink->set_reset_identity_timeout(0.3);
    // A different board answering after SYS_RST: MSW of the UUID changes. The design is
    // live (HSB_VER answers), so this must be reported as a UUID mismatch, not a timeout.
    endpoint->poke(UUID_REGS[0], 0xDEADBEEFu);
    try {
        hololink->reset();
        FAIL() << "reset() accepted a different UUID";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("UUID"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("deadbeef"), std::string::npos) << e.what();
    }
}

TEST_F(CpnxVersa100Hololink, ResetWaitsForDesignToComeBack)
{
    hololink->start();
    auto controller = std::make_shared<CountingResetController>();
    hololink->on_reset(controller);
    policy->shadow_write(CTRL_EVT_APB_TIMEOUT, 0);

    // The design "drops off the bus" (all-ones identity reads) and returns 200 ms later.
    constexpr auto outage = std::chrono::milliseconds(200);
    const SavedIdentity saved = knock_out_identity(*endpoint);
    std::thread restorer([&] {
        std::this_thread::sleep_for(outage);
        restore_identity(*endpoint, saved);
    });
    // A failed ASSERT below returns before the explicit join; a joinable std::thread
    // terminates in its destructor, so join on every exit path (the thread is bounded).
    struct JoinOnExit {
        std::thread& thread;
        ~JoinOnExit()
        {
            if (thread.joinable()) {
                thread.join();
            }
        }
    } join_restorer { restorer };

    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_NO_THROW(hololink->reset());
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    restorer.join();

    // reset() must have blocked until the identity came back (not exited on a cached flag).
    EXPECT_GE(elapsed, outage - std::chrono::milliseconds(50));
    EXPECT_LT(elapsed, std::chrono::seconds(3));
    // ... and then re-identified (same UUID) and reconfigured.
    EXPECT_TRUE(hololink->identity_known());
    for (size_t i = 0; i < UUID_BYTES; i++) {
        EXPECT_EQ(hololink->expected_uuid()[i], CPNXVERSA_100_MODULE_UUID[i]) << "byte " << i;
    }
    EXPECT_EQ(endpoint->peek(SYS_RST), 0x8u);
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u);
    EXPECT_EQ(policy->shadow_read(CTRL_EVT_APB_TIMEOUT), APB_TIMEOUT_750US);
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_TIMEOUT));
    EXPECT_EQ(controller->resets, 1u);
}

TEST_F(CpnxVersa100Hololink, ResetTimesOutWhenDesignNeverReturns)
{
    hololink->start();
    auto controller = std::make_shared<CountingResetController>();
    hololink->on_reset(controller);
    constexpr double timeout_s = 0.3;
    hololink->set_reset_identity_timeout(timeout_s);
    EXPECT_DOUBLE_EQ(hololink->reset_identity_timeout(), timeout_s);

    knock_out_identity(*endpoint);

    const auto t0 = std::chrono::steady_clock::now();
    try {
        hololink->reset();
        FAIL() << "reset() returned although the design never came back";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("did not come back"), std::string::npos) << e.what();
    }
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_GE(elapsed, std::chrono::milliseconds(250));
    EXPECT_LT(elapsed, std::chrono::seconds(3));
    // Nothing downstream ran.
    EXPECT_EQ(controller->resets, 0u);
}

TEST_F(CpnxVersa100Hololink, ConstructorRejectsNullArguments)
{
    EXPECT_THROW(PcieHololink(nullptr, policy, PEER_KEY, SERIAL), std::runtime_error);
    EXPECT_THROW(PcieHololink(endpoint, nullptr, PEER_KEY, SERIAL), std::runtime_error);
}

TEST_F(CpnxVersa100Hololink, FailedStartClosesEndpointItOpenedAndIsRetryable)
{
    // Fail the second write start() issues (I2C TIMEOUT), i.e. after the endpoint is open.
    auto failing = std::make_shared<FailingWriteEndpoint>(endpoint, I2C_TIMEOUT_BAR0);
    auto broken = std::make_shared<PcieHololink>(failing, std::make_shared<AddressPolicy>(), PEER_KEY, SERIAL);
    ASSERT_FALSE(endpoint->is_open());
    EXPECT_THROW(broken->start(), std::runtime_error);
    // Not started, and the fd start() opened is released again.
    EXPECT_FALSE(endpoint->is_open());
    // stop() on a never-started object stays a no-op; a later start() runs the sequence again.
    EXPECT_NO_THROW(broken->stop());
    EXPECT_THROW(broken->start(), std::runtime_error);
    EXPECT_FALSE(endpoint->is_open());

    // An endpoint the caller opened beforehand is left open.
    ASSERT_TRUE(endpoint->open());
    EXPECT_THROW(broken->start(), std::runtime_error);
    EXPECT_TRUE(endpoint->is_open());
}

TEST_F(CpnxVersa100Hololink, DestructionUninstallsSequencerTrigger)
{
    hololink->start();
    EXPECT_TRUE(policy->has_sequencer_trigger());
    hololink->stop();
    hololink.reset();
    // The policy outlives the PcieHololink here (as it may for any caller holding its own
    // handle); a SW_EVENT write through it must not call into the destroyed sequencer.
    EXPECT_FALSE(policy->has_sequencer_trigger());
    ASSERT_TRUE(endpoint->open());
    Result r = policy->dispatch_write(CTRL_EVT_SW_EVENT, 1, *endpoint);
    EXPECT_TRUE(r.ok);
}

TEST_F(CpnxVersa100Hololink, StopClosesEndpointAndRestartWorks)
{
    hololink->start();
    EXPECT_TRUE(endpoint->is_open());
    hololink->stop();
    EXPECT_FALSE(endpoint->is_open());
    // stop() is idempotent and start() can be called again.
    hololink->stop();
    ASSERT_NO_THROW(hololink->start());
    EXPECT_TRUE(endpoint->is_open());
}

TEST_F(CpnxVersa100Hololink, DestructionWithoutStopIsSafe)
{
    hololink->start();
    // ~PcieHololink must clear started_ before ~Hololink runs the UDP-shaped base stop().
    EXPECT_NO_THROW(hololink.reset());
}

TEST_F(CpnxVersa100Hololink, CtrlEvtAndApbRamStayHostSide)
{
    ASSERT_NO_THROW(hololink->start());
    EXPECT_TRUE(policy->has_sequencer_trigger()); // the software sequencer is always installed
    // The null sequence and CTRL_EVT programming stay host-side ...
    EXPECT_TRUE(policy->shadow_contains(NULL_SEQUENCE));
    EXPECT_FALSE(endpoint->has_register(NULL_SEQUENCE));
    EXPECT_TRUE(policy->shadow_contains(CTRL_EVT_APB_TIMEOUT));
    EXPECT_FALSE(endpoint->has_register(CTRL_EVT_APB_TIMEOUT));
    // ... while BAR0 traffic still reaches the endpoint.
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u);
    EXPECT_EQ(hololink->read_uint32(0x80), 0x2606u);
}

// Delegates to a LoopbackPcieEndpoint and models the one thing the register file does not:
// SYS_RST returns HLNK_CTRL_1 (SW_SEN_RST) to its reset value 0, undoing the 0x3
// trigger_reset() wrote a moment earlier. Unrelated bits of the word are modelled as
// surviving so the read-modify-write can be checked.
class DesignResetEndpoint : public PcieEndpointInterface {
public:
    explicit DesignResetEndpoint(std::shared_ptr<LoopbackPcieEndpoint> inner)
        : inner_(std::move(inner))
    {
    }
    bool open() override { return inner_->open(); }
    void close() override { inner_->close(); }
    bool is_open() const override { return inner_->is_open(); }
    uint32_t minor() const override { return inner_->minor(); }
    const std::string& bdf() const override { return inner_->bdf(); }
    uint16_t requester_id() const override { return inner_->requester_id(); }
    PcieIdentity identity() const override { return inner_->identity(); }
    Status dma_alloc(size_t size, HostDmaRegion& region) override { return inner_->dma_alloc(size, region); }
    Status dma_free(HostDmaRegion& region) override { return inner_->dma_free(region); }
    Status msix_enable(uint32_t vector, bool enable) override { return inner_->msix_enable(vector, enable); }
    Status msix_wait(uint32_t vector, uint32_t timeout_ms, uint32_t last_count, uint32_t& count) override
    {
        return inner_->msix_wait(vector, timeout_ms, last_count, count);
    }
    Status bar_read32(uint32_t offset, uint32_t& value) override { return inner_->bar_read32(offset, value); }
    Status bar_write32(uint32_t offset, uint32_t value) override
    {
        const Status status = inner_->bar_write32(offset, value);
        if (offset == SYS_RST && (value & ::hololink::pcie::HLNK_CTRL_0_SYS_RST_MASK)) {
            sys_resets++;
            inner_->poke(::hololink::pcie::HLNK_CTRL_1,
                inner_->peek(::hololink::pcie::HLNK_CTRL_1) & ~::hololink::pcie::HLNK_CTRL_1_SW_SEN_RST_MASK);
        }
        return status;
    }
    unsigned sys_resets { 0 };

private:
    std::shared_ptr<LoopbackPcieEndpoint> inner_;
};

TEST_F(CpnxVersa100Hololink, StartAndResetReleaseSensorResets)
{
    // A design fresh from configuration reads HLNK_CTRL_1 = 0: both SW_SEN_RST bits held.
    // On the CertusPro-NX Versa bit 0 is the IMX258's hardware reset, so start() must
    // release the bits (read-modify-write, unrelated bits kept) before the first I2C
    // transaction. trigger_reset() writes 0x3 before SYS_RST and the design reset puts it
    // straight back to 0, so reset() has to release again after the design re-identifies.
    auto design = std::make_shared<DesignResetEndpoint>(endpoint);
    auto hl = std::make_shared<PcieHololink>(design, std::make_shared<AddressPolicy>(), PEER_KEY, SERIAL);
    endpoint->poke(::hololink::pcie::HLNK_CTRL_1, 0x00000030u); // held (bits 1:0 clear), unrelated 0x30 set
    hl->start();
    EXPECT_EQ(endpoint->peek(::hololink::pcie::HLNK_CTRL_1), 0x00000033u)
        << "start() releases the sensor resets and keeps the unrelated bits";

    ASSERT_NO_THROW(hl->reset());
    EXPECT_EQ(design->sys_resets, 1u);
    // Released after the reset. (The unrelated 0x30 is gone: trigger_reset() writes the
    // whole word, 0 then 0x3, before SYS_RST -- the inherited Ethernet behaviour. The
    // release itself is a read-modify-write of the bits the design zeroed.)
    EXPECT_EQ(endpoint->peek(::hololink::pcie::HLNK_CTRL_1), 0x00000003u);

    // A second reset: the design zeroes it again, reset() releases it again.
    ASSERT_NO_THROW(hl->reset());
    EXPECT_EQ(design->sys_resets, 2u);
    EXPECT_EQ(endpoint->peek(::hololink::pcie::HLNK_CTRL_1), 0x00000003u);
    hl->stop();
}

// The APB clock the I2C divider is computed against is the CertusPro-NX Versa's 60 MHz, the
// policy's default; a PcieHololink built on an explicit policy with that clock programs the
// same CLK_CNT (75) as one built on the default.
TEST_F(CpnxVersa100Hololink, ApbClockIsTheVersaClock)
{
    EXPECT_EQ(AddressPolicy::DEFAULT_APB_CLK_HZ, 60000000u);
    EXPECT_EQ(policy->apb_clk_hz(), 60000000u);
    EXPECT_EQ(hololink->i2c_clk_cnt(), 75u);

    auto versa = std::make_shared<PcieHololink>(endpoint, std::make_shared<AddressPolicy>(60000000u), PEER_KEY, SERIAL);
    EXPECT_EQ(versa->i2c_clk_cnt(), 75u);
    versa->start();
    EXPECT_EQ(endpoint->peek(I2C_CLK_CNT_BAR0), 75u);
    versa->stop();
}

// ---- the register seam: batch semantics and the sequencer trigger contract -----------------

namespace {

/// Batch helper: queue pairs into a WriteData the way HololinkV1 / Sequencer::write do.
hololink::Hololink::WriteData batch_of(const Pairs& pairs)
{
    hololink::Hololink::WriteData data;
    for (const auto& [address, value] : pairs) {
        data.queue_write_uint32(address, value);
    }
    return data;
}

} // namespace

TEST_F(CpnxVersa100Hololink, SendControlIsNotATransport)
{
    // Every register access must arrive through the read_uint32 / write_uint32 overrides; a
    // core path reaching the UDP seam is a bug and must fail loudly, not try inet_pton on a BDF.
    EXPECT_THROW(hololink->send_control({}), std::logic_error);
    EXPECT_THROW(hololink->receive_control(nullptr), std::logic_error);
}

TEST_F(CpnxVersa100Hololink, EmptyWriteDataIsANoop)
{
    hololink->start();
    const size_t registers = endpoint->register_count();
    hololink::Hololink::WriteData empty;
    EXPECT_TRUE(hololink->write_uint32(empty));
    EXPECT_EQ(endpoint->register_count(), registers);
}

TEST_F(CpnxVersa100Hololink, MisalignedAddressThrowsBeforeDispatch)
{
    hololink->start();
    // The base rejects a misaligned address with std::runtime_error before any transport
    // call; the overrides keep that, and a batch with one bad pair applies nothing.
    EXPECT_THROW(hololink->read_uint32(0x82), std::runtime_error);
    EXPECT_THROW(hololink->write_uint32(0x82, 0), std::runtime_error);
    auto bad = batch_of({ { 0x1000, 1 }, { 0x1006, 2 } });
    EXPECT_THROW(hololink->write_uint32(bad), std::runtime_error);
    EXPECT_FALSE(endpoint->has_register(0x1000));
    EXPECT_THROW(hololink->read_uint32(0x82, 2, nullptr), std::runtime_error);
}

TEST_F(CpnxVersa100Hololink, I2cAliasRoundTripsThroughThePublicApi)
{
    hololink->start();
    EXPECT_TRUE(hololink->write_uint32(0x03000204, 1u));
    EXPECT_EQ(endpoint->peek(0x40204), 1u);
    EXPECT_FALSE(endpoint->has_register(0x03000204));
    EXPECT_EQ(hololink->read_uint32(0x03000204), 1u);
}

TEST_F(CpnxVersa100Hololink, BlockReadOrderAndRejectedRange)
{
    hololink->start();
    endpoint->poke(0x1000, 0x11);
    endpoint->poke(0x1004, 0x22);
    endpoint->poke(0x1008, 0x33);
    endpoint->poke(0x100C, 0x44);
    auto [ok, values] = hololink->read_uint32(0x1000, 4, nullptr);
    ASSERT_TRUE(ok);
    ASSERT_EQ(values.size(), 4u);
    EXPECT_EQ(values[0], 0x11u);
    EXPECT_EQ(values[1], 0x22u);
    EXPECT_EQ(values[2], 0x33u);
    EXPECT_EQ(values[3], 0x44u);
    // A block spanning shadow words reads the shadow, never the endpoint.
    policy->shadow_write(0x2800, 0xAA);
    auto [ok2, shadowed] = hololink->read_uint32(0x2800, 2, nullptr);
    ASSERT_TRUE(ok2);
    EXPECT_EQ(shadowed[0], 0xAAu);
    EXPECT_EQ(shadowed[1], 0u);
    // A block that reaches a rejected range reports it like the scalar path does.
    EXPECT_THROW(hololink->read_uint32(0x3FFFFFF8u, 4, nullptr), hololink::TransactionError);
    EXPECT_THROW(hololink->read_uint32(0x40000000u), hololink::TransactionError);
    // A block whose span would wrap past 0xFFFFFFFF is refused as an invalid address before
    // any word is dispatched: without the check `address + i * 4` wraps and the tail of the
    // block would silently read low addresses. The span check runs ahead of the policy, so
    // the error names the span, not the rejected range the first word happens to sit in.
    try {
        hololink->read_uint32(0xFFFFFFF8u, 4, nullptr);
        FAIL() << "a block running past 0xFFFFFFFF must be refused";
    } catch (const hololink::TransactionError& e) {
        EXPECT_NE(std::string(e.what()).find("runs past the end"), std::string::npos) << e.what();
    }
    // A block ending exactly on the last word does not trip the span check; what it reports
    // is the policy's verdict on that range.
    try {
        hololink->read_uint32(0xFFFFFFF8u, 2, nullptr);
        FAIL() << "0xFFFFFFF8.. is a rejected range";
    } catch (const hololink::TransactionError& e) {
        EXPECT_EQ(std::string(e.what()).find("runs past the end"), std::string::npos) << e.what();
    }
}

TEST_F(CpnxVersa100Hololink, BatchStopsAtRejectKeepingEarlierWrites)
{
    hololink->start();
    auto batch = batch_of({ { 0x1000, 1 }, { 0x1004, 2 }, { 0x40000000, 3 }, { 0x1008, 4 } });
    try {
        hololink->write_uint32(batch);
        FAIL() << "a rejected pair must raise";
    } catch (const hololink::TransactionError& e) {
        EXPECT_NE(std::string(e.what()).find("0x40000000"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("RESPONSE_INVALID_ADDR"), std::string::npos) << e.what();
    }
    EXPECT_EQ(endpoint->peek(0x1000), 1u);
    EXPECT_EQ(endpoint->peek(0x1004), 2u);
    EXPECT_FALSE(endpoint->has_register(0x40000000));
    EXPECT_FALSE(endpoint->has_register(0x1008)); // not applied after the failure
}

TEST_F(CpnxVersa100Hololink, RetryFlagDoesNotChangeRejectBehaviour)
{
    hololink->start();
    // retry only ever governed the UDP "no response code" case; here a reject is a reject.
    EXPECT_THROW(hololink->write_uint32(0x40000000u, 1u, nullptr, /*retry=*/true), hololink::TransactionError);
    EXPECT_THROW(hololink->write_uint32(0x40000000u, 1u, nullptr, /*retry=*/false), hololink::TransactionError);
}

TEST_F(CpnxVersa100Hololink, EndpointFailureIsAGeneralError)
{
    // A write the endpoint refuses (not an address problem) is RESPONSE_ERROR_GENERAL.
    auto failing = std::make_shared<FailingWriteEndpoint>(endpoint, 0x1004);
    auto hl = std::make_shared<PcieHololink>(failing, std::make_shared<AddressPolicy>(), PEER_KEY, SERIAL);
    ASSERT_TRUE(endpoint->open());
    EXPECT_TRUE(hl->write_uint32(0x1000, 0x5u));
    try {
        hl->write_uint32(0x1004, 0x6u);
        FAIL() << "a failed endpoint write must raise";
    } catch (const hololink::TransactionError& e) {
        EXPECT_NE(std::string(e.what()).find("RESPONSE_ERROR_GENERAL"), std::string::npos) << e.what();
    }
    EXPECT_EQ(endpoint->peek(0x1000), 0x5u);
    EXPECT_FALSE(endpoint->has_register(0x1004));
}

// I2c::i2c_transaction (hololink.cpp) queues SW_EVENT=1, SW_EVENT=0 and only then
// CTRL_EVT_APB_TIMEOUT in one WriteData. The run must be bounded by that later value, not by
// whatever APB_TIMEOUT held before the batch -- i.e. the override fires the sequencer after
// the whole pair loop, not synchronously on the SW_EVENT pair.
TEST_F(CpnxVersa100Hololink, ApbTimeoutQueuedAfterSwEventBoundsThisRun)
{
    ASSERT_TRUE(endpoint->open());
    Program p;
    p.poll(0x1010, 0x1, 0x1); // never matches: 0x1010 reads 0
    p.done();
    auto program = batch_of(p.load_pairs());
    ASSERT_TRUE(hololink->write_uint32(program));
    // Stale bound from an earlier transaction: 5,000,000 units = 256 ms.
    constexpr uint32_t stale_units = 5000000u;
    constexpr uint32_t this_units = 0x1000u; // ~210 us
    ASSERT_TRUE(hololink->write_uint32(CTRL_EVT_APB_TIMEOUT, stale_units));
    ASSERT_NEAR(hololink->sequencer().poll_timeout_s(), stale_units * 51.2e-9, 1e-12);
    EXPECT_FALSE(policy->sequencer_trigger_pending());

    auto t0 = std::chrono::steady_clock::now();
    auto batch = batch_of({ { CTRL_EVT_SW_EVENT, 1 }, { CTRL_EVT_SW_EVENT, 0 }, { CTRL_EVT_APB_TIMEOUT, this_units } });
    ASSERT_TRUE(hololink->write_uint32(batch));
    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // The trigger was consumed by the batch and the run used the timeout from the same batch.
    const auto& run = hololink->sequencer().last_run();
    EXPECT_FALSE(policy->sequencer_trigger_pending());
    EXPECT_TRUE(run.ran);
    EXPECT_TRUE(run.error) << "POLL on a zero register must time out";
    EXPECT_EQ(run.polls, 1u);
    EXPECT_NEAR(run.poll_timeout_s, this_units * 51.2e-9, 1e-12);
    EXPECT_NEAR(hololink->sequencer().poll_timeout_s(), this_units * 51.2e-9, 1e-12);
    EXPECT_GE(elapsed_s, this_units * 51.2e-9);
    EXPECT_LT(elapsed_s, stale_units * 51.2e-9) << "ran with the stale bound";
    // SW_EVENT=0 landed before the run, as on the FPGA.
    EXPECT_EQ(hololink->read_uint32(CTRL_EVT_SW_EVENT), 0u);
    EXPECT_NE(hololink->read_uint32(0x284) & ApbSequencer::FSM_ERROR_MASK, 0u);
}

TEST_F(CpnxVersa100Hololink, TriggerRunsAfterPairLoopEvenWhenALaterPairFails)
{
    ASSERT_TRUE(endpoint->open());
    Program p;
    p.wr(0x1000, 0x77);
    p.done();
    auto program = batch_of(p.load_pairs());
    ASSERT_TRUE(hololink->write_uint32(program));
    // The FPGA would already have latched SW_EVENT=1 when the rejected pair arrives.
    auto batch = batch_of({ { CTRL_EVT_SW_EVENT, 1 }, { CTRL_EVT_SW_EVENT, 0 }, { 0x40000000, 3 }, { 0x1004, 4 } });
    EXPECT_THROW(hololink->write_uint32(batch), hololink::TransactionError);
    EXPECT_FALSE(policy->sequencer_trigger_pending());
    EXPECT_TRUE(hololink->sequencer().last_run().ran);
    EXPECT_FALSE(hololink->sequencer().last_run().error) << hololink->sequencer().last_run().message;
    EXPECT_EQ(endpoint->peek(0x1000), 0x77u);
    EXPECT_FALSE(endpoint->has_register(0x1004));
}

// Two SW_EVENT=1 writes in one batch (the FPGA would see a single latched pulse) must run
// the program exactly once. The program first captures 0x1000 into a shadow slot and then
// overwrites 0x1000: a second run would capture the overwritten value instead.
TEST_F(CpnxVersa100Hololink, RepeatedSwEventInOneBatchRunsOnce)
{
    ASSERT_TRUE(endpoint->open());
    endpoint->poke(0x1000, 0x11);
    Program p;
    unsigned slot = p.rd(0x1000);
    p.wr(0x1000, 0xC0FFEE);
    p.done();
    auto program = batch_of(p.load_pairs());
    ASSERT_TRUE(hololink->write_uint32(program));

    auto batch = batch_of({ { CTRL_EVT_SW_EVENT, 1 }, { CTRL_EVT_SW_EVENT, 1 }, { CTRL_EVT_SW_EVENT, 0 } });
    ASSERT_TRUE(hololink->write_uint32(batch));
    EXPECT_FALSE(policy->sequencer_trigger_pending());
    EXPECT_TRUE(hololink->sequencer().last_run().ran);
    EXPECT_FALSE(hololink->sequencer().last_run().error) << hololink->sequencer().last_run().message;
    EXPECT_EQ(hololink->sequencer().last_run().commands, 2u);
    EXPECT_EQ(endpoint->peek(0x1000), 0xC0FFEEu);
    // Captured before the program's own write: proof the program ran only once.
    EXPECT_EQ(hololink->read_uint32(cpnxversa_100_test::PROGRAM_LOCATION + slot * 4), 0x11u);
    EXPECT_EQ(hololink->read_uint32(CTRL_EVT_SW_EVENT), 0u);
}

TEST_F(CpnxVersa100Hololink, ConcurrentAccessIsSerialized)
{
    hololink->start();
    // Four threads hammer disjoint BAR0 words through the overrides; each read must see
    // the value that thread last wrote (access_mutex_ serializes the policy and endpoint).
    constexpr unsigned threads = 4;
    constexpr unsigned iterations = 1000;
    std::atomic<unsigned> mismatches { 0 };
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < threads; t++) {
        workers.emplace_back([&, t] {
            const uint32_t address = 0x1000u + 4u * t;
            for (unsigned i = 0; i < iterations; i++) {
                const uint32_t value = (t << 24) | i;
                hololink->write_uint32(address, value);
                if (hololink->read_uint32(address) != value) {
                    mismatches++;
                }
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    EXPECT_EQ(mismatches.load(), 0u);
    for (unsigned t = 0; t < threads; t++) {
        EXPECT_EQ(endpoint->peek(0x1000u + 4u * t), (t << 24) | (iterations - 1));
    }
}
