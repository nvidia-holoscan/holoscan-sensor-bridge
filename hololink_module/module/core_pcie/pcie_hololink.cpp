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

// PcieHololink: hololink::Hololink whose register seam (write_uint32(WriteData&),
// read_uint32 scalar / block) dispatches straight onto a PCIe endpoint's BAR0 through the
// AddressPolicy. Replaces the UDP transport of src/hololink/core/hololink.cpp
// (start/stop/reset and the three seams) for the cpnxversa_100 module; the rest of the legacy
// class (I2C/SPI/sequencer helpers, configure_hsb, and_uint32/or_uint32) is inherited and
// arrives here through those seams.

#include "pcie_hololink.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <fmt/format.h>

#include "pcie_regs.hpp"
#include <hololink/core/hololink.hpp>
#include <hololink/module/logging.hpp>

// UUID_REGS / uuid_from_word live next to the loopback endpoint.
#include "loopback_pcie_endpoint.hpp"

namespace hololink::module::core_pcie {

namespace {

    std::string uuid_text(const uint8_t* uuid)
    {
        return fmt::format(
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7],
            uuid[8], uuid[9], uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]);
    }

    /// A register word that reads 0 or all-ones is what a design mid-reset (or an
    /// unassigned BAR / downed link) returns; neither is a live value.
    bool live_word(uint32_t value)
    {
        return value != 0u && value != 0xFFFFFFFFu;
    }

    /// The UUID must contain at least one byte that is neither 0x00 nor 0xFF.
    bool live_uuid(const uint8_t* uuid)
    {
        for (size_t i = 0; i < UUID_BYTES; i++) {
            if (uuid[i] != 0x00 && uuid[i] != 0xFF) {
                return true;
            }
        }
        return false;
    }

    constexpr const char* NOT_A_TRANSPORT = "PcieHololink: PCIe does not transport ECB frames; a core path bypassed the "
                                            "read_uint32/write_uint32 seam";

} // namespace

PcieHololink::PcieHololink(std::shared_ptr<PcieEndpointInterface> endpoint,
    std::shared_ptr<AddressPolicy> policy,
    const std::string& peer_key,
    const std::string& serial_number,
    const PcieBoardOptions& options)
    : module_core::LegacyHololinkAccess(peer_key, /*control_port=*/0, serial_number,
        /*sequence_number_checking=*/false)
    // require() throws before the sequencer (below) binds references to *endpoint_ / *policy_.
    , endpoint_(require(std::move(endpoint), "endpoint"))
    , policy_(require(std::move(policy), "address policy"))
    , sequencer_()
    , options_(options)
{
    // The software sequencer is the only engine for APB programs (the endpoint bitfile
    // does not execute CTRL_BUS_EVT/EVT_RAM programs); install it as the policy's SW_EVENT
    // trigger for the lifetime of this object.
    sequencer_ = std::make_unique<ApbSequencer>(*policy_, *endpoint_);
    sequencer_->install();

    // A loopback endpoint (or an endpoint the caller already opened) reports its identity
    // before start(); capture it now so reset() has a reference even without start().
    if (endpoint_->identity().flags & IDENTITY_VERSION_VALID) {
        remember_identity();
    }
}

PcieHololink::~PcieHololink()
{
    // Hololink::~Hololink calls the base stop(), which assumes the UDP sockets and the
    // async-event thread exist when started_ is set. Clear it here first.
    stop();
    // Uninstall the SW_EVENT trigger (it captured `this`) while policy_ is still alive.
    // ~ApbSequencer does this itself; being explicit here pins the order relative to the
    // policy_ shared_ptr, which callers (tests, diagnostics) may keep beyond this object.
    sequencer_.reset();
}

// ---- the register seam ---------------------------------------------------------------------

void PcieHololink::check_aligned(uint32_t address)
{
    if ((address & 3) != 0) {
        throw std::runtime_error(
            fmt::format("Invalid address \"{:#x}\", has to be a multiple of four", address));
    }
}

const char* PcieHololink::describe(uint32_t response_code)
{
    switch (response_code) {
    case RESPONSE_SUCCESS:
        return "RESPONSE_SUCCESS";
    case RESPONSE_ERROR_GENERAL:
        return "RESPONSE_ERROR_GENERAL";
    case RESPONSE_INVALID_ADDR:
        return "RESPONSE_INVALID_ADDR";
    default:
        return "?";
    }
}

bool PcieHololink::write_uint32(WriteData& write_data, std::shared_ptr<Timeout> /*in_timeout*/,
    bool /*retry*/, bool /*sequence_check*/)
{
    // in_timeout / retry / sequence_check: UDP concerns. There is no lossy carrier here, every
    // access completes synchronously with a status, so nothing can time out and nothing is
    // retried or sequence-checked. (On the base, `retry` only governs the "reply carried no
    // response code" case, which cannot occur on this transport.)
    HSB_LOG_DEBUG("write_uint32({})", write_data.stringify());
    const auto& pairs = write_data.data();
    if (pairs.empty()) {
        return true;
    }
    // The base rejects a misaligned address before anything is sent; keep that order so a
    // bad pair never leaves the earlier pairs half-applied.
    for (const auto& [address, value] : pairs) {
        check_aligned(address);
    }

    std::lock_guard<std::mutex> lock(access_mutex_);
    size_t failed_index = pairs.size();
    uint32_t response_code = RESPONSE_SUCCESS;
    for (size_t i = 0; i < pairs.size(); i++) {
        const Result result = policy_->dispatch_write(pairs[i].first, pairs[i].second, *endpoint_);
        if (!result.ok) {
            failed_index = i;
            response_code = result.response_code;
            break;
        }
    }
    // A SW_EVENT armed by any pair runs once, after the whole batch, so a CTRL_EVT_APB_TIMEOUT
    // queued later in the same batch bounds this run -- and it runs even when a later pair
    // failed, as an FPGA that had already latched the earlier writes would.
    if (policy_->sequencer_trigger_pending()) {
        policy_->fire_pending_sequencer_trigger(*endpoint_);
    }
    if (failed_index < pairs.size()) {
        return bad_write_response(response_code,
            fmt::format("write_uint32({}) response_code={:#X}({}) at pair {} address={:#x} value={:#x}",
                write_data.stringify(), response_code, describe(response_code), failed_index,
                pairs[failed_index].first, pairs[failed_index].second));
    }
    return true;
}

uint32_t PcieHololink::read_uint32(uint32_t address, const std::shared_ptr<Timeout>& /*in_timeout*/,
    bool /*sequence_check*/)
{
    check_aligned(address);
    HSB_LOG_DEBUG("read_uint32(address={:#x})", address);
    uint32_t value = 0;
    Result result;
    {
        std::lock_guard<std::mutex> lock(access_mutex_);
        // A read cannot arm the sequencer, and the write that arms it drains it in the same
        // call, so there is nothing to fire here.
        result = policy_->dispatch_read(address, *endpoint_, value);
    }
    if (!result.ok) {
        // The default hook throws TransactionError; honour an application hook that returns
        // instead, the way the base's read path does.
        auto [ok, values] = bad_read_response(result.response_code,
            fmt::format("read_uint32 address={:#x} response_code={}({})", address,
                result.response_code, describe(result.response_code)));
        if (ok && !values.empty()) {
            return values[0];
        }
        return read_timeout_error(fmt::format("read_uint32 address={:#x} failed", address));
    }
    HSB_LOG_DEBUG("read_uint32(address={:#x})={:#x}", address, value);
    return value;
}

std::tuple<bool, std::vector<uint32_t>> PcieHololink::read_uint32(uint32_t address, uint32_t count,
    const std::shared_ptr<Timeout>& /*in_timeout*/, bool /*sequence_check*/)
{
    check_aligned(address);
    HSB_LOG_DEBUG("read_uint32(address={:#x}, count={})", address, count);
    // The whole span has to fit in the 32-bit address space: `address + i * 4` would
    // otherwise wrap and the tail of the block would read low addresses as if they were
    // valid. Refused up front, before anything is dispatched, as an invalid address.
    if (count != 0
        && static_cast<uint64_t>(address) + 4ull * (count - 1) > 0xFFFFFFFFull) {
        return bad_read_response(RESPONSE_INVALID_ADDR,
            fmt::format("read_uint32 address={:#x} count={} response_code={}({}): the block "
                        "runs past the end of the 32-bit address space",
                address, count, RESPONSE_INVALID_ADDR, describe(RESPONSE_INVALID_ADDR)));
    }
    std::vector<uint32_t> values(count, 0u);
    std::lock_guard<std::mutex> lock(access_mutex_);
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t word_address = address + i * 4u;
        const Result result = policy_->dispatch_read(word_address, *endpoint_, values[i]);
        if (!result.ok) {
            return bad_read_response(result.response_code,
                fmt::format("read_uint32 address={:#x} count={} response_code={}({}) at address={:#x}",
                    address, count, result.response_code, describe(result.response_code),
                    word_address));
        }
    }
    return { true, std::move(values) };
}

void PcieHololink::send_control(const std::vector<uint8_t>& /*request*/)
{
    throw std::logic_error(NOT_A_TRANSPORT);
}

std::vector<uint8_t> PcieHololink::receive_control(const std::shared_ptr<Timeout>& /*timeout*/)
{
    throw std::logic_error(NOT_A_TRANSPORT);
}

// ---- lifecycle -----------------------------------------------------------------------------

void PcieHololink::remember_identity()
{
    const PcieIdentity id = endpoint_->identity();
    expected_bdf_ = id.bdf;
    std::memcpy(expected_uuid_, id.uuid, UUID_BYTES);
    identity_known_ = true;
    HSB_LOG_DEBUG("cpnxversa_100 identity: bdf={} uuid={} hsb_version={:#x} hsb_date={} minor={}",
        expected_bdf_, uuid_text(expected_uuid_), id.hsb_version, id.hsb_date, id.minor);
}

void PcieHololink::check_msix_allocation()
{
    // The vector layout is the FPGA's (vector 0 control events, 8 + 2n / 9 + 2n per sensor
    // interface); the kernel asks for every vector the function advertises and binds with
    // fewer when the host's MSI budget is short. That is a degraded host: the sensors whose
    // RX vector was not allocated cannot be received, and anything that waits on a vector
    // must first ask msix_vector_allocated(). Be loud about it here, once per start(), and
    // refuse an endpoint without even the control-event vector.
    using namespace hololink::pcie;
    const PcieIdentity id = endpoint_->identity();
    msix_vectors_allocated_ = id.num_msix_vectors;
    const uint32_t advertised = id.num_msix_vectors_advertised;
    if (msix_vectors_allocated_ <= MSIX_CONTROL_EVENT_VECTOR) {
        throw std::runtime_error(fmt::format(
            "PcieHololink: no MSI-X vector is allocated on {} (bdf={}; the FPGA advertises {}): "
            "MSI-X is required for control events and frame completions; see the hololink_pcie "
            "driver's dmesg",
            endpoint_->minor(), endpoint_->bdf(), advertised));
    }
    if (msix_vectors_allocated_ < MSIX_MIN_VECTORS) {
        HSB_LOG_ERROR("PcieHololink: MSI-X UNDER-ALLOCATED on {} (bdf={}): {} vectors allocated of "
                      "{} advertised, fewer than the {} the layout needs for control events and "
                      "sensor 0; control events work, no sensor can be received on this host",
            endpoint_->minor(), endpoint_->bdf(), msix_vectors_allocated_, advertised,
            MSIX_MIN_VECTORS);
        return;
    }
    if (advertised != 0 && msix_vectors_allocated_ < advertised) {
        HSB_LOG_ERROR("PcieHololink: MSI-X UNDER-ALLOCATED on {} (bdf={}): the kernel allocated {} "
                      "of the {} vectors the FPGA advertises; only sensors 0..{} have their RX "
                      "vector and can be received on this host, a receiver on any other sensor "
                      "will be refused (the driver's dmesg says why the host gave it fewer, "
                      "typically a shared MSI pool on this root port)",
            endpoint_->minor(), endpoint_->bdf(), msix_vectors_allocated_, advertised,
            msix_sifs_served(msix_vectors_allocated_) - 1);
        return;
    }
    HSB_LOG_DEBUG("PcieHololink: {} MSI-X vectors allocated on {} ({} advertised): sensors 0..{}",
        msix_vectors_allocated_, endpoint_->bdf(), advertised,
        msix_sifs_served(msix_vectors_allocated_) - 1);
}

void PcieHololink::program_i2c_timing()
{
    using namespace hololink::pcie;
    // Both offsets are inside BAR0 and ForwardIdentity in the policy, so these go through the
    // seam like any other register write (a failure surfaces as TransactionError).
    const uint32_t clk_cnt = policy_->i2c_clk_cnt();
    write_uint32(I2C_CTRL_BASE + I2C_CLK_CNT, clk_cnt);
    write_uint32(I2C_CTRL_BASE + I2C_TIMEOUT, I2C_TIMEOUT_VALUE);
    HSB_LOG_INFO("cpnxversa_100 I2C timing: APB {} Hz, CLK_CNT={} (SCL ~{} Hz), TIMEOUT={}",
        policy_->apb_clk_hz(), clk_cnt, policy_->apb_clk_hz() / (2u * clk_cnt), I2C_TIMEOUT_VALUE);
}

bool PcieHololink::release_sensor_resets()
{
    using namespace hololink::pcie;
    // SW_SEN_RST is active low with reset value 0. On the CertusPro-NX Versa bit 0 is wired
    // to the IMX258's reset pin on J37, so a design fresh from configuration holds the
    // camera in reset and its very first I2C transaction NAKs; the Versa bringup tooling
    // (tools/hololink_pcie_bringup/examples/cpnx_versa_imx258/board.py, set_camera_reset())
    // drives exactly this bit before touching the sensor. Releasing on every start() is a
    // no-op where the bits are already 1 and the required power-on release where they are
    // 0. It is also the end state the Ethernet
    // trigger_reset() intends -- it writes 0x3 *before* pulsing SYS_RST, which puts the word
    // back to 0, so reset() restores it once the design is back. Release, never pulse, so a
    // sibling another process may be using is not restarted; a sensor that has been held in
    // reset since power-up has had its reset pulse. Returns true when the word was changed,
    // so the caller can allow the sensor its release settle time.
    const uint32_t value = read_uint32(HLNK_CTRL_1);
    if ((value & HLNK_CTRL_1_SW_SEN_RST_MASK) == HLNK_CTRL_1_SW_SEN_RST_MASK) {
        HSB_LOG_DEBUG("cpnxversa_100: sensor resets already released (HLNK_CTRL_1={:#x})", value);
        return false;
    }
    const uint32_t released = value | HLNK_CTRL_1_SW_SEN_RST_MASK;
    write_uint32(HLNK_CTRL_1, released);
    HSB_LOG_INFO("cpnxversa_100: SW_SEN_RST released (HLNK_CTRL_1 {:#x} -> {:#x})", value, released);
    return true;
}

void PcieHololink::start()
{
    // Calling start is idempotent (same latch as Hololink::start()).
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true)) {
        return;
    }
    bool opened_here = false;
    try {
        if (!endpoint_->is_open()) {
            if (!endpoint_->open()) {
                throw std::runtime_error(fmt::format(
                    "PcieHololink: could not open PCIe endpoint minor={}", endpoint_->minor()));
            }
            opened_here = true;
        }
        if (!identity_known_) {
            remember_identity();
        }
        check_msix_allocation();
        // On a board whose image survives it, the Ethernet bring-up's SYS_RST: before any
        // word below is programmed, since the reset zeroes them all (I2C timing, HLNK_CTRL_1,
        // the control-event ring words), and only when no sensor on the endpoint is armed.
        if (options_.sys_rst_at_bringup) {
            bringup_reset_if_quiet();
        }
        program_i2c_timing();
        // Take the sensors out of reset before anything talks to them over I2C. On the
        // Versa this is the camera's hardware reset (see release_sensor_resets()); give a
        // sensor that was actually held in reset its release settle time, the same
        // SENSOR_RESET_SETTLE_MS the Versa bringup tooling waits after releasing it.
        if (release_sensor_resets()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(SENSOR_RESET_SETTLE_MS));
        }
        // The PCIe counterpart of the Ethernet async-event socket + thread, armed before
        // configure_hsb() as there: from here on every event RISING / FALLING select lands
        // in the ring and reaches the AsyncEventListeners.
        start_control_events();
        // Reads HSB_VER/HSB_DATE, primes PTP (shadowed), clears CTRL_EVT (the CLEAR-all now
        // reaches the FPGA) and installs the null sequence -- all through the read_uint32 /
        // write_uint32 overrides.
        configure_hsb();
    } catch (...) {
        // Leave the object exactly as it was: not started, and without holding the device
        // fd / BAR0 mapping this call acquired (stop() would be a no-op with started_ clear).
        started_ = false;
        stop_control_events();
        if (opened_here) {
            endpoint_->close();
        }
        throw;
    }
    started_ = true;
    HSB_LOG_INFO("cpnxversa_100 started: minor={} bdf={}", endpoint_->minor(), endpoint_->bdf());
}

void PcieHololink::stop()
{
    if (!started_.exchange(false)) {
        return;
    }
    // Join the ring thread and disarm the endpoint while the device is still open.
    stop_control_events();
    {
        // Do not pull the mapping out from under an access in flight on another thread.
        std::lock_guard<std::mutex> lock(access_mutex_);
        endpoint_->close();
    }
    HSB_LOG_DEBUG("cpnxversa_100 stopped: minor={}", endpoint_->minor());
}

bool PcieHololink::probe_live_identity(uint32_t& hsb_version, uint8_t uuid[UUID_BYTES])
{
    using Status = PcieEndpointInterface::Status;
    std::lock_guard<std::mutex> lock(access_mutex_);
    if (!endpoint_->is_open() && !endpoint_->open()) {
        return false;
    }
    hsb_version = 0;
    if (endpoint_->bar_read32(hololink::pcie::HSB_VER, hsb_version) != Status::SUCCESS
        || !live_word(hsb_version)) {
        return false;
    }
    for (size_t i = 0; i < 4; i++) {
        uint32_t word = 0;
        if (endpoint_->bar_read32(UUID_REGS[i], word) != Status::SUCCESS) {
            return false;
        }
        uuid_from_word(word, uuid, i * 4);
    }
    return live_uuid(uuid);
}

void PcieHololink::bringup_reset_if_quiet()
{
    using namespace hololink::pcie;
    // DP_PKT_VIP_MASK is the one word that says whether any sensor on the endpoint is armed,
    // by this process or another: the kernel module clears it when the fd that owned the DMA
    // memory closes (quiesce_on_release), so a bit still set is a live holder, whose stream
    // the reset would cut. Nothing else gates it: this is the bring-up of a board nobody is
    // using, the moment the Ethernet SDK resets too.
    const uint32_t vip_mask = read_uint32(DP_PKT_BASE + DP_PKT_VIP_MASK);
    if (vip_mask != 0) {
        HSB_LOG_INFO("cpnxversa_100: no bring-up SYS_RST on {}: DP_PKT_VIP_MASK={:#x}, a sensor is "
                     "armed (another process is streaming)",
            endpoint_->bdf(), vip_mask);
        return;
    }
    HSB_LOG_INFO("cpnxversa_100: pulsing SYS_RST at bring-up on {} (no sensor armed): the design "
                 "starts this run with no packetizer state from the previous one",
        endpoint_->bdf());
    pulse_sys_rst_and_reidentify();
    bringup_resets_++;
}

void PcieHololink::reset()
{
    // 0x08 <- 0, 0x08 <- 3, then 0x04 <- 0x8 (SYS_RST). Every one of these is forwarded to
    // the FPGA; the last one genuinely resets the design, so we never trust the pre-reset
    // identity afterwards. On the CertusPro-NX Versa bitfiles the sensor receive path does
    // not come back from SYS_RST until the FPGA is reconfigured (AGX Orin, 0x5c694fdc: one
    // reset left every later run -- this module's and the reference player's -- capturing
    // nothing while the sensor kept emitting), so there reset() means "reload the design
    // afterwards", not "drive it into a known state". Say so every time it is called on a
    // board that has not declared otherwise (PcieBoardOptions::sys_rst_at_bringup).
    if (!options_.sys_rst_at_bringup) {
        HSB_LOG_WARN("cpnxversa_100 reset: pulsing SYS_RST on {}; on this board's bitfiles the sensor "
                     "receive path stays dead afterwards until the FPGA is reconfigured",
            endpoint_->bdf());
    }
    pulse_sys_rst_and_reidentify();

    // Re-program the I2C timing the reset wiped and take the sensor receive paths out of the
    // reset SYS_RST put them back into, then let the legacy class reconfigure HSB and notify
    // the registered ResetControllers.
    program_i2c_timing();
    if (release_sensor_resets()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(SENSOR_RESET_SETTLE_MS));
    }
    // SYS_RST cleared the ring words; the allocation, the vector enable and the thread are
    // the host's and survived, so re-arming is three register writes.
    if (control_events_) {
        control_events_->reprogram();
    }
    post_reset_configuration();
}

void PcieHololink::pulse_sys_rst_and_reidentify()
{
    trigger_reset();

    // Wait for the design to answer again. This must be a *live* BAR0 probe: on the
    // driver-backed endpoint identity() is served by HL_PCIE_IOC_IDENTITY, which reports
    // hsb_version / VERSION_VALID from the driver's probe-time cache and only re-reads the
    // UUID, so it says "valid" while the FPGA is still mid-reset. Reading HSB_VER and the
    // UUID registers directly returns 0 / all-ones until the design is back. The loopback
    // answers immediately, so the loop exits on its first pass there.
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(reset_identity_timeout_s_));
    uint32_t hsb_version = 0;
    uint8_t uuid[UUID_BYTES] = { 0 };
    while (true) {
        const bool live = probe_live_identity(hsb_version, uuid);
        if (live && (!identity_known_ || std::memcmp(uuid, expected_uuid_, UUID_BYTES) == 0)) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            if (live) {
                // The design is answering, but it is not the board we started with.
                throw std::runtime_error(fmt::format(
                    "PcieHololink: after reset the endpoint reports UUID {} but {} was expected",
                    uuid_text(uuid), uuid_text(expected_uuid_)));
            }
            throw std::runtime_error(fmt::format(
                "PcieHololink: PCIe endpoint minor={} did not come back within {} s after reset "
                "(HSB_VER reads {:#010x})",
                endpoint_->minor(), reset_identity_timeout_s_, hsb_version));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(RESET_POLL_INTERVAL_MS));
    }

    // The BDF is bound to the PCI device the fd was opened on and survives SYS_RST; the
    // driver (or sysfs) is authoritative for it.
    const PcieIdentity id = endpoint_->identity();
    if (!identity_known_) {
        // Nothing to compare against (never started); adopt what the endpoint reports.
        remember_identity();
    } else if (id.bdf != expected_bdf_) {
        throw std::runtime_error(fmt::format(
            "PcieHololink: after reset the endpoint reports BDF '{}' but '{}' was expected",
            id.bdf, expected_bdf_));
    }
    HSB_LOG_INFO("cpnxversa_100 reset: minor={} bdf={} re-identified, hsb_version={:#x}",
        id.minor, id.bdf, hsb_version);
}

void PcieHololink::start_control_events()
{
    if (control_events_) {
        return;
    }
    auto ring = std::make_unique<ControlEventRing>(*endpoint_,
        [this](const ControlEventRing::Record& record) { deliver_control_event(record); });
    ring->start();
    control_events_ = std::move(ring);
}

void PcieHololink::stop_control_events()
{
    if (!control_events_) {
        return;
    }
    control_events_->stop();
    control_events_.reset();
}

void PcieHololink::deliver_control_event(const ControlEventRing::Record& record)
{
    // On an Ethernet HSB an event whose CTRL_EVT_APB_INTERRUPT_EN bit is set runs the
    // sequencer program at APB_RAM[event] in the FPGA, and the datagram tells the host it
    // happened. This bitfile runs no sequencer programs, so the software sequencer runs them
    // here, under the same lock the register seam holds while it runs them for SW_EVENT.
    // SW_EVENT itself is excluded: its program runs synchronously in write_uint32() when the
    // SDK writes CTRL_EVT_SW_EVENT (that write never reaches the FPGA), so a software-event
    // record -- raised only by a write to the register on the endpoint directly, as the
    // hardware self-test does -- must not run it a second time.
    {
        std::lock_guard<std::mutex> lock(access_mutex_);
        const uint32_t apb_enabled = policy_->shadow_read(AddressPolicy::CTRL_EVT_APB_INTERRUPT_EN)
            & ~(1u << ApbSequencer::SW_EVENT);
        uint32_t pending = record.interrupt_active & apb_enabled;
        for (uint32_t event = 0; pending != 0 && event < 32; event++) {
            const uint32_t bit = 1u << event;
            if ((pending & bit) == 0) {
                continue;
            }
            pending &= ~bit;
            try {
                if (!sequencer_->run_event(event)) {
                    HSB_LOG_ERROR("cpnxversa_100: sequencer program for event {} failed: {}", event,
                        sequencer_->last_run().message);
                }
            } catch (const std::exception& e) {
                HSB_LOG_ERROR("cpnxversa_100: sequencer program for event {} threw: {}", event, e.what());
            }
        }
    }
    ControlEventObserver observer;
    {
        std::lock_guard<std::mutex> lock(observer_mutex_);
        observer = control_event_observer_;
    }
    if (observer) {
        try {
            observer(record);
        } catch (const std::exception& e) {
            HSB_LOG_ERROR("cpnxversa_100: control-event observer threw: {}", e.what());
        }
    }
    dispatch_async_event(record.interrupt_active, record.interrupt_state, record.timestamp_s,
        record.timestamp_ns);
}

void PcieHololink::set_control_event_observer(ControlEventObserver observer)
{
    std::lock_guard<std::mutex> lock(observer_mutex_);
    control_event_observer_ = std::move(observer);
}

} // namespace hololink::module::core_pcie
