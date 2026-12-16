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

// PcieReceiver: module-native port of the reference bring-up tree's receiver.
// Same start / monitor / accounting logic (including the b2daa252 newest-slot fix) and the
// same metadata decoder (parse_rx_metadata, from dma_rx_ring.cpp); the register programming
// that used to sit next to them lives in the cpnxversa_100 module's PcieDataChannelV1, which
// reads this receiver through PcieReceiverAttachmentV1. The device fd is a
// PcieDeviceAccessInterface.

#include "hololink/module/operators/pcie_receiver.hpp"
#include "hololink/module/operators/pcie_metadata_scan.hpp"
#include "pcie_regs.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <optional>
#include <stdexcept>
#include <string>

#include <fmt/format.h>

#include <hololink/core/deserializer.hpp>
#include <hololink/module/cuda_unique.hpp>
#include <hololink/module/logging.hpp>

namespace hololink::module::pcie {

namespace {

    // Bounded monitor wait, so stop() / close() are noticed promptly.
    constexpr uint32_t MONITOR_WAIT_MS = 100;
    constexpr unsigned METADATA_SETTLE_MS = 50; ///< bound on metadata landing after the MSI-X
    constexpr unsigned METADATA_POLL_MS = 1;
    /// Completions in a row that found nothing deliverable while at least one slot held a
    /// decoded, unseen frame that was only "older" than the last delivered one: at that point
    /// the endpoint's frame counter has evidently restarted (sensor or packetizer reset, a
    /// design reset, a block of another run picked first) and the last delivered number is
    /// no longer a reference. ~0.5 s at the settle bound.
    constexpr unsigned RESYNC_AFTER_MISSES = 8;
    /// Full per-slot dumps accompany the first few misses and then every Nth.
    constexpr uint64_t MISS_DUMP_EVERY = 100;

    /// The HSB end-of-frame block is 48 bytes; the endpoint never writes the rest of the
    /// 128-byte block, so anything there came from an overrun and may be zeroed again.
    constexpr size_t METADATA_HEAD_BYTES = 0x30;
    /// The endpoint's flags word uses its low bits (unsync, bpw_only). A block whose padding
    /// is zero but whose head is pixel data (an overrun passed through it and its padding was
    /// cleared since) would otherwise parse as a frame with a random frame number and byte
    /// count; its flags word is the field that gives it away.
    constexpr uint32_t FLAGS_IMPLAUSIBLE_MASK = 0xFFFF0000u;

    // Teardown (PcieReceiver::close): the drain bound and the watch interval are two frame
    // periods, clamped, or the unmeasured default; a drained completion gets a margin for the
    // data behind it; the watch gives up and holds the ring after this many dirty rounds; the
    // canary covers the first bytes of a slot window.
    //
    // Two periods is what makes a sample of the ring enough. The watch looks at the first
    // bytes of each slot window and at every metadata block, not at where the endpoint is
    // writing; but an endpoint that is still streaming ends a frame (rewriting that slot's
    // block) and starts the next (overwriting a canary) within any two periods, wherever in
    // a frame it was when the watch began. An interval shorter than that could fall entirely
    // inside one frame's body and see nothing, so the cap is high enough for a 1 Hz sensor;
    // at 8 Hz and above the interval is what it was with the earlier 250 ms cap.
    constexpr unsigned TEARDOWN_INTERVAL_FLOOR_MS = 40;
    constexpr unsigned TEARDOWN_INTERVAL_CAP_MS = 2000;
    constexpr unsigned TEARDOWN_INTERVAL_UNMEASURED_MS = 100;
    constexpr unsigned DRAIN_MARGIN_MS = 2;
    constexpr unsigned WATCH_ROUNDS = 8;
    constexpr size_t CANARY_BYTES = 64;
    constexpr const char* DRAIN_ENV = "HOLOLINK_PCIE_RX_DRAIN_MS";
    constexpr const char* WATCH_ENV = "HOLOLINK_PCIE_RX_WATCH_MS";

    /// A non-negative millisecond count from the environment, or nullopt when unset or
    /// unparsable (logged).
    std::optional<unsigned> env_ms(const char* name)
    {
        const char* value = std::getenv(name);
        if (!value || !*value) {
            return std::nullopt;
        }
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || parsed > 0xFFFFFFFFul) {
            HSB_LOG_WARN("PcieReceiver: ignoring {}='{}' (expected a millisecond count)", name, value);
            return std::nullopt;
        }
        return static_cast<unsigned>(parsed);
    }

    /// A ring close() could not prove quiet: everything that keeps its memory addressable by
    /// the endpoint, parked until the process exits (see PcieReceiver::close).
    struct HeldRing {
        std::shared_ptr<PcieDeviceAccessInterface> access;
        HostCoherentBuffer host;
        DmaMapping mapping;
    };
    std::mutex& held_rings_mutex()
    {
        static std::mutex mutex;
        return mutex;
    }
    std::vector<HeldRing>& held_rings_list()
    {
        static std::vector<HeldRing> rings;
        return rings;
    }

    /// Fixed-offset field reads out of a slot's metadata block, bounds-checked by the
    /// (header-only) core Deserializer: a fetch past the block fails and leaves the field
    /// untouched.
    struct MetadataFields {
        explicit MetadataFields(const uint8_t* raw, size_t size)
            : block(raw, size)
        {
        }
        bool be32(size_t offset, uint32_t& value) { return block.reset(offset) && block.next_uint32_be(value); }
        bool be16(size_t offset, uint16_t& value) { return block.reset(offset) && block.next_uint16_be(value); }
        bool be64(size_t offset, uint64_t& value) { return block.reset(offset) && block.next_uint64_be(value); }
        hololink::core::Deserializer block;
    };

} // namespace

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

RxMetadata parse_rx_metadata(const uint8_t* raw, size_t size, uint32_t slot, uint8_t fill)
{
    RxMetadata metadata;
    metadata.slot = slot;
    if (!raw || size < RX_METADATA_BYTES) {
        return metadata;
    }

    // An untouched slot still holds the fill pattern the ring was primed with.
    if (std::all_of(raw, raw + RX_METADATA_BYTES, [fill](uint8_t b) { return b == fill; })) {
        return metadata;
    }
    metadata.written = true;

    // The HSB end-of-frame block is 48 bytes; the endpoint zero-fills the rest of the
    // 128-byte block. Anything else in the padding is not a block this receiver can read.
    if (!std::all_of(raw + 0x30, raw + RX_METADATA_BYTES, [](uint8_t b) { return b == 0; })) {
        return metadata;
    }
    metadata.parsed = true;
    MetadataFields fields(raw, RX_METADATA_BYTES);
    fields.be32(0x00, metadata.flags);
    fields.be64(0x18, metadata.valid_bytes);
    fields.be16(0x22, metadata.frame_number);
    return metadata;
}

// ---------------------------------------------------------------------------
// PcieReceiver
// ---------------------------------------------------------------------------

PcieReceiver::PcieReceiver(std::shared_ptr<PcieDeviceAccessInterface> access,
    const RxRingConfig& config,
    CUdeviceptr buffer,
    size_t buffer_size,
    FrameBufferSource source)
    : access_(std::move(access))
    , buffer_(source == FrameBufferSource::DeviceAccess ? 0 : buffer)
    , buffer_size_(source == FrameBufferSource::DeviceAccess ? 0 : buffer_size)
    , config_(config)
    , layout_(RxRingLayout::compute(config))
    , source_(source)
{
    if (!access_) {
        throw std::runtime_error("PcieReceiver: no device access");
    }
    // The device identity (bdf, requester id, vector count) for logging and the vector
    // bounds checks; taken once, here, so it is available from construction.
    identity_ = access_->identity();
    drain_ms_override_ = env_ms(DRAIN_ENV);
    watch_ms_override_ = env_ms(WATCH_ENV);
}

void PcieReceiver::set_teardown_timing(std::optional<unsigned> drain_ms, std::optional<unsigned> watch_ms)
{
    drain_ms_override_ = drain_ms;
    watch_ms_override_ = watch_ms;
}

void PcieReceiver::set_watch_round_hook(std::function<void(unsigned)> hook)
{
    watch_round_hook_ = std::move(hook);
}

size_t PcieReceiver::held_rings()
{
    std::lock_guard<std::mutex> lock(held_rings_mutex());
    return held_rings_list().size();
}

PcieReceiver::~PcieReceiver()
{
    close();
}

bool PcieReceiver::start()
{
    if (const char* error = layout_.validate()) {
        HSB_LOG_ERROR("PcieReceiver: {}", error);
        return false;
    }
    if (config_.disable_metadata) {
        // blocking_monitor() finds completed frames only by scanning the per-slot metadata
        // blocks; with MD_DISABLE programmed the endpoint writes none and every completion
        // would be a miss. The attachment interface carries the flag for receivers that
        // track frames another way; this one cannot honour it.
        HSB_LOG_ERROR("PcieReceiver: disable_metadata is not supported by this receiver (frames "
                      "are found through the metadata blocks)");
        return false;
    }

    // Make the frame buffer addressable by the endpoint. Caller: its device allocation,
    // dma-buf exported through the driver. DeviceAccess: the device access allocates
    // coherent host memory through the driver and registers it with CUDA, for a GPU that
    // cannot export (an integrated GPU). Either way the endpoint writes straight into the
    // memory the consumer reads; nothing is copied.
    PcieStatus status;
    if (source_ == FrameBufferSource::DeviceAccess) {
        status = access_->alloc_host_coherent(layout_.required_bytes(), host_);
        if (status == PcieStatus::SUCCESS) {
            buffer_ = host_.device;
            buffer_size_ = host_.size;
            mapping_ = host_.mapping;
        }
    } else {
        status = access_->import_dmabuf(buffer_, buffer_size_, mapping_);
    }
    if (status != PcieStatus::SUCCESS) {
        HSB_LOG_ERROR("PcieReceiver: could not make the frame buffer addressable by {}: {}",
            access_->description(), to_string(status));
        return false;
    }
    mapped_ = true;

    // The address-generator constraints on the mapping the channel is about to program.
    if (const char* error = layout_.validate_buffer(mapping_.iova, buffer_size_)) {
        HSB_LOG_ERROR("PcieReceiver: {} (iova={:#x} size={:#x})", error, mapping_.iova, buffer_size_);
        close();
        return false;
    }

    // This sensor's RX vector: check the kernel allocated it and that MSI-X is up. The
    // driver answers -EINVAL (INVALID_DEVICE) for a vector at or beyond its allocation, so
    // an under-allocated host fails here, before anything is armed. reset_count zeroes the
    // vector's counter so the baseline wait below starts from a known value.
    const uint32_t vector = config_.vector;
    MsixVectorInfo info;
    status = access_->msix_info(vector, true, info);
    if (status == PcieStatus::INVALID_DEVICE) {
        HSB_LOG_ERROR("PcieReceiver: MSI-X UNDER-ALLOCATED on {}: sensor {} completes on vector {}, "
                      "which the kernel did not allocate (the device identity reports {} of {} "
                      "advertised vectors; sensors 0..{} can be received, see the driver's dmesg "
                      "for why the host gave it fewer)",
            access_->description(), config_.sensor, vector, identity_.num_msix_vectors,
            identity_.num_msix_vectors_advertised,
            static_cast<int64_t>(::hololink::pcie::msix_sifs_served(identity_.num_msix_vectors)) - 1);
        close();
        return false;
    }
    if (status != PcieStatus::SUCCESS) {
        HSB_LOG_ERROR("PcieReceiver: MSIX_INFO for vector {} on {} failed: {}", vector,
            access_->description(), to_string(status));
        close();
        return false;
    }
    msix_vectors_ = info.num_vectors;
    if (vector >= info.num_vectors) {
        HSB_LOG_ERROR("PcieReceiver: MSI-X UNDER-ALLOCATED on {}: sensor {} completes on vector {}, "
                      "but the kernel allocated only {} vectors ({} advertised by the FPGA); sensors "
                      "0..{} can be received on this host, this one cannot",
            access_->description(), config_.sensor, vector, info.num_vectors,
            identity_.num_msix_vectors_advertised,
            static_cast<int64_t>(::hololink::pcie::msix_sifs_served(info.num_vectors)) - 1);
        close();
        return false;
    }
    if (!info.enabled) {
        HSB_LOG_ERROR("PcieReceiver: MSI-X is not enabled on {}", access_->description());
        close();
        return false;
    }

    // Baseline the interrupt counter before the channel arms, so the first wait cannot miss a
    // completion that lands between arming and the first wait_frame().
    status = access_->wait_frame(vector, 0, 0, last_irq_count_);
    if (status == PcieStatus::FAILED) {
        // TIMEOUT only says no completion has landed yet. FAILED is the MSIX_WAIT ioctl
        // itself failing, which every wait in blocking_monitor() would hit too: fail here
        // rather than return success and let the monitor discover it.
        HSB_LOG_ERROR("PcieReceiver: could not baseline MSI-X vector {} on {}: {}", vector,
            access_->description(), to_string(status));
        close();
        return false;
    }

    // Turn the vector on. The kernel owns the MSI-X table, so this is the only interrupt
    // step anywhere in userspace: the driver enable_irq()s the vector for this fd (refcounted
    // across fds) and disables it again in close() or when the fd goes away. Done before the
    // channel arms; a completion that lands before the monitor's first wait is pending in
    // hardware, not lost. An older driver without the ioctl cannot deliver completions to a
    // receiver that no longer programs the table itself, so that is a hard failure.
    uint32_t refs = 0;
    status = access_->msix_ctrl(vector, true, refs);
    if (status != PcieStatus::SUCCESS) {
        HSB_LOG_ERROR("PcieReceiver: could not enable MSI-X vector {} on {}: {}", vector,
            access_->description(), to_string(status));
        close();
        return false;
    }
    vector_enabled_ = true;
    if (refs > 1) {
        HSB_LOG_INFO("PcieReceiver: vector {} on {} is now held enabled by {} fds", vector,
            access_->description(), refs);
    }

    // The monitor finds written slots by scanning metadata rather than tracking the
    // endpoint's write pointer (which persists across runs and is not reset by programming
    // BUF_PTR_RANGE), so no stale block may look like a frame of this run.
    clear_metadata_blocks();
    // The scan itself: one kernel over every slot on the ring's GPU when there is one to
    // build it for, else one read per slot.
    // The caller's context is remembered, not just the scanner's: the per-slot reads of a
    // caller-owned device ring need it current on the monitor thread whether or not a scan
    // kernel could be built.
    if (cuCtxGetCurrent(&ring_cuda_context_) != CUDA_SUCCESS) {
        ring_cuda_context_ = nullptr;
    }
    scanner_ = make_metadata_scanner();
    scan_entries_.assign(layout_.num_buffers, SlotScan {});
    device_scans_ = 0;
    frames_ = 0;
    dropped_ = 0;
    extended_frame_number_ = 0;
    have_last_frame_ = false;
    delivered_ = 0;
    miss_streak_ = 0;
    misses_ = 0;
    delivered_frame_per_slot_.assign(layout_.num_buffers, -1);
    unparsed_slots_.clear();
    frame_period_ns_ = 0;
    have_completion_time_ = false;
    recent_slots_[0] = recent_slots_[1] = -1;
    oversize_frames_ = 0;
    padding_cleared_ = 0;
    held_ = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        frame_pending_ = false;
    }
    running_ = true;
    HSB_LOG_INFO("PcieReceiver: ready on {} sensor {} at iova={:#x} ({} memory, metadata scanned "
                 "{}, requester_id={:#x} frame_bytes={:#x} slot_stride={:#x} buffers={} "
                 "msix_vector={} enabled); awaiting the channel's attach",
        access_->description(), config_.sensor, mapping_.iova,
        source_ == FrameBufferSource::DeviceAccess ? "host-coherent" : "caller's device",
        scanner_ ? "by a GPU kernel" : "on the CPU", identity_.requester_id, layout_.frame_bytes,
        layout_.slot_stride, layout_.num_buffers, vector);
    return true;
}

void PcieReceiver::stop()
{
    // The running_ transition happens under mutex_ so a get_next_frame() caller cannot test
    // [frame_pending_ || !running_], see it false, and then miss the notify below (a lost
    // wakeup that would have stranded it for the full timeout). No register is touched: the
    // endpoint is disarmed by the channel's detach_receiver().
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
    }
    // Wake anyone parked in get_next_frame; the monitor rechecks running_ on return.
    frame_available_.notify_all();
}

void PcieReceiver::close()
{
    close_ring(/*keep_ring=*/false);
}

void PcieReceiver::close_keeping_ring()
{
    close_ring(/*keep_ring=*/true);
}

void PcieReceiver::close_ring(bool keep_ring)
{
    stop();

    // A completion that landed before the channel disarmed and the monitor's wait_frame()
    // returned is still being processed: read_slot_metadata() reads out of the mapping, so
    // the mapping must outlive that read. Wait for the monitor to leave
    // blocking_monitor() before releasing -- unless this IS the monitor thread (a
    // frame_ready callback closing the receiver), which cannot wait for itself.
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (monitor_active_ && monitor_thread_id_ != std::this_thread::get_id()) {
            monitor_exited_.wait(lock, [this] { return !monitor_active_; });
        }
    }

    // The channel has disarmed by now (detach_receiver precedes close in the operator), but
    // the disarm gates the next frame, not the one in flight: wait for that frame's
    // completion, then make sure nothing else is still landing in the ring, both while the
    // mapping is still there to land in. Only a receiver whose vector was enabled can have
    // been armed.
    // A caller whose channel did not confirm the disarm gets neither: the endpoint may
    // still be armed, and a ring that is quiet now can be written the moment a sensor starts.
    const bool was_live = vector_enabled_;
    std::string hold_reason;
    if (keep_ring) {
        hold_reason = "the channel did not confirm the disarm, so the endpoint may still be "
                      "armed to write into it";
    } else if (was_live) {
        drain_in_flight();
        switch (watch_for_writes()) {
        case WatchResult::Quiet:
            break;
        case WatchResult::Written:
            hold_reason = fmt::format("the endpoint is still writing into it after the disarm, the "
                                      "drain and {} watch rounds",
                WATCH_ROUNDS);
            break;
        case WatchResult::Unobserved:
            hold_reason = "the write watch could not read it, so nothing shows that the endpoint "
                          "has stopped writing into it";
            break;
        }
    }

    // The monitor has left (or is this thread), so no scan is in flight: drop the scanner
    // before the memory it reads goes away. Its teardown binds its own context.
    scanner_.reset();
    ring_cuda_context_ = nullptr;

    // Interrupt off before the memory goes: the driver's disable waits for a handler in
    // flight, so nothing can wake a waiter on this vector afterwards.
    if (vector_enabled_) {
        uint32_t refs = 0;
        const PcieStatus status = access_->msix_ctrl(config_.vector, false, refs);
        if (status != PcieStatus::SUCCESS) {
            HSB_LOG_WARN("PcieReceiver: could not disable MSI-X vector {} on {}: {} (the driver "
                         "drops it when the fd closes)",
                config_.vector, access_->description(), to_string(status));
        }
        vector_enabled_ = false;
    }

    if (mapped_ && !hold_reason.empty()) {
        hold_ring(hold_reason);
    }
    if (mapped_) {
        access_->release(mapping_.handle);
        mapped_ = false;
        mapping_ = DmaMapping {};
    }
    if (was_live) {
        HSB_LOG_INFO("PcieReceiver: closed {} sensor {}: completions={} delivered={} dropped={} "
                     "misses={} resyncs={} oversize_frames={} padding_cleared={}{}",
            access_->description(), config_.sensor, frames_, delivered_, dropped_, misses_,
            resyncs_, oversize_frames_, padding_cleared_, held_ ? " RING HELD" : "");
    }
    if (source_ == FrameBufferSource::DeviceAccess) {
        // Drop this receiver's hold on the ring; a consumer still holding
        // frame_buffer_owner() keeps the memory mapped until it is done with its frame.
        host_ = HostCoherentBuffer {};
        buffer_ = 0;
        buffer_size_ = 0;
    }
}

void PcieReceiver::read_slot_metadata(uint32_t slot, uint8_t* block)
{
    read_ring(layout_.slot_offset(slot) + layout_.metadata_offset, block, RX_METADATA_BYTES);
}

void PcieReceiver::read_ring(uint64_t offset, uint8_t* dst, size_t size)
{
    // Host-coherent ring: the bytes are in memory this process maps, so read them directly
    // rather than route them through the copy engine.
    if (host_.host) {
        std::memcpy(dst, static_cast<const uint8_t*>(host_.host) + offset, size);
        return;
    }
    // Caller's device memory: the endpoint wrote alongside the payload, so it comes out
    // through CUDA. Needs a current context on this thread.
    HOLOLINK_MODULE_CUDA_CHECK(cuMemcpyDtoH(dst, buffer_ + offset, size));
}

void PcieReceiver::write_ring(uint64_t offset, const uint8_t* src, size_t size)
{
    if (host_.host) {
        std::memcpy(static_cast<uint8_t*>(host_.host) + offset, src, size);
        return;
    }
    HOLOLINK_MODULE_CUDA_CHECK(cuMemcpyHtoD(buffer_ + offset, src, size));
}

bool PcieReceiver::ring_reachable() const
{
    return host_.host != nullptr || (mapped_ && buffer_ != 0 && ring_cuda_context_ != nullptr);
}

void PcieReceiver::clear_padding(uint32_t slot)
{
    if (!ring_reachable()) {
        return;
    }
    static const std::array<uint8_t, RX_METADATA_BYTES - METADATA_HEAD_BYTES> zeros {};
    std::optional<ScopedCudaContext> ring_context;
    if (ring_cuda_context_) {
        ring_context.emplace(ring_cuda_context_);
    }
    write_ring(layout_.slot_offset(slot) + layout_.metadata_offset + METADATA_HEAD_BYTES,
        zeros.data(), zeros.size());
    padding_cleared_++;
}

void PcieReceiver::clear_unparsed_padding()
{
    for (const uint32_t slot : unparsed_slots_) {
        clear_padding(slot);
    }
    unparsed_slots_.clear();
}

void PcieReceiver::sweep_after_oversize(uint32_t slot, uint64_t valid_bytes)
{
    // The frame started at its slot's window and ran valid_bytes from there, through the
    // blocks and windows that follow and around the ring; a wrapped (negative) counter
    // reads as more than the ring and means every other block. Only the padding is cleared:
    // the head of a block under the overrun is pixel data until the frame that completes
    // into that slot rewrites it, and FLAGS_IMPLAUSIBLE_MASK keeps it from parsing before.
    const uint64_t ring_bytes = layout_.required_bytes();
    const uint64_t start = layout_.slot_offset(slot);
    const uint64_t end = start + valid_bytes;
    for (uint32_t s = 0; s < layout_.num_buffers; s++) {
        if (s == slot) {
            continue;
        }
        const uint64_t block = layout_.slot_offset(s) + layout_.metadata_offset;
        const bool covered = valid_bytes >= ring_bytes
            || (block >= start && block < end)
            || (end > ring_bytes && block < end - ring_bytes);
        if (covered) {
            clear_padding(s);
        }
    }
}

unsigned PcieReceiver::teardown_interval_ms(const std::optional<unsigned>& override_ms) const
{
    if (override_ms) {
        return *override_ms;
    }
    const uint64_t period_ns = frame_period_ns_.load();
    if (period_ns == 0) {
        return TEARDOWN_INTERVAL_UNMEASURED_MS;
    }
    const uint64_t two_periods_ms = 2 * period_ns / 1000000ull;
    return static_cast<unsigned>(std::clamp<uint64_t>(two_periods_ms,
        TEARDOWN_INTERVAL_FLOOR_MS, TEARDOWN_INTERVAL_CAP_MS));
}

void PcieReceiver::drain_in_flight()
{
    const unsigned bound_ms = teardown_interval_ms(drain_ms_override_);
    if (bound_ms == 0) {
        return;
    }
    // One more completion past the monitor's last count is the frame the disarm let finish
    // (its data writes are ordered before its interrupt); the wait returns at once when it
    // has already landed, and runs out the bound when the frame had already ended before
    // the disarm. The monitor has left by now (or is this thread), so last_irq_count_ is ours.
    uint32_t count = last_irq_count_;
    const PcieStatus status = access_->wait_frame(config_.vector, bound_ms, last_irq_count_, count);
    if (status == PcieStatus::SUCCESS) {
        frames_ += count - last_irq_count_;
        last_irq_count_ = count;
        std::this_thread::sleep_for(std::chrono::milliseconds(DRAIN_MARGIN_MS));
        HSB_LOG_DEBUG("PcieReceiver: drained the frame in flight on {} sensor {} (bound {} ms)",
            access_->description(), config_.sensor, bound_ms);
    } else if (status == PcieStatus::TIMEOUT) {
        HSB_LOG_DEBUG("PcieReceiver: no frame completed on {} sensor {} within the {} ms drain bound",
            access_->description(), config_.sensor, bound_ms);
    } else {
        HSB_LOG_WARN("PcieReceiver: drain wait on {} sensor {} failed ({}); continuing without it",
            access_->description(), config_.sensor, to_string(status));
    }
}

PcieReceiver::WatchResult PcieReceiver::watch_for_writes()
{
    const unsigned interval_ms = teardown_interval_ms(watch_ms_override_);
    if (interval_ms == 0) {
        // The caller turned the watch off (set_teardown_timing / HOLOLINK_PCIE_RX_WATCH_MS).
        return WatchResult::Quiet;
    }
    if (!mapped_) {
        return WatchResult::Quiet; // nothing the endpoint could write into
    }
    if (!ring_reachable()) {
        HSB_LOG_WARN("PcieReceiver: the ring on {} sensor {} is not readable from this thread, so "
                     "the write watch cannot run",
            access_->description(), config_.sensor);
        return WatchResult::Unobserved;
    }
    std::optional<ScopedCudaContext> ring_context;
    if (ring_cuda_context_) {
        ring_context.emplace(ring_cuda_context_);
    }
    const uint32_t num_buffers = layout_.num_buffers;
    const size_t canary_bytes = static_cast<size_t>(std::min<uint64_t>(CANARY_BYTES, layout_.frame_bytes));
    const auto window_protected = [this](uint32_t slot) {
        return static_cast<int32_t>(slot) == recent_slots_[0] || static_cast<int32_t>(slot) == recent_slots_[1];
    };
    try {
        std::vector<std::array<uint8_t, RX_METADATA_BYTES>> blocks_before(num_buffers);
        std::array<uint8_t, RX_METADATA_BYTES> block_after {};
        std::vector<uint8_t> canary(canary_bytes);
        std::vector<uint8_t> readback(canary_bytes);
        for (unsigned round = 0; round < WATCH_ROUNDS; round++) {
            // A fresh canary per round, so a writer that happened to leave last round's bytes
            // is still seen.
            for (size_t i = 0; i < canary_bytes; i++) {
                canary[i] = static_cast<uint8_t>(0xC5u ^ (round * 0x11u) ^ (i * 0x1Du));
            }
            for (uint32_t slot = 0; slot < num_buffers; slot++) {
                if (!window_protected(slot)) {
                    write_ring(layout_.slot_offset(slot), canary.data(), canary_bytes);
                }
                read_slot_metadata(slot, blocks_before[slot].data());
            }
            if (watch_round_hook_) {
                watch_round_hook_(round);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
            std::string dirty;
            for (uint32_t slot = 0; slot < num_buffers; slot++) {
                if (!window_protected(slot)) {
                    read_ring(layout_.slot_offset(slot), readback.data(), canary_bytes);
                    if (readback != canary) {
                        dirty += fmt::format(" slot {} body", slot);
                    }
                }
                read_slot_metadata(slot, block_after.data());
                if (block_after != blocks_before[slot]) {
                    dirty += fmt::format(" slot {} frame end", slot);
                }
            }
            if (dirty.empty()) {
                HSB_LOG_DEBUG("PcieReceiver: the ring on {} sensor {} was quiet for {} ms (round {})",
                    access_->description(), config_.sensor, interval_ms, round + 1);
                return WatchResult::Quiet;
            }
            HSB_LOG_WARN("PcieReceiver: the ring on {} sensor {} is still being written {} ms after "
                         "the disarm and drain (round {} of {}):{}",
                access_->description(), config_.sensor, interval_ms * (round + 1), round + 1,
                WATCH_ROUNDS, dirty);
        }
        return WatchResult::Written;
    } catch (const std::exception& e) {
        // A watch that failed has not seen the ring quiet; it is not released on that.
        HSB_LOG_WARN("PcieReceiver: the write watch on {} sensor {} could not read the ring ({})",
            access_->description(), config_.sensor, e.what());
        return WatchResult::Unobserved;
    }
}

void PcieReceiver::hold_ring(const std::string& why)
{
    // The IOMMU domain is the endpoint's, not this process's: whatever is still writing can
    // reach any mapping on it, this one included, so this ring is the one sacrificial target
    // the host has. Keeping the device handle keeps the mapping (the driver frees a dma-buf
    // import or a coherent allocation only on release or when its fd goes), and the
    // allocation's owner keeps an endpoint-allocated ring's memory. A caller-supplied buffer
    // is the caller's to keep alive, which the public interface's held() tells it to do.
    HSB_LOG_ERROR("PcieReceiver: holding the ring on {} sensor {} (iova={:#x} size={:#x}) for the "
                  "life of the process: {}, and freeing memory it writes to would fault the "
                  "IOMMU; the driver reclaims it at process exit",
        access_->description(), config_.sensor, mapping_.iova, mapping_.size, why);
    {
        std::lock_guard<std::mutex> lock(held_rings_mutex());
        held_rings_list().push_back(HeldRing { access_, host_, mapping_ });
    }
    held_ = true;
    mapped_ = false;
    mapping_ = DmaMapping {};
}

void PcieReceiver::clear_metadata_blocks()
{
    if (host_.host) {
        for (uint32_t slot = 0; slot < layout_.num_buffers; slot++) {
            const size_t offset = layout_.slot_offset(slot) + layout_.metadata_offset;
            std::memset(static_cast<uint8_t*>(host_.host) + offset, 0, RX_METADATA_BYTES);
        }
        return;
    }
    // Needs a current CUDA context on this thread, as the import that preceded this call
    // did. A device access that mapped nothing CUDA-visible (tests) has no blocks to clear.
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        HSB_LOG_DEBUG("PcieReceiver: no CUDA context current; metadata blocks not cleared");
        return;
    }
    for (uint32_t slot = 0; slot < layout_.num_buffers; slot++) {
        const size_t offset = layout_.slot_offset(slot) + layout_.metadata_offset;
        HOLOLINK_MODULE_CUDA_CHECK(cuMemsetD8(buffer_ + offset, 0, RX_METADATA_BYTES));
    }
}

uint16_t PcieReceiver::frame_distance(uint16_t frame) const
{
    return static_cast<uint16_t>(frame - last_frame_number_);
}

std::unique_ptr<MetadataScanner> PcieReceiver::make_metadata_scanner()
{
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        HSB_LOG_INFO("PcieReceiver: no CUDA context current in start(); slot metadata is scanned "
                     "on the CPU");
        return nullptr;
    }
    try {
        return std::make_unique<MetadataScanner>(layout_);
    } catch (const std::exception& e) {
        HSB_LOG_WARN("PcieReceiver: could not build the metadata scan kernel ({}); slot metadata "
                     "is scanned on the CPU",
            e.what());
        return nullptr;
    }
}

bool PcieReceiver::consider_candidate(uint32_t slot, const RxMetadata& parsed, bool& found,
    uint16_t& best_distance, uint32_t& best_slot, RxMetadata& best) const
{
    // A candidate is a decoded block with a non-zero byte count whose (slot, frame_number)
    // has not been delivered yet. Among several (a batched completion), the one furthest
    // ahead of the last delivered frame number wins -- the same rule as the reference
    // design's PcieRxRing::wait_metadata(); a tie keeps the lowest slot.
    if (!parsed.parsed || parsed.valid_bytes == 0) {
        return false;
    }
    if (parsed.flags & FLAGS_IMPLAUSIBLE_MASK) {
        return false; // a head the endpoint did not write (see FLAGS_IMPLAUSIBLE_MASK)
    }
    if (slot_delivered(slot, parsed.frame_number)) {
        return false;
    }
    const uint16_t distance = have_last_frame_ ? frame_distance(parsed.frame_number)
                                               : static_cast<uint16_t>(parsed.frame_number + 1);
    if (have_last_frame_ && (distance == 0 || distance >= 0x8000)) {
        return false; // older than (or equal to) what was already delivered
    }
    if (found && distance <= best_distance) {
        return false;
    }
    found = true;
    best_distance = distance;
    best_slot = slot;
    best = parsed;
    return true;
}

bool PcieReceiver::find_newest_frame(
    std::array<uint8_t, RX_METADATA_BYTES>& block, uint32_t& slot, RxMetadata& rx)
{
    // The endpoint's write pointer is not known to the host (it survives re-programming), so
    // the written slot is discovered from the metadata the endpoint leaves in each slot.
    bool found = false;
    uint16_t best_distance = 0;

    // The ring's CUDA context (the one current in start()) stays current for the whole
    // metadata-read path -- the scan, the winner's raw-block fetch and the per-slot reads --
    // because a monitor thread may have none of its own and the scan pops the context it
    // pushes before it returns. Retained here so a standalone caller need not provide it.
    std::optional<ScopedCudaContext> ring_context;
    if (ring_cuda_context_) {
        ring_context.emplace(ring_cuda_context_);
    }

    // GPU path: one kernel decodes every slot into scan_entries_, the host picks. The
    // winner's raw block is then fetched once (for raw_metadata). The endpoint may reuse the
    // slot between the scan and the fetch; a block that no longer decodes to the same frame
    // (or has no bytes) is rejected and the scan is repeated rather than mixing the old
    // frame number with the new block.
    constexpr int SCAN_ATTEMPTS = 3;
    bool scan_launched = false;
    for (int attempt = 0; scanner_ && attempt < SCAN_ATTEMPTS; attempt++) {
        if (!scanner_->scan(buffer_, scan_entries_.data())) {
            scan_launched = false;
            break; // launch failed: fall through to the CPU path
        }
        scan_launched = true;
        device_scans_++;
        found = false;
        best_distance = 0;
        unparsed_slots_.clear();
        for (uint32_t s = 0; s < layout_.num_buffers; s++) {
            const SlotScan& entry = scan_entries_[s];
            RxMetadata parsed;
            parsed.slot = s;
            parsed.written = entry.written;
            parsed.parsed = entry.parsed;
            parsed.flags = entry.flags;
            parsed.valid_bytes = entry.valid_bytes;
            parsed.frame_number = entry.frame_number;
            if (parsed.written && !parsed.parsed) {
                unparsed_slots_.push_back(s);
            }
            consider_candidate(s, parsed, found, best_distance, slot, rx);
        }
        if (!found) {
            return false;
        }
        block.fill(0);
        read_slot_metadata(slot, block.data());
        const RxMetadata fetched = parse_rx_metadata(block.data(), block.size(), slot, 0);
        if (fetched.parsed && fetched.valid_bytes != 0 && fetched.frame_number == rx.frame_number) {
            rx = fetched;
            return true;
        }
        // The slot changed after the scan: scan again.
    }
    if (scan_launched) {
        // Every attempt saw the slot change underneath it; report no frame this round rather
        // than return a block that does not describe the frame it came with.
        return false;
    }
    found = false;
    best_distance = 0;

    // CPU path: one read per slot.
    unparsed_slots_.clear();
    std::array<uint8_t, RX_METADATA_BYTES> candidate {};
    for (uint32_t s = 0; s < layout_.num_buffers; s++) {
        candidate.fill(0);
        read_slot_metadata(s, candidate.data());
        const RxMetadata parsed = parse_rx_metadata(candidate.data(), candidate.size(), s, 0);
        if (parsed.written && !parsed.parsed) {
            unparsed_slots_.push_back(s);
        }
        if (consider_candidate(s, parsed, found, best_distance, slot, rx)) {
            block = candidate;
        }
    }
    return found;
}

std::string PcieReceiver::describe_slots(bool& saw_behind)
{
    // Miss-path diagnostics only: reads every slot one at a time (a synchronous copy per
    // slot on a device-memory ring) because the hex dump needs the raw bytes.
    saw_behind = false;
    const auto slots_delivered = std::count_if(delivered_frame_per_slot_.begin(),
        delivered_frame_per_slot_.end(), [](int32_t f) { return f >= 0; });
    std::string out = fmt::format("last_delivered={} ({}) slots_delivered={} delivered={} frames={} dropped={}",
        have_last_frame_ ? std::to_string(last_frame_number_) : std::string("none"),
        have_last_frame_ ? "valid" : "no reference yet", slots_delivered, delivered_, frames_,
        dropped_);
    std::optional<ScopedCudaContext> ring_context;
    if (ring_cuda_context_) {
        ring_context.emplace(ring_cuda_context_);
    }
    std::array<uint8_t, RX_METADATA_BYTES> block {};
    for (uint32_t s = 0; s < layout_.num_buffers; s++) {
        block.fill(0);
        read_slot_metadata(s, block.data());
        const RxMetadata parsed = parse_rx_metadata(block.data(), block.size(), s, 0);
        const char* reason = "candidate";
        std::string detail;
        if (!parsed.written) {
            reason = "untouched (all zero)";
        } else if (!parsed.parsed) {
            reason = "written but not an HSB metadata block (non-zero padding)";
        } else if (parsed.valid_bytes == 0) {
            reason = "zero valid_bytes";
        } else if (parsed.flags & FLAGS_IMPLAUSIBLE_MASK) {
            reason = "flags word the endpoint does not write (head overwritten by an overrun)";
        } else if (slot_delivered(s, parsed.frame_number)) {
            reason = "already delivered from this slot";
        } else if (have_last_frame_) {
            const uint16_t distance = frame_distance(parsed.frame_number);
            if (distance == 0) {
                reason = "same frame number as last delivered";
                saw_behind = true;
            } else if (distance >= 0x8000) {
                reason = "older than last delivered";
                detail = fmt::format(" (behind by {})", 0x10000u - distance);
                saw_behind = true;
            }
        }
        std::string head;
        for (size_t i = 0; i < 0x30; i++) {
            head += fmt::format("{:02x}", block[i]);
            if ((i & 3) == 3 && i + 1 < 0x30) {
                head += ' ';
            }
        }
        out += fmt::format("\n  slot {}: valid_bytes={} frame={} flags={:#x} -> {}{} | head[0x00..0x2f]={}",
            s, parsed.valid_bytes, parsed.frame_number, parsed.flags, reason, detail, head);
    }
    return out;
}

void PcieReceiver::blocking_monitor()
{
    // Mark the monitor live for the whole loop so close() waits for it (see close()).
    {
        std::lock_guard<std::mutex> lock(mutex_);
        monitor_active_ = true;
        monitor_thread_id_ = std::this_thread::get_id();
    }
    struct MonitorExit {
        PcieReceiver& self;
        ~MonitorExit()
        {
            {
                std::lock_guard<std::mutex> lock(self.mutex_);
                self.monitor_active_ = false;
                self.monitor_thread_id_ = std::thread::id {};
            }
            self.monitor_exited_.notify_all();
        }
    } monitor_exit { *this };

    const uint32_t vector = config_.vector;
    const uint32_t num_buffers = layout_.num_buffers;
    std::array<uint8_t, RX_METADATA_BYTES> block {};

    while (running_) {
        uint32_t count = last_irq_count_;
        // Bounded rather than infinite so close() is observed promptly without needing to
        // interrupt a blocked wait.
        const PcieStatus status = access_->wait_frame(vector, MONITOR_WAIT_MS, last_irq_count_, count);
        struct timespec received_at { };
        clock_gettime(CLOCK_REALTIME, &received_at);
        if (status == PcieStatus::TIMEOUT) {
            continue;
        }
        if (status != PcieStatus::SUCCESS) {
            HSB_LOG_ERROR("PcieReceiver: wait_frame on {} failed ({}); monitor exiting",
                access_->description(), to_string(status));
            // No frame can arrive after this. Report the receiver stopped so running() says
            // so and get_next_frame() returns at once instead of running out its timeout.
            {
                std::lock_guard<std::mutex> lock(mutex_);
                running_ = false;
            }
            frame_available_.notify_all();
            break;
        }

        // Unsigned wraparound gives the right delta across the counter rolling over.
        const uint32_t completions = count - last_irq_count_;
        last_irq_count_ = count;
        if (completions == 0) {
            continue;
        }
        // The frame period, for close()'s drain and watch bounds: the time since the previous
        // completion, per frame when several were batched.
        const auto completed_at = std::chrono::steady_clock::now();
        if (have_completion_time_) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                completed_at - last_completion_at_)
                                     .count();
            frame_period_ns_ = static_cast<uint64_t>(std::max<int64_t>(elapsed, 0)) / completions;
        }
        last_completion_at_ = completed_at;
        have_completion_time_ = true;

        // More than one completion means frames were produced faster than consumed; only the
        // newest is reported, the rest count as dropped.
        if (completions > 1) {
            dropped_ += completions - 1;
        }
        frames_ += completions;

        // Find the slot the endpoint actually wrote. The metadata block can land a moment
        // after the interrupt, so give it a bounded settle time.
        uint32_t newest_slot = 0;
        RxMetadata rx;
        bool found = false;
        for (unsigned waited_ms = 0;; waited_ms += METADATA_POLL_MS) {
            found = find_newest_frame(block, newest_slot, rx);
            if (found || waited_ms >= METADATA_SETTLE_MS || !running_) {
                break;
            }
            if (!unparsed_slots_.empty()) {
                // A written block that does not parse has padding an overrun left behind;
                // the endpoint only ever rewrites the head. Zero the padding and look again
                // at once, so the frame whose head is there is delivered without a miss.
                // Counted as a poll so a block that will not come clean cannot spin here.
                clear_unparsed_padding();
                continue;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(METADATA_POLL_MS));
        }
        if (!found && !running_) {
            // Stopped while waiting: the completion is a frame cut off by the shutdown (the
            // sensor halted or the channel disarmed under it), whose metadata block will never
            // land. Not a miss worth diagnosing; leave the loop.
            break;
        }
        if (!found) {
            miss_streak_++;
            misses_++;
            bool saw_behind = false;
            const bool dump = misses_ <= 3 || (misses_ % MISS_DUMP_EVERY) == 0;
            std::string slots;
            if (dump || miss_streak_ >= RESYNC_AFTER_MISSES) {
                slots = describe_slots(saw_behind);
            }
            if (dump) {
                HSB_LOG_WARN("PcieReceiver: {} completion(s) on {} vector {} but no new complete "
                             "metadata block in any of {} slots within {} ms (miss {} in a row, {} "
                             "total); {}",
                    completions, access_->description(), vector, num_buffers, METADATA_SETTLE_MS,
                    miss_streak_, misses_, slots);
            } else {
                HSB_LOG_WARN("PcieReceiver: {} completion(s) on {} vector {} but no new complete "
                             "metadata block in any of {} slots within {} ms (miss {} in a row)",
                    completions, access_->description(), vector, num_buffers, METADATA_SETTLE_MS,
                    miss_streak_);
            }
            // Every completed frame has looked older than the last delivered one for a while:
            // the endpoint's frame counter restarted, or the reference came from a block that
            // was not this run's. Drop the reference (keep the delivered keys, so a block
            // already handed out is still not handed out twice) and take the newest of what
            // is there now. The extended frame number restarts from the wire value.
            if (saw_behind && miss_streak_ >= RESYNC_AFTER_MISSES) {
                HSB_LOG_WARN("PcieReceiver: frames on {} vector {} have been older than the last "
                             "delivered frame number {} for {} completions; the endpoint's frame "
                             "counter appears to have restarted -- resynchronizing",
                    access_->description(), vector, last_frame_number_, miss_streak_);
                have_last_frame_ = false;
                miss_streak_ = 0;
                resyncs_++;
                found = find_newest_frame(block, newest_slot, rx);
            }
            if (!found) {
                continue;
            }
        }
        miss_streak_ = 0;
        delivered_frame_per_slot_[newest_slot] = rx.frame_number;
        recent_slots_[1] = recent_slots_[0];
        recent_slots_[0] = static_cast<int32_t>(newest_slot);
        if (rx.valid_bytes > layout_.frame_bytes) {
            // The frame ran past its window: the blocks it swept over are dirty now, before
            // the frames that will complete into those slots are looked for.
            oversize_frames_++;
            if (oversize_frames_ <= 3) {
                HSB_LOG_WARN("PcieReceiver: frame {} in slot {} on {} vector {} wrote {} bytes into "
                             "a {}-byte window (flags {:#x}); clearing the padding of the blocks "
                             "it covered",
                    rx.frame_number, newest_slot, access_->description(), vector, rx.valid_bytes,
                    layout_.frame_bytes, rx.flags);
            }
            sweep_after_oversize(newest_slot, rx.valid_bytes);
        }

        // Extend the 16-bit wire frame number so downstream sees a monotonic counter.
        if (have_last_frame_) {
            extended_frame_number_ += frame_distance(rx.frame_number);
        } else {
            extended_frame_number_ = rx.frame_number;
        }
        last_frame_number_ = rx.frame_number;
        have_last_frame_ = true;
        delivered_++;
        if (delivered_ == 1) {
            HSB_LOG_INFO("PcieReceiver: first frame on {} vector {}: slot {} frame_number {} "
                         "valid_bytes {} flags {:#x}",
                access_->description(), vector, newest_slot, rx.frame_number, rx.valid_bytes,
                rx.flags);
        }

        PcieFrameInfo info;
        info.frame_number = extended_frame_number_;
        info.received_s = static_cast<uint64_t>(received_at.tv_sec);
        info.received_ns = static_cast<uint64_t>(received_at.tv_nsec);
        info.frame_memory = buffer_ + layout_.slot_offset(newest_slot);
        info.metadata_memory = info.frame_memory + layout_.metadata_offset;
        info.page_number = newest_slot;
        info.dropped = dropped_;
        info.bytes_written = rx.valid_bytes;
        info.flags = rx.flags;
        info.frames = frames_;
        info.raw_metadata = block;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (frame_pending_) {
                // The consumer has not collected the previous frame; this one replaces it.
                // That frame is lost to the consumer exactly like one skipped by a batched
                // completion, so it counts the same way.
                dropped_++;
                info.dropped = dropped_;
            }
            pending_ = info;
            frame_pending_ = true;
        }
        frame_available_.notify_one();

        // Copied under the lock, invoked outside it: set_frame_ready() may run on another
        // thread at any time (the operator clears the callback during its teardown), and
        // the callback itself may close() this receiver, which takes mutex_.
        std::function<void()> frame_ready;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            frame_ready = frame_ready_;
        }
        if (frame_ready) {
            frame_ready();
        }
    }
}

bool PcieReceiver::get_next_frame(unsigned timeout_ms, PcieFrameInfo& info)
{
    std::unique_lock<std::mutex> lock(mutex_);
    if (!frame_available_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
            [this] { return frame_pending_ || !running_; })) {
        return false;
    }
    if (!frame_pending_) {
        return false;
    }
    info = pending_;
    frame_pending_ = false;
    return true;
}

bool PcieReceiver::frames_ready()
{
    std::lock_guard<std::mutex> lock(mutex_);
    return frame_pending_;
}

void PcieReceiver::set_frame_ready(std::function<void()> frame_ready)
{
    std::lock_guard<std::mutex> lock(mutex_);
    frame_ready_ = std::move(frame_ready);
}

} // namespace hololink::module::pcie
