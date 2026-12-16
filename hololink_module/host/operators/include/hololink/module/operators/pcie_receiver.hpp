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

#ifndef HOLOLINK_MODULE_PCIE_PCIE_RECEIVER_HPP
#define HOLOLINK_MODULE_PCIE_PCIE_RECEIVER_HPP

/**
 * @file
 * @brief Receives frames the Hololink PCIe endpoint DMAs straight into GPU memory, on the
 * module-native path.
 *
 * Module-native receiver, ported from the reference bring-up tree's PcieRxRing for the
 * hololink_module framework, with the same split the RoCE path has between
 * RoceReceiverInterfaceV1 and RoceDataChannelInterfaceV1: the receiver owns the memory
 * (dma-buf import of the caller's buffer, or coherent host memory it allocates through the
 * driver for a GPU that cannot export), the MSI-X routing lookup and the completion wait
 * through its own PcieDeviceAccessInterface, and touches no register; it implements
 * hololink::module::core_pcie::PcieReceiverAttachmentV1 so the cpnxversa_100 module's
 * PcieDataChannelInterfaceV1::attach_receiver(receiver, chunk_pages) can read the
 * destination / routing values off it and program the endpoint. The per-frame surface
 * (get_next_frame / frames_ready / set_frame_ready / blocking_monitor / close) follows the
 * shape of RoceReceiverInterfaceV1 so PcieReceiverOp mirrors RoceReceiverOp. Nothing here
 * depends on src/hololink/core, and nothing here names HololinkInterfaceV1.
 */

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <cuda.h>

#include "pcie_device_access.hpp"
#include "pcie_metadata_scan.hpp"
#include "pcie_rx_layout.hpp"
#include <hololink/module/core_pcie/pcie_data_channel.hpp>

namespace hololink::module::pcie {

/**
 * @brief One frame's metadata block, as written by the endpoint into the tail of its slot.
 */
struct RxMetadata {
    uint32_t slot { 0 };
    uint32_t flags { 0 };
    uint64_t valid_bytes { 0 }; ///< bytes written into the slot for this frame
    uint16_t frame_number { 0 };
    /// The block differs from the fill sentinel: the endpoint has written it.
    bool written { false };
    /// The block is an HSB metadata block and the fields above were decoded from it. A
    /// written block that is not one (non-zero padding) is never delivered as a frame.
    bool parsed { false };

    /// Payload ended early relative to the configured geometry.
    bool unsync() const { return flags & 0x1u; }
    /// Bytes-per-word-only frame; no image payload.
    bool bpw_only() const { return flags & 0x2u; }
};

/**
 * @brief Decode a 128-byte metadata block.
 *
 * The endpoint writes the 48-byte HSB end-of-frame block -- flags at 0x00, valid_bytes at
 * 0x18, frame_number at 0x22, all big-endian -- followed by zero padding to the end of the
 * block; FrameMetadataInterfaceV1 decodes the same bytes. A block that still holds the fill
 * sentinel was never written (`written` false); one that was written but whose padding is
 * not zero is not an HSB metadata block (`written` true, `parsed` false) and no field is
 * taken from it.
 *
 * @param raw The metadata block; at least RX_METADATA_BYTES.
 * @param size Bytes available at `raw`.
 * @param slot Slot the block came from, copied into the result.
 * @param fill Byte the ring was pre-filled with; an all-`fill` block means "not written".
 */
RxMetadata parse_rx_metadata(const uint8_t* raw, size_t size, uint32_t slot, uint8_t fill);

/**
 * @brief What the receiver publishes for one completed frame.
 */
struct PcieFrameInfo {
    uint64_t frame_number { 0 }; ///< 16-bit wire frame number, extended across wraparound
    uint64_t received_s { 0 }; ///< CLOCK_REALTIME when the completion was observed
    uint64_t received_ns { 0 };
    CUdeviceptr frame_memory { 0 }; ///< device address of the slot just written
    CUdeviceptr metadata_memory { 0 }; ///< device address of that slot's metadata block
    uint32_t page_number { 0 }; ///< the slot
    uint32_t dropped { 0 }; ///< frames the endpoint completed while we were not looking
    uint64_t bytes_written { 0 }; ///< valid_bytes from the metadata block
    uint32_t flags { 0 }; ///< RxMetadata flags (unsync, bpw_only)
    uint64_t frames { 0 }; ///< completions observed since start()
    /// Host copy of the slot's 128-byte metadata block (the HSB end-of-frame block, zero
    /// padded), for a caller that wants to decode it through FrameMetadataInterfaceV1.
    std::array<uint8_t, RX_METADATA_BYTES> raw_metadata {};
};

/**
 * @brief Where the frame buffer comes from.
 *
 * Explicit rather than inferred from a null buffer: 0 is a legitimate placeholder for a
 * caller that supplies its own buffer through a device access which never dereferences it.
 */
enum class FrameBufferSource {
    /// The caller's CUdeviceptr is dma-buf imported as-is: a device allocation on a GPU
    /// that can export it (CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED).
    Caller,
    /// PcieDeviceAccessInterface::alloc_host_coherent() provides it: coherent host memory
    /// from the driver, registered with CUDA so kernels read the frames in place. For a GPU
    /// that cannot dma-buf export (an integrated GPU). Nothing is copied on either path.
    DeviceAccess,
};

/**
 * @brief The module-native PCIe receiver: ring memory, MSI-X routing and the completion wait.
 *
 * Lifecycle, operator-driven like RoceReceiverInterfaceV1:
 *   - start(): validate the ring, make the frame buffer addressable by the endpoint (dma-buf
 *     import of the caller's buffer, or the device access's host-coherent allocation), read
 *     this vector's MSI-X routing (resetting its counter) and baseline the completion
 *     counter. No register is written.
 *   - the caller hands `this` (as a shared_ptr<PcieReceiverAttachmentV1>) to
 *     PcieDataChannelInterfaceV1::attach_receiver(receiver, chunk_pages), which programs the
 *     endpoint's PCIE_DP block and MSI-X entry from the accessors below and arms;
 *   - blocking_monitor() runs on the caller's thread until stop() / close();
 *   - the caller detaches the channel, then close() waits for the frame the endpoint was
 *     on, checks that nothing is still writing into the ring and releases the mapping (or
 *     holds it when something is).
 */
class PcieReceiver : public core_pcie::PcieReceiverAttachmentV1 {
public:
    /**
     * @param access The receiver's own device handle: mapping, MSI-X info, completion waits.
     * @param config Ring configuration: frame size, page size and page count fix the
     *        layout; `config.sensor` is the sensor interface and `config.vector` its MSI-X vector.
     * @param buffer Device memory the endpoint writes into (the caller's CUDA allocation);
     *        ignored (may be 0) for FrameBufferSource::DeviceAccess.
     * @param buffer_size Size of that allocation; must cover required_bytes().
     * @param source Where the frame buffer comes from.
     * @throw std::runtime_error when `access` is null or its identity cannot be read.
     */
    PcieReceiver(std::shared_ptr<PcieDeviceAccessInterface> access,
        const RxRingConfig& config,
        CUdeviceptr buffer,
        size_t buffer_size,
        FrameBufferSource source = FrameBufferSource::Caller);

    ~PcieReceiver() override;

    PcieReceiver(const PcieReceiver&) = delete;
    PcieReceiver& operator=(const PcieReceiver&) = delete;

    /**
     * @brief Map the frame buffer, read this vector's MSI-X routing (zeroing
     * its counter) and baseline the completion counter. Writes no register: the channel's
     * attach_receiver() programs and arms the endpoint afterwards.
     * @return false if any of that failed; the receiver is left stopped with nothing mapped.
     */
    bool start();

    /**
     * @brief Stop the monitor; wakes get_next_frame(). Safe to call twice. Writes no register
     * -- disarming is the channel's detach_receiver().
     *
     * The mapping stays valid until close(), so a monitor thread that is mid-frame when
     * stop() runs finishes that frame on live memory.
     */
    void stop();

    /**
     * @brief stop(), wait for blocking_monitor() to return, make sure the endpoint is done
     * with the ring, then release the mapping.
     *
     * Blocks until the monitor thread has left blocking_monitor() (bounded by the monitor's
     * MONITOR_WAIT_MS wait plus one metadata read), unless called from the monitor thread
     * itself. Callers detach the channel before this and join their monitor thread after.
     * Safe to call twice.
     *
     * The channel's disarm only keeps the endpoint from starting another frame; the frame it
     * is on finishes, and a sensor put in standby scans out the frame it is on as well. So
     * before the mapping goes, close() first **drains**: it waits on this sensor's vector
     * for one completion past the monitor's last count (a frame's data writes are ordered
     * before its interrupt), bounded by two frame periods as the monitor measured them
     * (clamped to 40..2000 ms; 100 ms when none was measured) plus a short margin. It then
     * **watches** the ring for a writer the drain cannot see, one that did not stop: a
     * canary over the start of every slot window not just delivered, a snapshot of every
     * metadata block, one such interval, compare; a round that found a change is repeated
     * with fresh canaries, up to a fixed number of rounds. A ring still being written at the
     * cap is **held**: the vector is disabled, but the mapping is not released and the
     * device handle (and, for an endpoint-allocated ring, the memory) is kept for the life of
     * the process, so the writer keeps landing in memory that exists. One error line names
     * the sensor, the iova and the size; held() reports it; the driver reclaims the memory
     * when the process exits. A ring the watch could not read is held as well: a watch that
     * did not run has not shown the ring quiet. Both steps are skipped when the vector was
     * never enabled (nothing was armed); set_teardown_timing() bounds or disables each.
     */
    void close();

    /**
     * @brief close() for a caller whose channel did not confirm the disarm
     * (detach_receiver() failed or threw): the ring is held whatever the endpoint is seen
     * to do. An endpoint that may still be armed can start a frame at any time, so a ring
     * that is quiet now proves nothing; the drain and the watch are skipped. A receiver
     * that mapped nothing, or was already closed, has nothing to hold.
     */
    void close_keeping_ring();

    /**
     * @brief Monitor loop body: blocks on the completion interrupt until stop() / close().
     *
     * Runs on a thread the caller owns. Slot metadata is scanned by a kernel on the GPU the
     * ring belongs to when start() ran with that CUDA context current (the kernel runs in it
     * from whatever thread calls this); otherwise, and whenever the kernel is unavailable,
     * the slots are read one at a time. Either way the context start() ran with is made current
     * here for the duration, so the calling thread needs none of its own.
     */
    void blocking_monitor();

    /// Block until the next completed frame is available; false if `timeout_ms` elapses.
    ///
    /// The frame is a slot of the ring, not a copy. Its bytes stay as delivered until the
    /// endpoint comes round the ring to that slot again, and no longer than close(), which
    /// writes over the start of every slot but the two most recently delivered. A consumer
    /// that needs a frame beyond either copies it out first.
    bool get_next_frame(unsigned timeout_ms, PcieFrameInfo& info);

    /// @return false if get_next_frame() might block.
    bool frames_ready();

    /// Called from the monitor thread each time a frame lands. May be set or cleared from
    /// any thread at any time; the monitor picks the change up at its next frame.
    void set_frame_ready(std::function<void()> frame_ready);

    /**
     * @brief Bound or disable the two teardown steps of close().
     * @param drain_ms Bound on the wait for the frame in flight; std::nullopt derives it
     *        from the measured frame period (the default), 0 skips the drain.
     * @param watch_ms Interval of one write-watch round; std::nullopt derives it from the
     *        measured frame period (the default), 0 skips the watch.
     * The environment variables HOLOLINK_PCIE_RX_DRAIN_MS and HOLOLINK_PCIE_RX_WATCH_MS,
     * when set, provide the defaults a new receiver starts with.
     */
    void set_teardown_timing(std::optional<unsigned> drain_ms, std::optional<unsigned> watch_ms);

    /**
     * @brief A callback close() runs on its own thread in every write-watch round, after
     * that round's canaries and metadata snapshot are in place and before the round's
     * interval is waited out; its argument is the round, counted from 0. For tests that
     * stand in for an endpoint writing into the ring during the watch. None by default.
     */
    void set_watch_round_hook(std::function<void(unsigned)> hook);

    /// True once close() could not show the ring quiet, or close_keeping_ring() ran, and
    /// the ring was parked (see close()).
    bool held() const { return held_; }
    /// Rings held across close() in this process so far (see close()).
    static size_t held_rings();
    /// Delivered frames whose bytes_written exceeded the slot window.
    uint64_t oversize_frames() const { return oversize_frames_; }
    /// Metadata blocks whose padding (bytes 0x30..0x7F) was zeroed again because an overrun
    /// had written into it; without that the block never parses and the slot never delivers.
    uint64_t padding_cleared() const { return padding_cleared_; }
    /// Interval between the last two completions the monitor saw, in nanoseconds per frame;
    /// 0 until two completions have been seen.
    uint64_t frame_period_ns() const { return frame_period_ns_.load(); }

    // ---- PcieReceiverAttachmentV1: what the channel programs the endpoint with -------------
    /// Device address the endpoint is to write to. 0 before start().
    uint64_t iova() const override { return mapping_.iova; }
    /// The frame size: the endpoint writes exactly this many bytes per slot (BUF_LEN).
    uint64_t window_bytes() const override { return layout_.frame_bytes; }
    uint32_t buf_inc_pages() const override { return layout_.buf_inc_pages; }
    uint32_t num_buffers() const override { return layout_.num_buffers; }
    /// The sensor's RX completion vector (RxRingConfig::vector). start() enables it through
    /// the driver (HL_PCIE_IOC_MSIX_CTRL); close() disables it.
    uint32_t vector() const override { return config_.vector; }
    /// Always false after a successful start(): this receiver finds frames through the
    /// metadata blocks, so start() rejects a config asking for MD_DISABLE.
    bool disable_metadata() const override { return config_.disable_metadata; }

    // ---- Ring layout ------------------------------------------------------------------------
    /// The frame buffer in use: the one the constructor was given, or, for
    /// FrameBufferSource::DeviceAccess, the one start() allocated (0 before start() and
    /// after close()).
    CUdeviceptr frame_buffer() const { return buffer_; }
    /// Owning handle on a FrameBufferSource::DeviceAccess frame buffer: the memory stays
    /// mapped and registered until the last copy is dropped, so an address taken from a
    /// delivered frame stays valid to read past close(). It keeps the memory, not a frame's
    /// content (see get_next_frame()). Null for a caller-supplied buffer.
    std::shared_ptr<void> frame_buffer_owner() const { return host_.owner; }
    uint64_t metadata_offset() const { return layout_.metadata_offset; }
    uint64_t slot_stride() const { return layout_.slot_stride; }
    uint64_t required_bytes() const { return layout_.required_bytes(); }
    uint64_t slot_offset(uint32_t slot) const { return layout_.slot_offset(slot); }
    const RxRingLayout& layout() const { return layout_; }
    const RxRingConfig& config() const { return config_; }
    const PcieDeviceIdentity& identity() const { return identity_; }
    /// Number of MSI-X vectors the device reported during start(); 0 before.
    uint32_t msix_vectors() const { return msix_vectors_; }
    /// True between a successful start() and close(): this receiver holds its vector enabled.
    bool vector_enabled() const { return vector_enabled_; }
    /// Times the monitor gave up on the last delivered frame number because every completed
    /// frame looked older than it for RESYNC_AFTER_MISSES completions (frame counter restart).
    uint32_t resyncs() const { return resyncs_; }
    /// Slot scans the GPU kernel performed since start(); 0 when the slots are read on the CPU.
    uint64_t device_scans() const { return device_scans_.load(); }

    bool running() const { return running_; }

protected:
    /**
     * @brief Copy one slot's 128-byte metadata block into `block`.
     *
     * memcpy out of a host-coherent ring, cuMemcpyDtoH out of the caller's device memory.
     * The per-slot path: what the monitor uses when no GPU scan is available, what fetches
     * the chosen slot's block after a GPU scan, and what the miss diagnostics read. Virtual so
     * tests can feed the monitor whatever the endpoint "wrote" with no CUDA context and no
     * endpoint.
     */
    virtual void read_slot_metadata(uint32_t slot, uint8_t* block);

    /**
     * @brief Build the GPU scanner for this ring, or return null to scan on the CPU.
     *
     * Called by start() after the metadata blocks are cleared. The default builds one when a
     * CUDA context is current and logs (without failing) when it cannot. Virtual so tests
     * with fake ring memory can opt out explicitly.
     */
    virtual std::unique_ptr<MetadataScanner> make_metadata_scanner();

    /**
     * @brief Zero every slot's metadata block before the channel arms.
     *
     * The monitor discovers written slots by scanning metadata, so stale blocks left in a
     * reused buffer must not look like frames of this run. memset on a host-coherent ring,
     * cuMemsetD8 per block otherwise. Virtual so tests without CUDA can make it a no-op.
     */
    virtual void clear_metadata_blocks();

    /**
     * @brief Copy `size` bytes of the ring at `offset` into `dst`, and the reverse.
     *
     * memcpy on a host-coherent ring, cuMemcpyDtoH / cuMemcpyHtoD on the caller's device
     * memory (the ring's CUDA context must be current; the callers bind it). Behind the
     * padding clears and the teardown write watch. Virtual so tests can supply ring memory
     * of their own.
     */
    virtual void read_ring(uint64_t offset, uint8_t* dst, size_t size);
    virtual void write_ring(uint64_t offset, const uint8_t* src, size_t size);

private:
    /// Why the monitor could not pick a frame: every slot's decoded block and the rule that
    /// rejected it, for the warning path. Sets `saw_behind` when at least one decoded, unseen
    /// block was rejected only for being older than the last delivered frame.
    std::string describe_slots(bool& saw_behind);

    std::shared_ptr<PcieDeviceAccessInterface> access_;
    CUdeviceptr buffer_;
    size_t buffer_size_;
    RxRingConfig config_;
    RxRingLayout layout_;
    FrameBufferSource source_;
    PcieDeviceIdentity identity_ {};

    DmaMapping mapping_ {};
    /// The ring when source_ is DeviceAccess: valid from a successful start() to close().
    HostCoherentBuffer host_ {};
    bool mapped_ { false };
    uint32_t msix_vectors_ { 0 };
    bool vector_enabled_ { false };

    std::atomic<bool> running_ { false };
    uint32_t last_irq_count_ { 0 };
    uint64_t frames_ { 0 };
    uint32_t dropped_ { 0 };
    uint16_t last_frame_number_ { 0 };
    bool have_last_frame_ { false };
    uint64_t extended_frame_number_ { 0 };
    uint64_t delivered_ { 0 }; ///< frames handed to get_next_frame()
    unsigned miss_streak_ { 0 }; ///< consecutive completions with no deliverable frame
    uint64_t misses_ { 0 }; ///< total such completions
    uint32_t resyncs_ { 0 };
    // Per slot, the wire frame number of the frame last delivered from it (-1: none this
    // run), so a slot whose block has not been rewritten since is not reported twice. One
    // entry per slot, never cleared mid-run: a block is the same block for as long as the
    // endpoint has not overwritten it, however many frames have gone by, and the resync
    // path (which drops the last-delivered reference) relies on that staying true.
    std::vector<int32_t> delivered_frame_per_slot_;
    bool slot_delivered(uint32_t slot, uint16_t frame_number) const
    {
        return delivered_frame_per_slot_[slot] == static_cast<int32_t>(frame_number);
    }

    /// Distance from the last delivered wire frame number, modulo 2^16.
    uint16_t frame_distance(uint16_t frame) const;
    /// Scan every slot for the newest complete, not-yet-delivered frame; false when none.
    bool find_newest_frame(std::array<uint8_t, RX_METADATA_BYTES>& block, uint32_t& slot, RxMetadata& rx);
    /// The selection rule for one slot's decoded block: true when it became the best so far.
    bool consider_candidate(uint32_t slot, const RxMetadata& parsed, bool& found,
        uint16_t& best_distance, uint32_t& best_slot, RxMetadata& best) const;

    /// Whether read_ring() / write_ring() can reach the ring from the calling thread: a
    /// host mapping, or a device ring with the context start() ran under.
    bool ring_reachable() const;
    /// Slots whose block was written but does not parse (non-zero padding), as of the last
    /// find_newest_frame(): the endpoint never writes that padding, so an overrun did, and
    /// the block parses again once it is zeroed (clear_unparsed_padding()).
    std::vector<uint32_t> unparsed_slots_;
    /// Zero bytes 0x30..0x7F of `slot`'s metadata block.
    void clear_padding(uint32_t slot);
    /// clear_padding() of every slot in unparsed_slots_.
    void clear_unparsed_padding();
    /// A delivered frame of `valid_bytes` from `slot` ran past its window into the blocks
    /// that follow (wrapping within the ring): clear the padding they received, before the
    /// frames that will complete into them are looked for.
    void sweep_after_oversize(uint32_t slot, uint64_t valid_bytes);

    // ---- teardown (see close()) ----------------------------------------------------------
    /// Two measured frame periods clamped to the teardown range, the unmeasured default, or
    /// `override_ms` when set.
    unsigned teardown_interval_ms(const std::optional<unsigned>& override_ms) const;
    void drain_in_flight();
    /// What the write watch found. Only Quiet lets close() release the ring.
    enum class WatchResult {
        Quiet, ///< a whole interval with no write (or the caller disabled the watch)
        Written, ///< still being written after every round
        Unobserved, ///< the ring could not be read, so nothing was shown either way
    };
    WatchResult watch_for_writes();
    /// Park this ring's mapping, device handle and memory for the life of the process;
    /// `why` completes "holding the ring ... for the life of the process: ".
    void hold_ring(const std::string& why);
    void close_ring(bool keep_ring);
    std::optional<unsigned> drain_ms_override_;
    std::optional<unsigned> watch_ms_override_;
    std::function<void(unsigned)> watch_round_hook_;
    std::atomic<uint64_t> frame_period_ns_ { 0 };
    std::chrono::steady_clock::time_point last_completion_at_ {};
    bool have_completion_time_ { false };
    /// The two slots most recently handed to get_next_frame() (-1: none): a consumer may
    /// still be reading them, so the watch leaves their windows alone and watches only
    /// their blocks.
    int32_t recent_slots_[2] { -1, -1 };
    uint64_t oversize_frames_ { 0 };
    uint64_t padding_cleared_ { 0 };
    bool held_ { false };

    /// GPU scan of the metadata blocks (null: the slots are read one at a time) and its
    /// per-slot output.
    std::unique_ptr<MetadataScanner> scanner_;
    CUcontext ring_cuda_context_ { nullptr }; ///< current in start(); nullptr when there was none
    std::vector<SlotScan> scan_entries_;
    std::atomic<uint64_t> device_scans_ { 0 };

    std::mutex mutex_;
    std::condition_variable frame_available_;
    bool frame_pending_ { false };
    PcieFrameInfo pending_ {};

    // Set for the lifetime of blocking_monitor() (under mutex_) so close() can wait for the
    // monitor to leave before the mapping it reads from is released.
    bool monitor_active_ { false };
    std::thread::id monitor_thread_id_ {};
    std::condition_variable monitor_exited_;

    std::function<void()> frame_ready_;
};

} // namespace hololink::module::pcie

#endif /* HOLOLINK_MODULE_PCIE_PCIE_RECEIVER_HPP */
