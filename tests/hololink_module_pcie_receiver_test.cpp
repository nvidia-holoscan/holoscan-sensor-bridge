/*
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
 *
 * Hardware-free tests for the PCIe receive path's backing in the cpnxversa_100 module
 * (module/cpnxversa_100: ring layout, PcieReceiver, the peer_ip -> node resolver)
 * and, when the Holoscan operators are built, the PcieReceiverOp smoke test. The receiver
 * is driven against a fake PcieDeviceAccessInterface whose wait_frame() is released by the
 * test, so the mapping / MSI-X routing / baseline sequence of start(), the
 * PcieReceiverAttachmentV1 values the cpnxversa_100 module's data channel programs the endpoint
 * from, the slot accounting and the frame-number extension are asserted with no endpoint, no
 * driver and no CUDA context. The receiver touches no register, so no HololinkInterfaceV1
 * appears here; the channel's register sequence is asserted module-side in
 * tests/hololink_module_cpnxversa_100_test.cpp over the loopback endpoint.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hololink/module/operators/pcie_metadata_scan.hpp"
#include "hololink/module/operators/pcie_receiver.hpp"
#include "hololink/module/operators/pcie_rx_layout.hpp"
#include "pcie_device_access.hpp"
#include <hololink/module/core_pcie/pcie_data_channel.hpp>

#ifdef HOLOLINK_MODULE_PCIE_RECEIVER_OP_TEST
#include <chrono>
#include <iostream>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include <hololink/module/enumeration_metadata.hpp>
#include <hololink/module/operators/pcie_receiver_op.hpp>
#endif

namespace {

using namespace hololink::module::pcie;
using hololink::module::EnumerationMetadata;
using hololink::module::core_pcie::PcieReceiverAttachmentV1;

constexpr uint64_t TEST_IOVA = 0x2800e00000ull;
constexpr uint32_t TEST_REQUESTER_ID = 0x0600;
constexpr uint64_t TEST_MSIX_ADDR = 0xFEE00000ull;
constexpr uint32_t TEST_MSIX_DATA = 0x4021;
/// Enough for sensors 0 and 1 (RX vectors 8 and 10, TX 9 and 11), not for sensor 2 (12).
constexpr uint32_t TEST_MSIX_VECTORS = 12;

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

/// Device access whose completion counter the test advances with complete(); msix_info
/// answers the vector count start() checks and msix_ctrl records the enable / disable the
/// receiver issues (the kernel-owned MSI-X path). Each instance names a distinct device node.
class FakePcieDeviceAccess : public PcieDeviceAccessInterface {
public:
    FakePcieDeviceAccess()
    {
        static std::atomic<unsigned> next_minor { 100 };
        description_ = "/dev/hololink_pcie" + std::to_string(next_minor++);
    }

    void complete(uint32_t frames = 1)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            irq_count_ += frames;
        }
        irq_available_.notify_all();
    }

    PcieDeviceIdentity identity() override
    {
        PcieDeviceIdentity id;
        id.requester_id = TEST_REQUESTER_ID;
        id.num_msix_vectors = TEST_MSIX_VECTORS;
        id.bdf = "0000:06:00.0";
        id.from_ioctl = true;
        identity_calls++;
        return id;
    }
    PcieStatus import_dmabuf(CUdeviceptr buffer, size_t size, DmaMapping& mapping) override
    {
        imported_buffer = buffer;
        imported_size = size;
        mapping.iova = iova;
        mapping.handle = 42;
        mapping.size = size;
        imports++;
        return PcieStatus::SUCCESS;
    }
    PcieStatus alloc_host_coherent(size_t size, HostCoherentBuffer& buffer) override
    {
        coherent_allocs++;
        coherent_size = size;
        if (coherent_status != PcieStatus::SUCCESS) {
            return coherent_status;
        }
        auto memory = std::make_shared<std::vector<uint8_t>>(size, 0);
        coherent_memory = memory;
        buffer.host = memory->data();
        buffer.device = reinterpret_cast<CUdeviceptr>(memory->data());
        buffer.size = size;
        buffer.mapping.iova = iova;
        buffer.mapping.handle = 43;
        buffer.mapping.size = size;
        buffer.owner = std::move(memory);
        return PcieStatus::SUCCESS;
    }
    PcieStatus release(uint64_t handle) override
    {
        released_handles.push_back(handle);
        return PcieStatus::SUCCESS;
    }
    PcieStatus msix_info(uint32_t vector, bool reset_count, MsixVectorInfo& info) override
    {
        msix_info_vector = vector;
        msix_info_reset = reset_count;
        info.msg_addr = TEST_MSIX_ADDR;
        info.msg_data = TEST_MSIX_DATA;
        info.num_vectors = TEST_MSIX_VECTORS;
        info.enabled = msix_enabled;
        std::lock_guard<std::mutex> lock(mutex_);
        if (reset_count) {
            irq_count_ = 0;
        }
        info.irq_count = irq_count_;
        return PcieStatus::SUCCESS;
    }
    PcieStatus msix_ctrl(uint32_t vector, bool enable, uint32_t& refs) override
    {
        ctrl_calls.emplace_back(vector, enable);
        if (msix_ctrl_status != PcieStatus::SUCCESS) {
            return msix_ctrl_status;
        }
        if (enable) {
            enabled_vectors.insert(vector);
        } else {
            enabled_vectors.erase(vector);
        }
        refs = enabled_vectors.count(vector) ? 1u + extra_holders : 0u;
        return PcieStatus::SUCCESS;
    }
    PcieStatus wait_frame(uint32_t vector, uint32_t timeout_ms, uint32_t last_count,
        uint32_t& count) override
    {
        waited_vector = vector;
        wait_calls++;
        last_wait_timeout_ms = timeout_ms;
        if (wait_frame_status != PcieStatus::SUCCESS) {
            // The MSIX_WAIT ioctl itself failing (the node went away, a driver without it).
            count = last_count;
            return wait_frame_status;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        irq_available_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
            [&] { return irq_count_ != last_count; });
        count = irq_count_;
        return count != last_count ? PcieStatus::SUCCESS : PcieStatus::TIMEOUT;
    }
    std::string description() const override { return description_; }

    uint64_t iova { TEST_IOVA };
    bool msix_enabled { true };
    CUdeviceptr imported_buffer { 0 };
    size_t imported_size { 0 };
    unsigned imports { 0 };
    unsigned identity_calls { 0 };
    std::vector<uint64_t> released_handles;
    /// alloc_host_coherent(): calls, the size asked for, a forced result, and the memory
    /// handed out (weak, to observe when the last owner drops it).
    unsigned coherent_allocs { 0 };
    size_t coherent_size { 0 };
    PcieStatus coherent_status { PcieStatus::SUCCESS };
    std::weak_ptr<std::vector<uint8_t>> coherent_memory;
    uint32_t msix_info_vector { 0xFFFFFFFFu };
    bool msix_info_reset { false };
    uint32_t waited_vector { 0xFFFFFFFFu };
    /// wait_frame() calls so far and the timeout the last one asked for.
    std::atomic<unsigned> wait_calls { 0 };
    std::atomic<uint32_t> last_wait_timeout_ms { 0 };
    /// What wait_frame() returns instead of waiting when not SUCCESS. Set before the thread
    /// that will call it starts.
    PcieStatus wait_frame_status { PcieStatus::SUCCESS };
    /// (vector, enable) in call order.
    std::vector<std::pair<uint32_t, bool>> ctrl_calls;
    std::set<uint32_t> enabled_vectors;
    /// Forced result of msix_ctrl, e.g. UNSUPPORTED for a driver without the ioctl.
    PcieStatus msix_ctrl_status { PcieStatus::SUCCESS };
    /// Other fds the fake reports as holding a vector, added to refs.
    uint32_t extra_holders { 0 };

private:
    std::string description_;
    std::mutex mutex_;
    std::condition_variable irq_available_;
    uint32_t irq_count_ { 0 };
};

/// A tiny frame so the ring fits in a small buffer: 320 bytes (a 64x4 RAW10 image). Laid
/// out as PcieReceiverOp lays out its pages: the frame, then the 128-byte metadata block at
/// the next 128-byte boundary, so one page is align_up(320, 128) + 128 = 512 bytes.
constexpr uint64_t SMALL_FRAME_BYTES = 320;
constexpr uint64_t SMALL_PAGE_BYTES = 512;

RxRingConfig ring_config(uint32_t sensor, uint32_t num_buffers,
    uint64_t frame_bytes = SMALL_FRAME_BYTES, uint64_t page_bytes = 0)
{
    RxRingConfig config;
    config.sensor = sensor;
    // The sensor's RX vector in the endpoint's layout (pcie_regs.hpp msix_sif_rx_vector).
    config.vector = 8 + 2 * sensor;
    config.frame_bytes = frame_bytes;
    config.page_bytes = page_bytes ? page_bytes : align_up(frame_bytes, 128) + RX_METADATA_BYTES;
    config.num_buffers = num_buffers;
    return config;
}

} // namespace

// ---------------------------------------------------------------------------
// Ring layout: the page shape the operator chooses (RoceReceiverOp's arithmetic) and the
// register value derived from it. The frame size itself is the CSI converter's
// (hololink_module_imx258_test pins 640 + 2400 * 1080).
// ---------------------------------------------------------------------------

TEST(PcieRxLayout, RingLayoutFollowsThePageShape)
{
    const RxRingLayout layout = RxRingLayout::compute(ring_config(0, 3));
    EXPECT_EQ(layout.frame_bytes, 320u);
    EXPECT_EQ(layout.metadata_offset, 384u); // align_up(320, 128): where the endpoint writes it
    EXPECT_EQ(layout.slot_stride, 512u); // the caller's page size
    EXPECT_EQ(layout.buf_inc_pages, 4u); // 512 / 128
    EXPECT_EQ(layout.required_bytes(), 3u * 512u);
    EXPECT_EQ(layout.slot_offset(2), 2u * 512u);

    // A single-page ring rewrites the same page: no increment.
    EXPECT_EQ(RxRingLayout::compute(ring_config(0, 1)).buf_inc_pages, 0u);

    // A page larger than the minimum is honoured as given.
    const RxRingLayout roomy = RxRingLayout::compute(ring_config(0, 2, SMALL_FRAME_BYTES, 4096));
    EXPECT_EQ(roomy.metadata_offset, 384u);
    EXPECT_EQ(roomy.slot_stride, 4096u);
    EXPECT_EQ(roomy.buf_inc_pages, 32u);

    // The IMX258 1080p frame: 2592640 bytes is already a multiple of 128, so the metadata
    // block follows it directly and the page is 2592640 + 128.
    const RxRingLayout imx258 = RxRingLayout::compute(ring_config(0, 2, 640u + 2400u * 1080u));
    EXPECT_EQ(imx258.metadata_offset, 2592640u);
    EXPECT_EQ(imx258.slot_stride, 2592768u);
}

TEST(PcieRxLayout, RingLayoutLimitsFollowTheEndpointRegisters)
{
    EXPECT_EQ(RxRingLayout::compute(ring_config(0, 3)).validate(), nullptr);
    // BUF_PTR_RANGE is 12 bits: [1, 4096].
    EXPECT_NE(RxRingLayout::compute(ring_config(0, 0)).validate(), nullptr);
    EXPECT_EQ(RxRingLayout::compute(ring_config(0, RX_MAX_BUFFERS)).validate(), nullptr);
    EXPECT_NE(RxRingLayout::compute(ring_config(0, RX_MAX_BUFFERS + 1)).validate(), nullptr);
    // BUF_LEN is 32 bits, and an empty frame is not a frame.
    EXPECT_NE(RxRingLayout::compute(ring_config(0, 2, 0)).validate(), nullptr);
    EXPECT_EQ(RxRingLayout::compute(ring_config(0, 2, 0xFFFFFFFFull)).validate(), nullptr);
    EXPECT_NE(RxRingLayout::compute(ring_config(0, 2, 0x1'0000'0000ull)).validate(), nullptr);
    // A page must hold the frame and its metadata block, and BUF_INC counts 128-byte units.
    EXPECT_NE(RxRingLayout::compute(ring_config(0, 2, SMALL_FRAME_BYTES, 384)).validate(), nullptr);
    EXPECT_NE(RxRingLayout::compute(ring_config(0, 2, SMALL_FRAME_BYTES, 520)).validate(), nullptr);
    EXPECT_EQ(RxRingLayout::compute(ring_config(0, 2, SMALL_FRAME_BYTES, 640)).validate(), nullptr);
}

TEST(PcieRxLayout, RejectsBuffersTheAddressGeneratorCannotUse)
{
    const RxRingLayout layout = RxRingLayout::compute(ring_config(0, 3));
    EXPECT_NE(layout.validate_buffer(TEST_IOVA, layout.required_bytes() - 1), nullptr);
    EXPECT_NE(layout.validate_buffer(TEST_IOVA + 64, layout.required_bytes()), nullptr);
    // A 1536-byte ring starting 1024 bytes below 4 GiB straddles the boundary.
    EXPECT_NE(layout.validate_buffer(0x1'0000'0000ull - 1024, layout.required_bytes()), nullptr);
    EXPECT_EQ(layout.validate_buffer(TEST_IOVA, layout.required_bytes()), nullptr);
}

// ---------------------------------------------------------------------------
// Metadata decoding: the HSB end-of-frame block, zero padded.
// ---------------------------------------------------------------------------

TEST(PcieRxMetadata, DecodesTheHsbMetadataBlock)
{
    std::vector<uint8_t> raw(RX_METADATA_BYTES, 0);
    raw[0x03] = 0x01; // flags = 1 (unsync)
    raw[0x1E] = 0x12; // valid_bytes = 0x1234
    raw[0x1F] = 0x34;
    raw[0x22] = 0xAB; // frame_number = 0xABCD
    raw[0x23] = 0xCD;
    const RxMetadata metadata = parse_rx_metadata(raw.data(), raw.size(), 2, 0xA5);
    EXPECT_TRUE(metadata.written);
    EXPECT_TRUE(metadata.parsed);
    EXPECT_EQ(metadata.slot, 2u);
    EXPECT_EQ(metadata.flags, 1u);
    EXPECT_TRUE(metadata.unsync());
    EXPECT_EQ(metadata.valid_bytes, 0x1234u);
    EXPECT_EQ(metadata.frame_number, 0xABCDu);
}

TEST(PcieRxMetadata, WrittenBlockWithNonZeroPaddingIsNotAnHsbBlock)
{
    // The old WR-IMM payload layout (fields at 0x50 / 0x68 / 0x72) is no longer decoded: a
    // block whose padding past 0x30 is not zero is reported written but not parsed, so the
    // monitor never delivers a frame from it and describe_slots() names it.
    std::vector<uint8_t> raw(RX_METADATA_BYTES, 0);
    raw[0x1F] = 0x40; // what would be valid_bytes in an HSB block ...
    raw[0x53] = 0x02; // ... but the padding is not zero
    const RxMetadata metadata = parse_rx_metadata(raw.data(), raw.size(), 1, 0);
    EXPECT_TRUE(metadata.written);
    EXPECT_FALSE(metadata.parsed);
    EXPECT_EQ(metadata.valid_bytes, 0u) << "no field is taken from an unrecognised block";
    EXPECT_EQ(metadata.frame_number, 0u);
}

TEST(PcieRxMetadata, UntouchedBlockIsNotParsed)
{
    std::vector<uint8_t> raw(RX_METADATA_BYTES, 0xA5);
    const RxMetadata metadata = parse_rx_metadata(raw.data(), raw.size(), 0, 0xA5);
    EXPECT_FALSE(metadata.written);
    EXPECT_FALSE(metadata.parsed);
    EXPECT_FALSE(parse_rx_metadata(raw.data(), 16, 0, 0).written);
}

// ---------------------------------------------------------------------------
// PcieReceiver start / stop / close and the attachment values.
// ---------------------------------------------------------------------------

TEST(PcieReceiver, StartMapsReadsMsixRoutingAndBaselines)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    const CUdeviceptr buffer = 0x7f0000000000ull;
    PcieReceiver receiver(access, ring_config(1, 3), buffer, 3 * 512);
    // The buffer is an address, not memory, so close()'s write watch could not read it and
    // would hold the ring (PcieReceiverTeardown.HoldsARingTheWatchCannotRead); this test is
    // about the start / close mechanics, so the teardown steps are off.
    receiver.set_teardown_timing(0, 0);
    // The device identity is read once, at construction.
    EXPECT_EQ(access->identity_calls, 1u);
    EXPECT_EQ(receiver.iova(), 0u) << "no mapping before start()";
    EXPECT_FALSE(receiver.vector_enabled());
    EXPECT_TRUE(access->ctrl_calls.empty());

    ASSERT_TRUE(receiver.start());
    EXPECT_TRUE(receiver.running());
    EXPECT_EQ(access->imports, 1u);
    EXPECT_EQ(access->imported_buffer, buffer);
    EXPECT_EQ(access->imported_size, 3u * 512u);
    EXPECT_EQ(receiver.frame_buffer(), buffer);
    // MSI-X routing was read for this sensor's RX vector (10 for sensor 1) with the counter
    // reset, and the baseline wait_frame() polled the same vector.
    EXPECT_EQ(access->msix_info_vector, 10u);
    EXPECT_TRUE(access->msix_info_reset);
    EXPECT_EQ(access->waited_vector, 10u);
    EXPECT_EQ(receiver.msix_vectors(), TEST_MSIX_VECTORS);
    // The receiver, not the channel, turned the vector on -- once, after the baseline.
    EXPECT_TRUE(receiver.vector_enabled());
    ASSERT_EQ(access->ctrl_calls.size(), 1u);
    EXPECT_EQ(access->ctrl_calls[0], std::make_pair(10u, true));
    EXPECT_EQ(access->enabled_vectors, (std::set<uint32_t> { 10 }));

    // What the cpnxversa_100 channel programs the endpoint from (PcieReceiverAttachmentV1).
    PcieReceiverAttachmentV1& attachment = receiver;
    EXPECT_EQ(attachment.iova(), TEST_IOVA);
    EXPECT_EQ(attachment.window_bytes(), 320u);
    EXPECT_EQ(attachment.buf_inc_pages(), 4u);
    EXPECT_EQ(attachment.num_buffers(), 3u);
    EXPECT_EQ(attachment.vector(), 10u);
    EXPECT_FALSE(attachment.disable_metadata());

    receiver.close();
    EXPECT_FALSE(receiver.running());
    // Vector off before the mapping went, and exactly once.
    EXPECT_FALSE(receiver.vector_enabled());
    ASSERT_EQ(access->ctrl_calls.size(), 2u);
    EXPECT_EQ(access->ctrl_calls[1], std::make_pair(10u, false));
    EXPECT_TRUE(access->enabled_vectors.empty());
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));
    receiver.close(); // idempotent
    EXPECT_EQ(access->released_handles.size(), 1u);
    EXPECT_EQ(access->ctrl_calls.size(), 2u) << "close() twice disables once";
}

TEST(PcieReceiver, StartFailsCleanlyWhenTheDriverLacksMsixCtrl)
{
    // A driver predating HL_PCIE_IOC_MSIX_CTRL leaves every vector masked forever, and this
    // receiver no longer programs the table itself, so it must refuse rather than wait on a
    // vector that can never fire. The mapping it made is released again.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    access->msix_ctrl_status = PcieStatus::UNSUPPORTED;
    PcieReceiver receiver(access, ring_config(1, 3), 0x7f0000000000ull, 3 * 4096);
    EXPECT_FALSE(receiver.start());
    EXPECT_FALSE(receiver.running());
    EXPECT_FALSE(receiver.vector_enabled());
    EXPECT_EQ(access->imports, 1u);
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));
    ASSERT_EQ(access->ctrl_calls.size(), 1u) << "no disable for an enable that failed";
    EXPECT_EQ(access->ctrl_calls[0], std::make_pair(10u, true));
}

TEST(PcieReceiver, VectorSharedWithAnotherFdIsStillReleasedOnClose)
{
    // The driver refcounts holders across fds; the receiver only ever drops its own hold.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    access->extra_holders = 1;
    PcieReceiver receiver(access, ring_config(0, 3), 0x7f0000000000ull, 3 * 4096);
    ASSERT_TRUE(receiver.start());
    EXPECT_TRUE(receiver.vector_enabled());
    receiver.close();
    ASSERT_EQ(access->ctrl_calls.size(), 2u);
    EXPECT_EQ(access->ctrl_calls[0], std::make_pair(8u, true));
    EXPECT_EQ(access->ctrl_calls[1], std::make_pair(8u, false));
}

TEST(PcieReceiver, DisableMetadataIsRejectedAtStart)
{
    // The monitor finds frames through the metadata blocks, so a ring without them could
    // never deliver one: start() refuses rather than attach a receiver that only misses.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    RxRingConfig config = ring_config(0, 1);
    config.disable_metadata = true;
    PcieReceiver receiver(access, config, 0x1000, 4096);
    EXPECT_FALSE(receiver.start());
    EXPECT_TRUE(access->released_handles.empty()) << "nothing was mapped";
    EXPECT_EQ(receiver.buf_inc_pages(), 0u) << "a single-slot ring has no increment";
    EXPECT_EQ(receiver.num_buffers(), 1u);
}

TEST(PcieReceiver, EndpointAllocatedRingIsReadInPlaceWithoutCuda)
{
    // A GPU that cannot dma-buf export gets its ring from the device access: coherent host
    // memory the endpoint writes and the receiver reads directly -- no CUDA context on the
    // monitor thread, no copy. The caller's buffer arguments are placeholders.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(1, 3), 0, 0, FrameBufferSource::DeviceAccess);
    EXPECT_EQ(receiver.frame_buffer(), 0u) << "nothing allocated before start()";
    EXPECT_FALSE(receiver.frame_buffer_owner());
    ASSERT_TRUE(receiver.start());
    EXPECT_EQ(access->imports, 0u) << "nothing of the caller's to export";
    EXPECT_EQ(access->coherent_allocs, 1u);
    EXPECT_EQ(access->coherent_size, 3u * SMALL_PAGE_BYTES) << "sized from the ring layout";
    std::shared_ptr<std::vector<uint8_t>> memory = access->coherent_memory.lock();
    ASSERT_TRUE(memory);
    EXPECT_EQ(receiver.frame_buffer(), reinterpret_cast<CUdeviceptr>(memory->data()));
    EXPECT_EQ(receiver.iova(), TEST_IOVA) << "what the channel programs: the driver's IOVA";
    EXPECT_EQ(receiver.window_bytes(), SMALL_FRAME_BYTES);
    EXPECT_EQ(receiver.num_buffers(), 3u);
    std::shared_ptr<void> owner = receiver.frame_buffer_owner();
    EXPECT_EQ(owner.get(), static_cast<void*>(memory.get()));

    struct Guard {
        PcieReceiver& receiver;
        std::thread& monitor;
        ~Guard()
        {
            receiver.close();
            if (monitor.joinable()) {
                monitor.join();
            }
        }
    };
    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    Guard guard { receiver, monitor };

    // "The endpoint wrote frame 7 into slot 1": the block lands in the mapped memory and
    // the monitor finds it there through the stock read_slot_metadata().
    uint8_t* block = memory->data() + receiver.slot_offset(1) + receiver.metadata_offset();
    block[0x22] = 0;
    block[0x23] = 7;
    block[0x1F] = 0x40; // valid_bytes
    access->complete();
    PcieFrameInfo info;
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 7u);
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_EQ(info.frame_memory, receiver.frame_buffer() + receiver.slot_offset(1));
    EXPECT_EQ(info.bytes_written, 0x40u);

    // close() ends the endpoint's use of the allocation and drops the receiver's hold on
    // the memory; a consumer still holding frame_buffer_owner() keeps it alive.
    receiver.close();
    monitor.join();
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 43 }));
    EXPECT_EQ(receiver.frame_buffer(), 0u);
    EXPECT_FALSE(receiver.frame_buffer_owner());
    memory.reset();
    EXPECT_TRUE(access->coherent_memory.lock()) << "the consumer's owner keeps the memory";
    owner.reset();
    EXPECT_FALSE(access->coherent_memory.lock()) << "gone with the last owner";
}

// ---------------------------------------------------------------------------
// Teardown: the drain for the frame in flight, the write watch and the hold (close()).
// ---------------------------------------------------------------------------

namespace {

/// Writes a frame-end block the endpoint would have written for `frame_number` into the
/// metadata block at `block`, with `valid_bytes` (zero padding unless the caller dirties it).
void write_frame_end(uint8_t* block, uint16_t frame_number, uint64_t valid_bytes, uint32_t flags = 0)
{
    std::memset(block, 0, RX_METADATA_BYTES);
    for (int i = 0; i < 4; i++) {
        block[0x00 + i] = static_cast<uint8_t>(flags >> (8 * (3 - i)));
    }
    for (int i = 0; i < 8; i++) {
        block[0x18 + i] = static_cast<uint8_t>(valid_bytes >> (8 * (7 - i)));
    }
    block[0x22] = static_cast<uint8_t>(frame_number >> 8);
    block[0x23] = static_cast<uint8_t>(frame_number & 0xFF);
}

/// A receiver on an endpoint-allocated ring (the fake's host memory, so the receiver's
/// stock read_ring()/write_ring() work with no CUDA), its monitor thread and the memory.
struct HostRingFixture {
    std::shared_ptr<FakePcieDeviceAccess> access { std::make_shared<FakePcieDeviceAccess>() };
    PcieReceiver receiver;
    std::shared_ptr<std::vector<uint8_t>> memory;
    std::thread monitor;

    explicit HostRingFixture(uint32_t slots, std::optional<unsigned> drain_ms = 0,
        std::optional<unsigned> watch_ms = 0, bool run_monitor = true)
        : receiver(access, ring_config(1, slots), 0, 0, FrameBufferSource::DeviceAccess)
    {
        receiver.set_teardown_timing(drain_ms, watch_ms);
        if (!receiver.start()) {
            throw std::runtime_error("start failed");
        }
        memory = access->coherent_memory.lock();
        if (!memory) {
            throw std::runtime_error("no ring memory");
        }
        if (run_monitor) {
            monitor = std::thread([this] { receiver.blocking_monitor(); });
        }
    }
    ~HostRingFixture()
    {
        receiver.close();
        if (monitor.joinable()) {
            monitor.join();
        }
    }
    uint8_t* block(uint32_t slot) { return memory->data() + receiver.slot_offset(slot) + receiver.metadata_offset(); }
    uint8_t* window(uint32_t slot) { return memory->data() + receiver.slot_offset(slot); }
    bool padding_zero(uint32_t slot)
    {
        const uint8_t* b = block(slot);
        return std::all_of(b + 0x30, b + RX_METADATA_BYTES, [](uint8_t v) { return v == 0; });
    }
};

} // namespace

TEST(PcieReceiverTeardown, DrainWaitsForTheFrameInFlightThenReleases)
{
    // The disarm lets the frame the endpoint is on finish; its completion is what close()
    // waits for before the mapping goes, with the bound given here.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    receiver.set_teardown_timing(500, 0);
    ASSERT_TRUE(receiver.start());
    const unsigned waits_before = access->wait_calls;

    std::thread endpoint([&access] {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        access->complete(1);
    });
    const auto started = std::chrono::steady_clock::now();
    receiver.close();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    endpoint.join();

    EXPECT_EQ(access->wait_calls, waits_before + 1) << "one drain wait on the vector";
    EXPECT_EQ(access->last_wait_timeout_ms, 500u);
    EXPECT_GE(elapsed, std::chrono::milliseconds(60)) << "released before the frame completed";
    EXPECT_LT(elapsed, std::chrono::milliseconds(400)) << "did not return when the frame completed";
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));
    EXPECT_FALSE(receiver.held());
}

TEST(PcieReceiverTeardown, DrainRunsOutItsBoundWhenNothingCompletes)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    receiver.set_teardown_timing(50, 0);
    ASSERT_TRUE(receiver.start());
    const auto started = std::chrono::steady_clock::now();
    receiver.close();
    EXPECT_GE(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(50));
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));
}

TEST(PcieReceiverTeardown, NothingToDrainWhenTheVectorWasNeverEnabled)
{
    // A start() that failed before the vector was enabled was never armed; close() has no
    // frame to wait for and issues no wait beyond start()'s baseline.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    access->msix_ctrl_status = PcieStatus::UNSUPPORTED;
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    receiver.set_teardown_timing(500, 500);
    EXPECT_FALSE(receiver.start());
    const unsigned waits = access->wait_calls;
    const auto started = std::chrono::steady_clock::now();
    receiver.close();
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(100));
    EXPECT_EQ(access->wait_calls, waits);
}

TEST(PcieReceiverTeardown, DrainBoundFollowsTheMeasuredFramePeriod)
{
    // Two completions 30 ms apart measure the period; the drain bound is two of them, held
    // to the 40 ms floor here; with nothing measured it is 100 ms.
    HostRingFixture ring(3, std::nullopt, 0);
    EXPECT_EQ(ring.receiver.frame_period_ns(), 0u);
    write_frame_end(ring.block(0), 1, 0x40);
    ring.access->complete(1);
    PcieFrameInfo info;
    ASSERT_TRUE(ring.receiver.get_next_frame(1000, info));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    write_frame_end(ring.block(1), 2, 0x40);
    ring.access->complete(1);
    ASSERT_TRUE(ring.receiver.get_next_frame(1000, info));
    EXPECT_GE(ring.receiver.frame_period_ns(), 30u * 1000000u);
    EXPECT_LT(ring.receiver.frame_period_ns(), 500u * 1000000u);

    ring.receiver.close();
    ring.monitor.join();
    EXPECT_GE(ring.access->last_wait_timeout_ms, 40u) << "the floor";
    EXPECT_LE(ring.access->last_wait_timeout_ms, 250u) << "the cap";
}

TEST(PcieReceiverTeardown, WatchReleasesARingNobodyWrites)
{
    HostRingFixture ring(3, 0, 20, /*run_monitor=*/false);
    ring.receiver.close();
    EXPECT_EQ(ring.access->released_handles, (std::vector<uint64_t> { 43 }));
    EXPECT_FALSE(ring.receiver.held());
    // The canaries went over the slot windows (no frame was delivered, so none is protected).
    EXPECT_NE(ring.window(0)[0], 0u);
    EXPECT_NE(ring.window(2)[0], 0u);
}

TEST(PcieReceiverTeardown, HoldsARingTheWatchCannotRead)
{
    // A caller's device buffer with no CUDA context to read it through: the watch cannot
    // run, which shows nothing about the endpoint, so the ring is held rather than released
    // unobserved. (A watch the caller turned off is the caller's decision: see the drain
    // tests above, which release.)
    const size_t held_before = PcieReceiver::held_rings();
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    receiver.set_teardown_timing(0, 10);
    ASSERT_TRUE(receiver.start());
    receiver.close();
    EXPECT_TRUE(receiver.held());
    EXPECT_TRUE(access->released_handles.empty()) << "a ring nobody watched is not released";
    EXPECT_EQ(PcieReceiver::held_rings(), held_before + 1);
}

TEST(PcieReceiverTeardown, CloseKeepingRingHoldsAQuietRing)
{
    // The channel did not confirm the disarm: the ring is held although nothing writes into
    // it, and without waiting out the drain or the watch.
    const size_t held_before = PcieReceiver::held_rings();
    std::weak_ptr<std::vector<uint8_t>> memory;
    {
        HostRingFixture ring(3, 500, 500, /*run_monitor=*/false);
        memory = ring.memory;
        const auto started = std::chrono::steady_clock::now();
        ring.receiver.close_keeping_ring();
        EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(200));
        EXPECT_TRUE(ring.receiver.held());
        EXPECT_TRUE(ring.access->released_handles.empty());
        EXPECT_EQ(ring.access->enabled_vectors.count(10), 0u) << "its vector is disabled all the same";
        EXPECT_EQ(PcieReceiver::held_rings(), held_before + 1);
        // Closing again changes nothing.
        ring.receiver.close();
        EXPECT_TRUE(ring.access->released_handles.empty());
        ring.memory.reset();
    }
    EXPECT_TRUE(memory.lock()) << "the hold keeps the ring memory alive past the receiver";
}

TEST(PcieReceiverTeardown, WatchHoldsARingStillBeingWritten)
{
    // An endpoint that keeps writing after the disarm and drain: the ring is parked, not
    // freed -- no release, vector disabled, memory kept past the receiver -- and the
    // process-wide count says so.
    //
    // The endpoint is the watch's round hook: it runs on the closing thread once that
    // round's canary is in place, so the write happens in every round, after the canary
    // and before the comparison, and never at the same time as the watch's own access to
    // the byte.
    const size_t held_before = PcieReceiver::held_rings();
    std::weak_ptr<std::vector<uint8_t>> memory;
    std::shared_ptr<FakePcieDeviceAccess> access;
    {
        HostRingFixture ring(3, 0, 10, /*run_monitor=*/false);
        access = ring.access;
        memory = ring.memory;
        unsigned rounds = 0;
        ring.receiver.set_watch_round_hook([&ring, &rounds](unsigned round) {
            EXPECT_EQ(round, rounds);
            // Whatever the canary's first byte is this round, this is not it.
            ring.window(1)[0] = static_cast<uint8_t>(~ring.window(1)[0]);
            rounds++;
        });
        ring.receiver.close();
        EXPECT_GE(rounds, 2u) << "a round that found a write is repeated";
        EXPECT_TRUE(ring.receiver.held());
        EXPECT_TRUE(ring.access->released_handles.empty()) << "a held ring is never released";
        EXPECT_EQ(ring.access->enabled_vectors.count(10), 0u) << "but its vector is disabled";
        EXPECT_EQ(PcieReceiver::held_rings(), held_before + 1);
        ring.memory.reset();
    }
    EXPECT_TRUE(memory.lock()) << "the hold keeps the ring memory alive past the receiver";
    EXPECT_GT(access.use_count(), 1) << "and the device handle";
}

TEST(PcieReceiverTeardown, WatchReleasesOnceTheWriterStops)
{
    // The frame in flight outlasts the drain and lands during the first watch round: that
    // round is dirty, the next is quiet, and the ring is released rather than held.
    const size_t held_before = PcieReceiver::held_rings();
    HostRingFixture ring(3, 0, 10, /*run_monitor=*/false);
    unsigned rounds = 0;
    ring.receiver.set_watch_round_hook([&ring, &rounds](unsigned round) {
        if (round == 0) {
            ring.window(2)[0] = static_cast<uint8_t>(~ring.window(2)[0]);
        }
        rounds++;
    });
    ring.receiver.close();
    EXPECT_EQ(rounds, 2u) << "one dirty round, one quiet round";
    EXPECT_FALSE(ring.receiver.held());
    EXPECT_EQ(ring.access->released_handles, (std::vector<uint64_t> { 43 }));
    EXPECT_EQ(PcieReceiver::held_rings(), held_before);
}

TEST(PcieReceiverTeardown, WatchSeesAFrameEndWithoutABodyWrite)
{
    // A frame that completes during the watch shows through its metadata block alone: no
    // byte of a slot window has to change for the round to be dirty.
    HostRingFixture ring(3, 0, 10, /*run_monitor=*/false);
    unsigned rounds = 0;
    ring.receiver.set_watch_round_hook([&ring, &rounds](unsigned round) {
        if (round == 0) {
            write_frame_end(ring.block(1), 7, 0x40);
        }
        rounds++;
    });
    ring.receiver.close();
    EXPECT_EQ(rounds, 2u);
    EXPECT_FALSE(ring.receiver.held());
}

// ---------------------------------------------------------------------------
// Overruns: padding an oversize frame left in a block is cleared again, before and after.
// ---------------------------------------------------------------------------

TEST(PcieReceiverOverrun, DirtyPaddingIsClearedAndTheFrameDelivered)
{
    // A valid head over padding an overrun dirtied: not an HSB block as written, so the
    // monitor zeroes the padding and looks again at once instead of waiting out the settle
    // time and reporting a miss.
    HostRingFixture ring(3);
    write_frame_end(ring.block(1), 7, 0x40);
    ring.block(1)[0x50] = 0xAA;
    ring.access->complete(1);
    PcieFrameInfo info;
    ASSERT_TRUE(ring.receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 7u);
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_TRUE(ring.padding_zero(1));
    EXPECT_EQ(ring.receiver.padding_cleared(), 1u);
}

TEST(PcieReceiverOverrun, OversizeFrameSweepsTheBlocksItCovered)
{
    // Slot stride 512, block at +384. A frame from slot 0 of 1500 bytes ran over the blocks
    // of slots 1 (at 896) and 2 (at 1408) but not 3 (at 1920): their padding is cleared on
    // delivery, slot 3's is left alone.
    HostRingFixture ring(4);
    for (uint32_t slot = 1; slot < 4; slot++) {
        ring.block(slot)[0x50] = 0xAA;
    }
    write_frame_end(ring.block(0), 3, 1500);
    ring.access->complete(1);
    PcieFrameInfo info;
    ASSERT_TRUE(ring.receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 3u);
    EXPECT_EQ(info.bytes_written, 1500u);
    EXPECT_EQ(ring.receiver.oversize_frames(), 1u);
    EXPECT_TRUE(ring.padding_zero(1));
    EXPECT_TRUE(ring.padding_zero(2));
    EXPECT_FALSE(ring.padding_zero(3));
    EXPECT_EQ(ring.receiver.padding_cleared(), 2u);
}

TEST(PcieReceiverOverrun, AHeadTheEndpointDidNotWriteIsNotDelivered)
{
    // Pixel data where the head should be, zero padding: parses, but its flags word is one
    // the endpoint never writes.
    HostRingFixture ring(3);
    write_frame_end(ring.block(1), 7, 0x40, 0xDEAD0000u);
    ring.access->complete(1);
    PcieFrameInfo info;
    EXPECT_FALSE(ring.receiver.get_next_frame(300, info));
}

TEST(PcieReceiver, EndpointAllocationFailureFailsStartCleanly)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    access->coherent_status = PcieStatus::UNSUPPORTED;
    PcieReceiver receiver(access, ring_config(1, 3), 0, 0, FrameBufferSource::DeviceAccess);
    EXPECT_FALSE(receiver.start());
    EXPECT_FALSE(receiver.running());
    EXPECT_EQ(access->coherent_allocs, 1u);
    EXPECT_EQ(access->imports, 0u);
    EXPECT_TRUE(access->released_handles.empty()) << "nothing to release";
    EXPECT_TRUE(access->ctrl_calls.empty()) << "the vector is never enabled";
    EXPECT_EQ(receiver.frame_buffer(), 0u);
}

// ---------------------------------------------------------------------------
// The GPU metadata scan. These need a CUDA device and skip without one; the primary context
// is made current for the test and cleared again afterwards so no later test inherits it.
// ---------------------------------------------------------------------------

class CudaPrimaryContext : public ::testing::Test {
protected:
    void SetUp() override
    {
        if (cuInit(0) != CUDA_SUCCESS) {
            GTEST_SKIP() << "no CUDA driver";
        }
        int count = 0;
        if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }
        ASSERT_EQ(cuDeviceGet(&device_, 0), CUDA_SUCCESS);
        if (cuDevicePrimaryCtxRetain(&context_, device_) != CUDA_SUCCESS) {
            GTEST_SKIP() << "no primary context";
        }
        ASSERT_EQ(cuCtxSetCurrent(context_), CUDA_SUCCESS);
    }
    void TearDown() override
    {
        if (context_) {
            cuCtxSetCurrent(nullptr);
            cuDevicePrimaryCtxRelease(device_);
            context_ = nullptr;
        }
    }

    /// Pinned, device-mapped memory: what the kernel reads, written here by the test.
    struct PinnedRing {
        void* host { nullptr };
        CUdeviceptr device { 0 };
        size_t size { 0 };
        ~PinnedRing()
        {
            if (host) {
                cuMemFreeHost(host);
            }
        }
    };
    static std::shared_ptr<PinnedRing> pinned_ring(size_t size)
    {
        auto ring = std::make_shared<PinnedRing>();
        if (cuMemHostAlloc(&ring->host, size, CU_MEMHOSTALLOC_DEVICEMAP) != CUDA_SUCCESS) {
            return nullptr;
        }
        std::memset(ring->host, 0, size);
        if (cuMemHostGetDevicePointer(&ring->device, ring->host, 0) != CUDA_SUCCESS) {
            return nullptr;
        }
        ring->size = size;
        return ring;
    }

    CUdevice device_ { 0 };
    CUcontext context_ { nullptr };
};

TEST_F(CudaPrimaryContext, MetadataScanKernelMatchesTheCpuParser)
{
    // Every kind of block the parser distinguishes, spread over a full-size ring; the kernel
    // must report exactly what parse_rx_metadata() reports for each slot.
    const RxRingLayout layout = RxRingLayout::compute(ring_config(0, 4096));
    auto ring = pinned_ring(layout.required_bytes());
    ASSERT_TRUE(ring);
    uint32_t seed = 12345;
    const auto next_byte = [&seed]() {
        seed = seed * 1103515245u + 12345u;
        return static_cast<uint8_t>(seed >> 16);
    };
    for (uint32_t s = 0; s < layout.num_buffers; s++) {
        uint8_t* block = static_cast<uint8_t*>(ring->host) + layout.slot_offset(s) + layout.metadata_offset;
        const auto write_valid = [&](uint64_t valid_bytes) {
            // flags = s (be32 at 0x00), valid_bytes (be64 at 0x18), frame = s (be16 at 0x22)
            for (int i = 0; i < 4; i++) {
                block[0x00 + i] = static_cast<uint8_t>(s >> (24 - 8 * i));
            }
            for (int i = 0; i < 8; i++) {
                block[0x18 + i] = static_cast<uint8_t>(valid_bytes >> (56 - 8 * i));
            }
            block[0x22] = static_cast<uint8_t>(s >> 8);
            block[0x23] = static_cast<uint8_t>(s);
        };
        switch (s % 5) {
        case 0: // untouched
            break;
        case 1: // a valid block
            write_valid(0x1000 + s);
            break;
        case 2: // valid fields but non-zero padding: written, not parsed
            write_valid(0x1000 + s);
            block[0x30 + (s % 0x50)] = 0x5A;
            break;
        case 3: // parsed but nothing written into the slot
            write_valid(0);
            break;
        default: // noise
            for (size_t i = 0; i < RX_METADATA_BYTES; i++) {
                block[i] = next_byte();
            }
            break;
        }
    }

    MetadataScanner scanner(layout);
    std::vector<SlotScan> entries(layout.num_buffers);
    ASSERT_TRUE(scanner.scan(ring->device, entries.data()));
    for (uint32_t s = 0; s < layout.num_buffers; s++) {
        const uint8_t* block = static_cast<const uint8_t*>(ring->host) + layout.slot_offset(s) + layout.metadata_offset;
        const RxMetadata cpu = parse_rx_metadata(block, RX_METADATA_BYTES, s, 0);
        const SlotScan& gpu = entries[s];
        ASSERT_EQ(gpu.written, cpu.written) << "slot " << s;
        ASSERT_EQ(gpu.parsed, cpu.parsed) << "slot " << s;
        ASSERT_EQ(gpu.flags, cpu.flags) << "slot " << s;
        ASSERT_EQ(gpu.valid_bytes, cpu.valid_bytes) << "slot " << s;
        ASSERT_EQ(gpu.frame_number, cpu.frame_number) << "slot " << s;
    }
    // A second scan after a change sees the change: no stale copy anywhere.
    uint8_t* last = static_cast<uint8_t*>(ring->host) + layout.slot_offset(4095) + layout.metadata_offset;
    std::memset(last, 0, RX_METADATA_BYTES);
    last[0x1F] = 0x40;
    last[0x23] = 9;
    ASSERT_TRUE(scanner.scan(ring->device, entries.data()));
    EXPECT_TRUE(entries[4095].parsed);
    EXPECT_EQ(entries[4095].valid_bytes, 0x40u);
    EXPECT_EQ(entries[4095].frame_number, 9u);
}

TEST_F(CudaPrimaryContext, EndpointAllocatedRingIsScannedOnTheDevice)
{
    // The stock receiver with a host-coherent ring the GPU can address: start() builds the
    // scanner in the test's context, the monitor thread (with that context current, as the
    // operator's is) finds the frame through the kernel, and the raw block is still fetched.
    class PinnedFakeAccess : public FakePcieDeviceAccess {
    public:
        explicit PinnedFakeAccess(CUcontext context)
            : context_(context)
        {
        }
        PcieStatus alloc_host_coherent(size_t size, HostCoherentBuffer& buffer) override
        {
            coherent_allocs++;
            auto ring = pinned_ring(size);
            if (!ring) {
                return PcieStatus::FAILED;
            }
            pinned = ring;
            buffer.host = ring->host;
            buffer.device = ring->device;
            buffer.size = size;
            buffer.mapping.iova = iova;
            buffer.mapping.handle = 44;
            buffer.mapping.size = size;
            buffer.owner = std::move(ring);
            return PcieStatus::SUCCESS;
        }
        std::weak_ptr<PinnedRing> pinned;

    private:
        CUcontext context_;
    };

    auto access = std::make_shared<PinnedFakeAccess>(context_);
    PcieReceiver receiver(access, ring_config(1, 3), 0, 0, FrameBufferSource::DeviceAccess);
    ASSERT_TRUE(receiver.start());
    auto ring = access->pinned.lock();
    ASSERT_TRUE(ring);
    EXPECT_EQ(receiver.device_scans(), 0u);

    struct Guard {
        PcieReceiver& receiver;
        std::thread& monitor;
        ~Guard()
        {
            receiver.close();
            if (monitor.joinable()) {
                monitor.join();
            }
        }
    };
    std::thread monitor([&receiver, context = context_] {
        cuCtxSetCurrent(context);
        receiver.blocking_monitor();
    });
    Guard guard { receiver, monitor };

    uint8_t* block = static_cast<uint8_t*>(ring->host) + receiver.slot_offset(1) + receiver.metadata_offset();
    block[0x23] = 7;
    block[0x1F] = 0x40;
    access->complete();
    PcieFrameInfo info;
    ASSERT_TRUE(receiver.get_next_frame(2000, info));
    EXPECT_GE(receiver.device_scans(), 1u) << "the kernel, not the per-slot path, found it";
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_EQ(info.frame_number, 7u);
    EXPECT_EQ(info.bytes_written, 0x40u);
    EXPECT_EQ(info.raw_metadata[0x23], 7u);
    EXPECT_EQ(info.frame_memory, receiver.frame_buffer() + receiver.slot_offset(1));

    // A second frame in another slot is found the same way.
    block = static_cast<uint8_t*>(ring->host) + receiver.slot_offset(2) + receiver.metadata_offset();
    block[0x23] = 8;
    block[0x1F] = 0x40;
    access->complete();
    ASSERT_TRUE(receiver.get_next_frame(2000, info));
    EXPECT_EQ(info.page_number, 2u);
    EXPECT_EQ(info.frame_number, 8u);
    EXPECT_GE(receiver.device_scans(), 2u);

    // close() from this thread tears the scanner down in its own context.
    receiver.close();
    monitor.join();
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 44 }));
}

TEST(PcieReceiver, StartFailsCleanlyWhenTheBufferOrLayoutIsRejected)
{
    // Too small for three pages (1536 bytes): the mapping is made, rejected and released again.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 3), 0x1000, 1024);
    EXPECT_FALSE(receiver.start());
    EXPECT_FALSE(receiver.running());
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));

    // A misaligned IOVA is rejected the same way.
    auto misaligned = std::make_shared<FakePcieDeviceAccess>();
    misaligned->iova = TEST_IOVA + 64;
    PcieReceiver bad_iova(misaligned, ring_config(0, 2), 0x1000, 1 << 20);
    EXPECT_FALSE(bad_iova.start());
    EXPECT_EQ(misaligned->released_handles, (std::vector<uint64_t> { 42 }));

    // Zero buffers never reaches the device.
    auto untouched = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver zero(untouched, ring_config(0, 0), 0x1000, 1 << 20);
    EXPECT_FALSE(zero.start());
    EXPECT_EQ(untouched->imports, 0u);
}

TEST(PcieReceiver, StartRejectsAVectorTheDeviceCannotServe)
{
    // Sensor 2's RX vector (12) is beyond the 12 allocated vectors: an under-allocated host
    // refuses the sensor before anything is armed.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver too_many(access, ring_config(2, 2), 0x1000, 1 << 20);
    EXPECT_FALSE(too_many.start());
    EXPECT_FALSE(too_many.running());
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));

    // MSI-X disabled on the device.
    auto disabled = std::make_shared<FakePcieDeviceAccess>();
    disabled->msix_enabled = false;
    PcieReceiver receiver(disabled, ring_config(0, 2), 0x1000, 1 << 20);
    EXPECT_FALSE(receiver.start());
    EXPECT_EQ(disabled->released_handles, (std::vector<uint64_t> { 42 }));
}

TEST(PcieReceiver, GetNextFrameTimesOutWhenNothingCompletes)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    ASSERT_TRUE(receiver.start());
    PcieFrameInfo info;
    EXPECT_FALSE(receiver.get_next_frame(10, info));
    EXPECT_FALSE(receiver.frames_ready());
}

TEST(PcieReceiver, CloseWakesAParkedGetNextFrame)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    PcieReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    ASSERT_TRUE(receiver.start());

    std::atomic<bool> got_frame { true };
    std::chrono::steady_clock::duration waited {};
    std::thread waiter([&] {
        PcieFrameInfo info;
        const auto started = std::chrono::steady_clock::now();
        got_frame = receiver.get_next_frame(5000, info);
        waited = std::chrono::steady_clock::now() - started;
    });
    // Let the waiter park on the condition variable, then close underneath it.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    receiver.close();
    waiter.join();

    EXPECT_FALSE(got_frame);
    EXPECT_LT(waited, std::chrono::milliseconds(2000)) << "close() must wake the waiter, "
                                                          "not leave it to the 5 s timeout";
}

// ---------------------------------------------------------------------------
// PcieReceiver frame accounting in blocking_monitor().
//
// Finding the written slot from its metadata, dropped-frame counting, and extension of the
// 16-bit wire frame number are the receiver's only real logic. Two seams make this testable with no endpoint and no
// CUDA context: the fake device access for the completion signal, and read_slot_metadata()
// for what the endpoint "wrote".
// ---------------------------------------------------------------------------

namespace {

/// Models what the endpoint leaves in each slot's metadata block: the monitor discovers
/// the written slot by scanning, so the test decides which slot holds which frame.
class ScriptedReceiver : public PcieReceiver {
public:
    /// The slots are scripted, not memory, so close()'s drain and write watch (which need
    /// a ring to watch, and would otherwise cost a wait per test) are off.
    template <typename... Args>
    explicit ScriptedReceiver(Args&&... args)
        : PcieReceiver(std::forward<Args>(args)...)
    {
        set_teardown_timing(0, 0);
    }

    std::vector<uint32_t> slots_read;
    /// Runs on the monitor thread inside read_slot_metadata(), before the block is built.
    std::function<void(uint32_t)> on_read;

    /// "The endpoint wrote frame `frame_number` into `slot`."
    void write_slot(uint32_t slot, uint16_t frame_number)
    {
        std::lock_guard<std::mutex> lock(slots_mutex_);
        slot_frames_[slot] = frame_number;
    }

protected:
    /// The slots are scripted, not memory: never let a context left current by another test
    /// build a kernel over them.
    std::unique_ptr<MetadataScanner> make_metadata_scanner() override { return nullptr; }

    void clear_metadata_blocks() override
    {
        std::lock_guard<std::mutex> lock(slots_mutex_);
        slot_frames_.clear();
    }

    void read_slot_metadata(uint32_t slot, uint8_t* block) override
    {
        slots_read.push_back(slot);
        if (on_read) {
            on_read(slot);
        }
        std::memset(block, 0, RX_METADATA_BYTES);
        std::optional<uint16_t> frame_number;
        {
            std::lock_guard<std::mutex> lock(slots_mutex_);
            auto it = slot_frames_.find(slot);
            if (it != slot_frames_.end()) {
                frame_number = it->second;
            }
        }
        if (!frame_number) {
            return; // untouched slot: the block stays all-zero and does not parse
        }
        // Build the block the endpoint would have written; the receiver decodes it through
        // the real parser so the test exercises that too.
        block[0x22] = static_cast<uint8_t>(*frame_number >> 8);
        block[0x23] = static_cast<uint8_t>(*frame_number & 0xFF);
        block[0x1F] = 0x40; // non-zero valid_bytes
    }

private:
    std::mutex slots_mutex_;
    std::map<uint32_t, uint16_t> slot_frames_;
};

/// One completion batch: the slots the endpoint wrote (slot, frame_number), then that many
/// interrupts.
using Batch = std::vector<std::pair<uint32_t, uint16_t>>;

/// Ends the monitor on every exit path. A fatal ASSERT_* returns from the test body before
/// its explicit close()/join(), and a joinable std::thread terminates the process in its
/// destructor. close() is idempotent, so the explicit calls that follow stay as they are.
class MonitorJoiner {
public:
    MonitorJoiner(PcieReceiver& receiver, std::thread& monitor)
        : receiver_(receiver)
        , monitor_(monitor)
    {
    }
    ~MonitorJoiner()
    {
        receiver_.close();
        if (monitor_.joinable()) {
            monitor_.join();
        }
    }

private:
    PcieReceiver& receiver_;
    std::thread& monitor_;
};

/// Drive batches through the monitor and collect what came out.
std::vector<PcieFrameInfo> run_monitor(ScriptedReceiver& receiver,
    FakePcieDeviceAccess& access, const std::vector<Batch>& batches)
{
    std::vector<PcieFrameInfo> received;
    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    for (const Batch& batch : batches) {
        for (const auto& [slot, frame_number] : batch) {
            receiver.write_slot(slot, frame_number);
        }
        access.complete(static_cast<uint32_t>(batch.size()));
        PcieFrameInfo info;
        if (receiver.get_next_frame(1000, info)) {
            received.push_back(info);
        }
    }
    receiver.close();
    monitor.join();
    return received;
}

} // namespace

TEST(PcieReceiver, StopKeepsTheMappingAndCloseWaitsForTheMonitor)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0x1000, 1 << 20);
    ASSERT_TRUE(receiver.start());

    // The monitor reports when it is inside read_slot_metadata() and then lingers there, so
    // close() below provably races a frame that is still being decoded out of the mapping
    // close() releases.
    std::mutex mutex;
    std::condition_variable reading_cv;
    bool reading = false;
    std::atomic<bool> released_during_read { false };
    receiver.on_read = [&](uint32_t) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            reading = true;
        }
        reading_cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        released_during_read = !access->released_handles.empty();
    };
    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    MonitorJoiner joiner(receiver, monitor);
    receiver.write_slot(0, 1);
    access->complete(1);
    {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(reading_cv.wait_for(lock, std::chrono::seconds(2), [&] { return reading; }));
    }

    // stop(): no longer running, mapping still held.
    receiver.stop();
    EXPECT_FALSE(receiver.running());
    EXPECT_TRUE(access->released_handles.empty());

    // close(): returns only after the monitor has left blocking_monitor(), then releases.
    receiver.close();
    EXPECT_EQ(access->released_handles, (std::vector<uint64_t> { 42 }));
    monitor.join();
    EXPECT_FALSE(released_during_read) << "the mapping was released while the monitor was "
                                          "still reading slot metadata from it";
    ASSERT_FALSE(receiver.slots_read.empty());
    EXPECT_EQ(receiver.slots_read.front(), 0u);
}

TEST(PcieReceiverAccounting, ReportsTheSlotTheEndpointWroteAndWrapsTheRing)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 3), 0x10000, 1 << 20);
    ASSERT_TRUE(receiver.start());

    // Ring of 3, endpoint pointer starting at 0: it fills 0,1,2 and wraps to 0. Each
    // completion reports the slot whose metadata block is new.
    auto received = run_monitor(receiver, *access,
        { { { 0, 10 } }, { { 1, 11 } }, { { 2, 12 } }, { { 0, 13 } } });
    ASSERT_EQ(received.size(), 4u);
    EXPECT_EQ(received[0].page_number, 0u);
    EXPECT_EQ(received[1].page_number, 1u);
    EXPECT_EQ(received[2].page_number, 2u);
    EXPECT_EQ(received[3].page_number, 0u);

    // Page addresses follow the layout, and the metadata block sits inside the page.
    EXPECT_EQ(received[1].frame_memory, 0x10000u + 512u);
    EXPECT_EQ(received[1].metadata_memory, 0x10000u + 512u + 384u);
    EXPECT_EQ(received[2].frame_memory, 0x10000u + 2u * 512u);

    // Frame numbers, counters and the metadata block all published.
    EXPECT_EQ(received[0].frame_number, 10u);
    EXPECT_EQ(received[3].frame_number, 13u);
    EXPECT_EQ(received[3].frames, 4u);
    EXPECT_EQ(received[3].dropped, 0u);
    EXPECT_EQ(received[3].bytes_written, 0x40u);
    EXPECT_EQ(received[3].raw_metadata[0x23], 13u);
    EXPECT_NE(received[3].received_s, 0u);
}

TEST(PcieReceiverAccounting, FindsTheSlotRegardlessOfTheEndpointsStartingPointer)
{
    // The endpoint's write pointer survives re-programming: on hardware a run after a
    // 30-frame player run started writing at slot 3 while a pointer-tracking receiver read
    // slot 0 and reported empty frames. The scan must follow the data, not a counter.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 4), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());

    auto received = run_monitor(receiver, *access,
        { { { 3, 100 } }, { { 0, 101 } }, { { 1, 102 } }, { { 2, 103 } }, { { 3, 104 } } });
    ASSERT_EQ(received.size(), 5u);
    EXPECT_EQ(received[0].page_number, 3u);
    EXPECT_EQ(received[1].page_number, 0u);
    EXPECT_EQ(received[2].page_number, 1u);
    EXPECT_EQ(received[3].page_number, 2u);
    EXPECT_EQ(received[4].page_number, 3u); // same slot as frame 100, new frame number
    EXPECT_EQ(received[4].frame_number, 104u);
    EXPECT_EQ(received[4].dropped, 0u);
}

TEST(PcieReceiverAccounting, StaleBlocksFromAPreviousRunAreIgnored)
{
    // A slot whose block was already delivered is not reported again on a later interrupt
    // unless the endpoint rewrote it with a newer frame.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());

    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    MonitorJoiner joiner(receiver, monitor);
    PcieFrameInfo info;
    receiver.write_slot(0, 5);
    access->complete(1);
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.page_number, 0u);
    // Interrupt with nothing new written: no frame is delivered.
    access->complete(1);
    EXPECT_FALSE(receiver.get_next_frame(300, info));
    // The endpoint writes slot 1: delivered.
    receiver.write_slot(1, 6);
    access->complete(1);
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_EQ(info.frame_number, 6u);
    receiver.close();
    monitor.join();
}

TEST(PcieReceiverAccounting, ResynchronizesWhenTheFrameCounterRestarts)
{
    // On hardware a windowed IMX258 run delivered one frame and then reported completions
    // with "no new complete metadata block" indefinitely: every completed frame parsed fine
    // but was rejected as older than the last delivered number. Whatever put that number
    // ahead (a counter restart, or a first pick from a block that was not this run's), the
    // receiver must not stay wedged behind it. After RESYNC_AFTER_MISSES such completions it
    // drops the reference and takes the newest frame present; blocks already delivered stay
    // delivered.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());

    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    MonitorJoiner joiner(receiver, monitor);
    PcieFrameInfo info;
    receiver.write_slot(0, 30000);
    access->complete(1);
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 30000u);
    EXPECT_EQ(receiver.resyncs(), 0u);

    // The endpoint now writes frame 5 into slot 1: 29995 behind 30000 in 16-bit arithmetic (a
    // distance >= 0x8000, i.e. older), so it is rejected --
    // until the miss streak reaches the resync threshold, at which point it is delivered
    // from the same completion.
    receiver.write_slot(1, 5);
    unsigned completions = 0;
    bool delivered = false;
    for (; completions < 12 && !delivered; completions++) {
        access->complete(1);
        delivered = receiver.get_next_frame(400, info);
    }
    ASSERT_TRUE(delivered) << "never resynchronized";
    EXPECT_EQ(receiver.resyncs(), 1u);
    EXPECT_GE(completions, 8u) << "resynchronized too eagerly";
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_EQ(info.frame_number, 5u) << "the extended counter restarts from the wire value";

    // Slot 0 still holds the already-delivered frame 30000: not handed out again, even
    // though the reference was dropped.
    access->complete(1);
    EXPECT_FALSE(receiver.get_next_frame(300, info));
    // Normal progress resumes from the new reference.
    receiver.write_slot(0, 6);
    access->complete(1);
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 6u);
    EXPECT_EQ(receiver.resyncs(), 1u);
    receiver.close();
    monitor.join();
}

TEST(PcieReceiverAccounting, CountsDroppedFramesFromABatchedCompletion)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 4), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());

    // One frame, then three at once, then one: the batch of three reports its newest frame
    // (slot 3, frame 4) and two dropped frames; the next frame lands in slot 0.
    auto received = run_monitor(receiver, *access,
        { { { 0, 1 } }, { { 1, 2 }, { 2, 3 }, { 3, 4 } }, { { 0, 5 } } });
    ASSERT_EQ(received.size(), 3u);
    EXPECT_EQ(received[0].page_number, 0u);
    EXPECT_EQ(received[0].dropped, 0u);
    EXPECT_EQ(received[1].page_number, 3u);
    EXPECT_EQ(received[1].frame_number, 4u);
    EXPECT_EQ(received[1].dropped, 2u);
    EXPECT_EQ(received[1].frames, 4u);
    EXPECT_EQ(received[2].page_number, 0u);
    EXPECT_EQ(received[2].dropped, 2u);
    EXPECT_EQ(received[2].frames, 5u);
}

TEST(PcieReceiverAccounting, ExtendsTheFrameNumberAcrossWraparound)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());

    auto received = run_monitor(receiver, *access,
        { { { 0, 0xFFFE } }, { { 1, 0xFFFF } }, { { 0, 0x0000 } }, { { 1, 0x0001 } } });
    ASSERT_EQ(received.size(), 4u);
    EXPECT_EQ(received[0].frame_number, 0xFFFEu);
    EXPECT_EQ(received[1].frame_number, 0xFFFFu);
    EXPECT_EQ(received[2].frame_number, 0x10000u);
    EXPECT_EQ(received[3].frame_number, 0x10001u);
}

TEST(PcieReceiverAccounting, FrameReadyCallbackFiresPerFrame)
{
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    std::atomic<unsigned> callbacks { 0 };
    receiver.set_frame_ready([&] { callbacks++; });
    ASSERT_TRUE(receiver.start());
    auto received = run_monitor(receiver, *access, { { { 0, 1 } }, { { 1, 2 } }, { { 0, 3 } } });
    EXPECT_EQ(received.size(), 3u);
    EXPECT_EQ(callbacks.load(), 3u);
}

TEST(PcieReceiverAccounting, AFrameNotCollectedBeforeTheNextCountsAsDropped)
{
    // pending_ holds one frame. When the consumer has not collected it by the time the next
    // completion is processed, the newer frame replaces it and the evicted one is counted
    // as dropped, the same as a frame skipped inside a batched completion.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    std::atomic<unsigned> queued { 0 };
    receiver.set_frame_ready([&queued] { queued++; });
    ASSERT_TRUE(receiver.start());

    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    MonitorJoiner joiner(receiver, monitor);
    receiver.write_slot(0, 1);
    access->complete(1);
    for (int i = 0; i < 200 && queued.load() < 1; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(queued.load(), 1u) << "first frame never queued";
    receiver.write_slot(1, 2);
    access->complete(1);
    for (int i = 0; i < 200 && queued.load() < 2; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(queued.load(), 2u) << "second frame never queued";

    PcieFrameInfo info;
    ASSERT_TRUE(receiver.get_next_frame(1000, info));
    EXPECT_EQ(info.frame_number, 2u) << "the newer frame is what the consumer gets";
    EXPECT_EQ(info.page_number, 1u);
    EXPECT_EQ(info.dropped, 1u) << "the evicted frame 1";
    EXPECT_FALSE(receiver.get_next_frame(200, info)) << "frame 1 is gone, not queued behind";
    receiver.close();
    monitor.join();
}

TEST(PcieReceiver, AFailedBaselineWaitFailsStart)
{
    // TIMEOUT just means no completion yet; FAILED is the MSIX_WAIT ioctl itself failing,
    // which every later wait would hit too. start() reports it rather than deferring it to
    // the monitor.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    access->wait_frame_status = PcieStatus::FAILED;
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    EXPECT_FALSE(receiver.start());
    EXPECT_FALSE(receiver.running());
    EXPECT_FALSE(access->released_handles.empty()) << "the mapping made before the wait is released";
}

TEST(PcieReceiver, MonitorExitOnWaitFailureStopsTheReceiver)
{
    // A hard wait_frame() failure mid-run ends the monitor. No frame can arrive after that,
    // so the receiver reports itself stopped and a consumer blocked in get_next_frame()
    // returns at once instead of running out its timeout.
    auto access = std::make_shared<FakePcieDeviceAccess>();
    ScriptedReceiver receiver(access, ring_config(0, 2), 0, 1 << 20);
    ASSERT_TRUE(receiver.start());
    EXPECT_TRUE(receiver.running());

    access->wait_frame_status = PcieStatus::FAILED;
    std::thread monitor([&receiver] { receiver.blocking_monitor(); });
    monitor.join(); // the very first wait fails, so this returns immediately
    EXPECT_FALSE(receiver.running()) << "no frame can arrive once the monitor has left";

    const auto t0 = std::chrono::steady_clock::now();
    PcieFrameInfo info;
    EXPECT_FALSE(receiver.get_next_frame(5000, info));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(1))
        << "returns on the stopped state, not on the timeout";
    receiver.close();
}

// ---------------------------------------------------------------------------
// peer_ip -> /dev/hololink_pcieN (what PcieReceiverV1::start() resolves before opening)
// ---------------------------------------------------------------------------

TEST(PcieDeviceAccess, DeviceNodeFromMetadataNamesTheProblem)
{
    EnumerationMetadata metadata;
    metadata["serial_number"] = std::string("pcie-0000:06:00.0");
    metadata["sensor"] = int64_t { 0 };
    try {
        device_node_from_metadata(metadata);
        FAIL() << "missing peer_ip must be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("peer_ip"), std::string::npos) << e.what();
    }
    // A literal node is accepted as a convenience spelling and needs no sysfs.
    metadata["peer_ip"] = std::string("/dev/hololink_pcie0");
    EXPECT_EQ(device_node_from_metadata(metadata), "/dev/hololink_pcie0");

    // The channel key proper is the BDF; one nothing is bound to is rejected naming it.
    metadata["peer_ip"] = std::string("ffff:ff:1f.7");
    try {
        device_node_from_metadata(metadata);
        FAIL() << "an unbound BDF must be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("ffff:ff:1f.7"), std::string::npos) << e.what();
    }
    // Neither a BDF nor a node.
    metadata["peer_ip"] = std::string("192.0.2.9");
    try {
        device_node_from_metadata(metadata);
        FAIL() << "an IPv4 peer must be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("peer_ip"), std::string::npos) << e.what();
    }
}

// ---------------------------------------------------------------------------
// PcieReceiverOp (Holoscan-coupled; only when HOLOLINK_MODULE_BUILD_OPERATORS).
// ---------------------------------------------------------------------------

#ifdef HOLOLINK_MODULE_PCIE_RECEIVER_OP_TEST

namespace {

// A graph of one PcieReceiverOp on `metadata`, compiled: the HSDK5 counterpart of composing
// an HSDK4 Application around the operator (see hololink_module_roce_receiver_op_test.cpp).
holoscan::ExecutionPlan compile_receiver_graph(const EnumerationMetadata& metadata)
{
    holoscan::Graph graph { "hololink_module_pcie_receiver_op_test" };
    auto rx = graph.op<hololink::module::operators::PcieReceiverOp>(
        "pcie_receiver", metadata, [] {}, [] {});
    rx.set_params(hololink::module::operators::PcieReceiverParams {
        .frame_context = nullptr,
        .frame_size = size_t { 640u + 2400u * 1080u },
        .sensor = int32_t { 0 },
        .pages = uint32_t { 3 },
        .frame_limit = 1,
    });
    graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

    holoscan::CompileOptions options;
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement {
        .operator_path = "pcie_receiver",
        .output_port = "tensor",
        .device = holoscan::DeviceId { 0 },
    });
    auto plan = holoscan::compile(graph, std::move(options));
    if (!plan.ok()) {
        std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << std::endl;
    }
    return plan;
}

} // namespace

TEST(PcieReceiverOp, ConstructsAndComposes)
{
    const auto plan = compile_receiver_graph(EnumerationMetadata {});
    EXPECT_TRUE(plan.ok()) << "Graph compilation failed";
}

TEST(PcieReceiverOp, MetadataWithoutPeerIpIsRejectedNamingTheKey)
{
    // start() checks peer_ip before any service lookup, so a record without it fails the
    // run naming the key: the session ends kFailed with the exception's text among its
    // diagnostics.
    EnumerationMetadata without_peer;
    without_peer["serial_number"] = std::string("pcie-0000:06:00.0");
    without_peer["sensor"] = int64_t { 0 };
    const auto plan = compile_receiver_graph(without_peer);
    ASSERT_TRUE(plan.ok()) << "Graph compilation failed";

    auto session = holoscan::run_async(plan);
    EXPECT_TRUE(session.wait_for(std::chrono::seconds(10))) << "the run did not end by itself";
    session.request_stop();
    session.wait();
    EXPECT_EQ(session.termination(), holoscan::RunTermination::kFailed);
    std::string diagnostics;
    for (const auto& diagnostic : session.diagnostics()) {
        diagnostics += holoscan::format_diagnostic(diagnostic, plan.graph());
        diagnostics += '\n';
    }
    EXPECT_NE(diagnostics.find("peer_ip"), std::string::npos) << diagnostics;
}

#endif // HOLOLINK_MODULE_PCIE_RECEIVER_OP_TEST
