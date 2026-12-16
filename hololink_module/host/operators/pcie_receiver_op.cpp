/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// PcieReceiverOp: PCIe receiver operator on the module BaseReceiverOp, the shape of
// roce_receiver_op.cpp: V1 services from the enumeration metadata, notification-driven
// compute, RAII stop. Both halves of the data path are services of the board's module, reached
// through get_service -- PcieReceiverInterfaceV1 (the ring, the dma-buf mapping, the MSI-X
// completion wait) and PcieDataChannelInterfaceV1 (the endpoint's registers: attach_receiver /
// detach_receiver, like the RoCE channel). This operator owns the frame buffer, the monitor
// thread and the Holoscan plumbing, and nothing PCIe-specific below the service interfaces.

#include "hololink/module/operators/pcie_receiver_op.hpp"
#include "hololink/module/operators/base_receiver_op.inl"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h> // getpagesize

#include <cuda.h>

#include <fmt/format.h>

#include "hololink/module/adapter.hpp" // Adapter::get_adapter / get_module
#include "hololink/module/core_pcie/pcie_data_channel.hpp"
#include "hololink/module/core_pcie/pcie_receiver.hpp"
#include "hololink/module/cuda_unique.hpp" // HOLOLINK_MODULE_CUDA_CHECK
#include "hololink/module/logging.hpp" // HSB_LOG_INFO
#include "hololink/module/module.hpp"
#include "hololink/module/page_size.hpp" // PAGE_SIZE, round_up
#include "hololink/module/receiver_memory_descriptor.hpp"
#include "hololink/module/status.h"

namespace hololink::module::operators {

namespace {
    /// Frame buffers of rings PcieReceiverInterfaceV1::close() held: kept until the process
    /// exits, like the mappings over them (see PcieReceiverInterfaceV1::held).
    void keep_held_frame_buffer(std::shared_ptr<hololink::module::ReceiverMemoryDescriptor> buffer)
    {
        static std::mutex mutex;
        static std::vector<std::shared_ptr<hololink::module::ReceiverMemoryDescriptor>> held;
        std::lock_guard<std::mutex> lock(mutex);
        held.push_back(std::move(buffer));
    }

    // TEMPORARY WORKAROUND, to be removed once the endpoint design makes the disarm safe at
    // any time. Clearing a sensor's DP_PKT_VIP_MASK bit while that sensor's last packets are
    // still moving through the design has broken the endpoint's PCIe link (Bad TLPs, then a
    // completion timeout and DPC containment; observed on the MitySOM-A5E image 0x2611 when
    // the clear came about a millisecond behind the camera's standby). Waiting between the
    // device stop and the disarm avoids it: 50 ms was the value tested, at 60 fps. This is
    // three frame periods at 30 fps; a slower sensor gets fewer.
    constexpr std::chrono::milliseconds DEVICE_STOP_TO_DISARM_SETTLE { 100 };
} // namespace

namespace {

    constexpr const char* PEER_IP_KEY = "peer_ip";
    constexpr const char* SENSOR_KEY = "sensor";

    using hololink::module::core_pcie::PCIE_RX_METADATA_BYTES;
    using hololink::module::core_pcie::PcieDataChannelInterfaceV1;
    using hololink::module::core_pcie::PcieReceiverFrameInfoV1;
    using hololink::module::core_pcie::PcieReceiverInterfaceV1;

} // namespace

void PcieReceiverOp::start_receiver()
{
    const auto& p = this->params();

    // peer_ip comes first: without it nothing else here can be reached, and the error
    // should name the missing key rather than a downstream symptom. Resolving it to a
    // device node (and finding nothing bound to the BDF) is the receiver service's job.
    if (!metadata_.contains(PEER_IP_KEY)
        || metadata_.get<std::string>(PEER_IP_KEY, std::string {}).empty()) {
        throw std::runtime_error(fmt::format(
            "PcieReceiverOp: enumeration metadata has no '{}' key; on the PCIe transport it "
            "carries the endpoint's PCI address (DDDD:BB:DD.F) and is required to open the "
            "endpoint",
            PEER_IP_KEY));
    }

    // Sensor index: explicit parameter, else the supplement's per-sensor stamping.
    uint32_t sensor = 0;
    if (p.sensor >= 0) {
        sensor = static_cast<uint32_t>(p.sensor);
    } else if (metadata_.contains(SENSOR_KEY)) {
        const int64_t value = metadata_.get<int64_t>(SENSOR_KEY);
        if (value < 0) {
            throw std::runtime_error(fmt::format(
                "PcieReceiverOp: metadata '{}' = {} is not a valid sensor index", SENSOR_KEY, value));
        }
        sensor = static_cast<uint32_t>(value);
    } else {
        throw std::runtime_error(fmt::format(
            "PcieReceiverOp: 'sensor' parameter is -1 and the metadata has no '{}' key; run "
            "Adapter::use_sensor(metadata, n) or pass the sensor explicitly",
            SENSOR_KEY));
    }

    // Ring layout, laid out as RoceReceiverOp lays out its pages: the frame, then the
    // endpoint's 128-byte metadata block at the next 128-byte boundary, is one page; the
    // endpoint cycles through `pages` of them. The frame size is the CSI converter's length;
    // what the bytes hold is not this operator's concern. The receiver validates the rest
    // (page count, 32-bit frame size, alignment) in start().
    const size_t frame_size = p.frame_size;
    if (frame_size == 0) {
        throw std::runtime_error("PcieReceiverOp: frame_size must be positive (pass the CSI "
                                 "converter's length)");
    }
    const size_t metadata_address = hololink::module::round_up(frame_size, hololink::module::PAGE_SIZE);
    const size_t page_size = metadata_address
        + hololink::module::round_up(PCIE_RX_METADATA_BYTES, hololink::module::PAGE_SIZE);
    const uint32_t pages = p.pages;
    const size_t buffer_size = hololink::module::round_up(page_size * pages, getpagesize());

    // Resolve the supplement module that handled this metadata's enumeration, then the V1
    // services it published:
    //   - PcieDataChannelInterfaceV1 (per (serial, data_channel)): programs the endpoint's
    //     PCIE_DP block and MSI-X entry for the receiver and arms / disarms this sensor.
    //     Metadata-form get_service caches it and runs its configure(metadata), which also
    //     configures the DataChannelInterfaceV1 anchor and the per-board Hololink.
    //   - PcieReceiverInterfaceV1 (same key): the ring, the dma-buf mapping and the MSI-X
    //     completion wait; also the PcieReceiverAttachmentV1 the channel programs from.
    //     Fetched after the channel, which its configure() requires (as on RoCE).
    //   - FrameMetadataInterfaceV1 (per-module singleton): decodes the HSB EOF layout the
    //     endpoint writes; optional because a carrier module without one just falls back to
    //     the receiver's own parser.
    auto& adapter = hololink::module::Adapter::get_adapter();
    auto module = adapter.get_module(metadata_);
    channel_ = PcieDataChannelInterfaceV1::get_service(metadata_);
    receiver_ = PcieReceiverInterfaceV1::get_service(metadata_);
    frame_metadata_ = hololink::module::FrameMetadataInterfaceV1::get_service(module, true);
    if (channel_->sensor() != sensor) {
        throw std::runtime_error(fmt::format(
            "PcieReceiverOp: 'sensor' = {} but the metadata's data channel is sensor {} "
            "(vector {}); select the sensor with Adapter::use_sensor(metadata, {}) instead of "
            "overriding it here",
            sensor, channel_->sensor(), channel_->vector(), sensor));
    }
    if (receiver_->sensor() != sensor) {
        throw std::runtime_error(fmt::format(
            "PcieReceiverOp: 'sensor' = {} but the metadata's receiver is sensor {}; select the "
            "sensor with Adapter::use_sensor(metadata, {}) instead of overriding it here",
            sensor, receiver_->sensor(), sensor));
    }

    HSB_LOG_INFO("PcieReceiverOp: {} sensor {} frame_size={:#x} page_size={:#x} pages={} "
                 "buffer_size={:#x}",
        receiver_->description(), sensor, frame_size, page_size, pages, buffer_size);

    // Where the ring lives depends on whether frame_context's GPU can hand its memory to the
    // endpoint. A discrete GPU that reports CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED gets a
    // device allocation the receiver exports -- Placement::Device, because the descriptor's
    // automatic cuMemHostAlloc choice on an integrated GPU cannot be exported; if the export
    // is refused anyway, start() is retried as below. An integrated GPU (Thor reports 0, Orin
    // reports 1, neither exports) has the receiver allocate coherent host memory through the
    // driver and map it into the GPU. The base copies each frame out
    // of the ring into a pool tensor on either path.
    HOLOLINK_MODULE_CUDA_CHECK(cuCtxSetCurrent(p.frame_context));
    CUdevice cu_device = 0;
    HOLOLINK_MODULE_CUDA_CHECK(cuCtxGetDevice(&cu_device));
    int dmabuf_attribute = 0;
    int integrated = 0;
    HOLOLINK_MODULE_CUDA_CHECK(cuDeviceGetAttribute(
        &dmabuf_attribute, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cu_device));
    HOLOLINK_MODULE_CUDA_CHECK(
        cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, cu_device));
    // The attribute alone is not trusted: an integrated GPU can report 1 (Orin) yet fail
    // cuMemGetHandleForAddressRange with CUDA_ERROR_INVALID_VALUE, and Thor reports 0. No
    // integrated GPU is known to export, and its host memory is already GPU-visible, so
    // it takes the endpoint-allocated ring.
    int dmabuf_supported = dmabuf_attribute && !integrated;
    char device_name[128] = {};
    HOLOLINK_MODULE_CUDA_CHECK(cuDeviceGetName(device_name, sizeof(device_name), cu_device));
    uint64_t buffer = 0;
    if (dmabuf_supported) {
        frame_buffer_ = std::make_shared<hololink::module::ReceiverMemoryDescriptor>(
            p.frame_context, buffer_size,
            hololink::module::ReceiverMemoryDescriptor::Placement::Device);
        buffer = frame_buffer_->get();
    } else {
        HSB_LOG_INFO("PcieReceiverOp: {} will not dma-buf export CUDA memory "
                     "(DMA_BUF_SUPPORTED = {}, INTEGRATED = {}); the ring is coherent host "
                     "memory allocated through {} and mapped into the GPU",
            device_name, dmabuf_attribute, integrated, receiver_->description());
    }

    // Register the frame-ready callback before the monitor thread starts so no frame slips
    // through before the notification is armed. The service keeps the callback until it is
    // replaced and outlives this operator, and the callback captures `this`: every exit
    // from here on -- the failures below and stop_receiver()'s Cleanup -- clears it again, so
    // a later user of the same per-channel service cannot be called back into a destroyed
    // operator.
    receiver_->set_frame_ready([this]() { this->frame_ready(); });
    // For a failure before the channel is asked to attach: nothing is armed, so the receiver
    // is closed on the spot.
    const auto fail_start = [this](const std::string& message) {
        receiver_->set_frame_ready({});
        receiver_->close();
        throw std::runtime_error(message);
    };

    // Bring the receiver up (device node opened, mapping, completion-counter baseline, vector
    // enabled; no register writes), then hand it to the channel, which programs the endpoint
    // from it and arms. start() zeroes every page's metadata block with cuMemsetD8 and needs
    // frame_context current on this thread; bind it explicitly rather than rely on the
    // allocation above having left it current.
    HOLOLINK_MODULE_CUDA_CHECK(cuCtxSetCurrent(p.frame_context));
    hololink_module_status_t start_status = dmabuf_supported
        ? receiver_->start(buffer, buffer_size, frame_size, page_size, pages)
        : receiver_->start_endpoint_allocated(frame_size, page_size, pages);
    if (dmabuf_supported && start_status != HOLOLINK_MODULE_OK) {
        // The export can still be refused (a driver that advertises dma-buf but cannot
        // export this allocation): drop the device buffer and let the receiver allocate.
        HSB_LOG_WARN("PcieReceiverOp: receiver->start on {} sensor {} returned status {}; "
                     "retrying with a ring the endpoint's driver allocates",
            receiver_->description(), sensor, start_status);
        receiver_->close();
        frame_buffer_.reset();
        HOLOLINK_MODULE_CUDA_CHECK(cuCtxSetCurrent(p.frame_context));
        start_status = receiver_->start_endpoint_allocated(frame_size, page_size, pages);
    }
    if (start_status != HOLOLINK_MODULE_OK) {
        fail_start(fmt::format(
            "While starting PcieReceiverOp: receiver->{} on {} sensor {} returned status {}",
            frame_buffer_ ? "start" : "start_endpoint_allocated", receiver_->description(),
            sensor, start_status));
    }
    // From here the endpoint may be armed against this ring, whether or not the attach comes
    // back: a failure partway through leaves it to the channel's rollback, which can fail
    // too. So an attach that fails -- by status or by exception -- is torn down through
    // stop_receiver(), which sees attach_attempted_, disarms, unregisters the callback and
    // releases the ring only if that disarm is confirmed. It is done here, before the
    // failure leaves this function, rather than left to the caller: BaseReceiverOp::start()
    // does call stop_receiver() after a start_receiver() that throws, and that second call
    // then finds nothing left to do, but whether the ring of an armed endpoint is freed must
    // not depend on it.
    attach_attempted_ = true;
    try {
        const hololink_module_status_t attach_status
            = channel_->attach_receiver(receiver_, p.chunk_pages);
        if (attach_status != HOLOLINK_MODULE_OK) {
            throw std::runtime_error(fmt::format(
                "While starting PcieReceiverOp: channel->attach_receiver returned status {}",
                attach_status));
        }
    } catch (...) {
        try {
            stop_receiver();
        } catch (const std::exception& e) {
            HSB_LOG_ERROR("PcieReceiverOp: tearing down after a failed attach failed: {}", e.what());
        }
        throw;
    }
    configured_ = true;
    HSB_LOG_INFO("PcieReceiverOp: channel attached and armed on {} sensor {} iova={:#x}",
        receiver_->description(), sensor, receiver_->iova());

    monitor_thread_ = std::make_shared<std::thread>(
        [self = receiver_, frame_context = p.frame_context]() {
            HOLOLINK_MODULE_CUDA_CHECK(cuCtxSetCurrent(frame_context));
            self->blocking_monitor();
        });
}

void PcieReceiverOp::stop()
{
    // Stand the monitor down before the base stops the sensor and the channel: stopping the
    // sensor (device_stop) cuts the stream mid-frame, and the endpoint raises the completion
    // for that truncated transfer without ever writing its end-of-frame metadata block; the
    // disarm in detach_receiver() can do the same to a frame in flight. A monitor still
    // running would wait its settle time on that completion and log a spurious "no new
    // complete metadata block" miss. stop() touches no register and leaves the mapping in
    // place; close() in stop_receiver() still waits for the monitor to leave
    // blocking_monitor() before releasing memory.
    if (receiver_) {
        receiver_->stop();
    }
    BaseReceiverOp<PcieReceiverOp, PcieReceiverParams>::stop();
}

void PcieReceiverOp::stop_receiver()
{
    // Cleanup runs from this destructor so it executes even if other calls throw below.
    // By then the channel has been detached (the endpoint disarmed, this vector's MSI-X
    // entry re-masked); close() waits for the monitor to leave blocking_monitor() and only
    // then releases the mapping, so a completion that landed during the disarm is still
    // decoded on live memory; the join afterwards is then immediate. The mapping is released
    // before the buffer. When the channel did not confirm the disarm (detach_receiver()
    // returned an error or threw), nothing is released: the endpoint may still be armed, so
    // the receiver keeps its ring and this operator the memory behind it, whether or not
    // anything is seen writing into it at this moment.
    class Cleanup {
    public:
        explicit Cleanup(PcieReceiverOp& self)
            : self_(self)
        {
        }
        ~Cleanup()
        {
            self_.configured_ = false;
            self_.attach_attempted_ = false;
            if (self_.receiver_) {
                // Unregister the callback that captures this operator before the service
                // is let go of: it persists across the service's start() calls.
                self_.receiver_->set_frame_ready({});
                if (disarm_confirmed) {
                    self_.receiver_->close();
                } else {
                    self_.receiver_->close_keeping_ring();
                }
                if (self_.frame_buffer_ && (self_.receiver_->held() || !disarm_confirmed)) {
                    // The receiver kept its mapping (the endpoint was still writing into the
                    // ring, the ring could not be watched, or the disarm was not confirmed);
                    // the memory behind it is this operator's and has to outlive it too (see
                    // PcieReceiverInterfaceV1::held).
                    keep_held_frame_buffer(self_.frame_buffer_);
                }
            }
            if (self_.monitor_thread_ && self_.monitor_thread_->joinable()) {
                self_.monitor_thread_->join();
            }
            self_.monitor_thread_.reset();
            self_.receiver_.reset();
            self_.frame_metadata_.reset();
            self_.channel_.reset();
            self_.frame_buffer_.reset();
        }

        /// False from the moment detach_receiver() is called until it returns success.
        bool disarm_confirmed { true };

    private:
        PcieReceiverOp& self_;
    };
    Cleanup cleanup(*this);

    // Disarm before the receiver's memory goes away (same order as RoceReceiverOp). The base
    // has just stopped the device; let its last packets leave the endpoint first (see
    // DEVICE_STOP_TO_DISARM_SETTLE: a temporary workaround). An attach that was attempted
    // and failed is disarmed too: detach_receiver() disarms whether or not anything is
    // attached, and only its success says the endpoint is not armed against this ring.
    if ((configured_ || attach_attempted_) && channel_) {
        std::this_thread::sleep_for(DEVICE_STOP_TO_DISARM_SETTLE);
        cleanup.disarm_confirmed = false;
        const hololink_module_status_t status = channel_->detach_receiver();
        cleanup.disarm_confirmed = status == HOLOLINK_MODULE_OK;
        if (status != HOLOLINK_MODULE_OK) {
            throw std::runtime_error(fmt::format(
                "While stopping PcieReceiverOp: channel->detach_receiver returned status {}",
                status));
        }
    }
}

bool PcieReceiverOp::frames_ready()
{
    return receiver_ && receiver_->frames_ready();
}

std::tuple<CUdeviceptr, std::shared_ptr<hololink::Metadata>>
PcieReceiverOp::get_next_frame(double timeout_ms, CUstream /*cuda_stream*/)
{
    PcieReceiverFrameInfoV1 frame_info;
    if (!receiver_ || !receiver_->get_next_frame(static_cast<unsigned>(timeout_ms), frame_info)) {
        return {};
    }

    // The slot's metadata block is the 48-byte HSB end-of-frame block followed by zero
    // padding (the receiver delivers no frame without one), so when the module publishes a
    // FrameMetadataInterfaceV1 let it own the decode (psn, crc, timestamps included); the
    // receiver's own reading of flags / frame_number / bytes_written covers the no-service
    // case. The receiver already copied the block out, so no second device read is needed.
    hololink::module::FrameMetadataInterfaceV1::FrameMetadata v1_metadata {};
    bool decoded = false;
    if (frame_metadata_ && frame_metadata_->block_size() <= frame_info.raw_metadata.size()) {
        decoded = frame_metadata_->decode(frame_info.raw_metadata.data(),
                      frame_info.raw_metadata.size(), v1_metadata)
            == HOLOLINK_MODULE_OK;
    }
    if (!decoded) {
        v1_metadata.flags = frame_info.flags;
        v1_metadata.frame_number = static_cast<uint16_t>(frame_info.frame_number & 0xFFFFu);
        v1_metadata.bytes_written = frame_info.bytes_written;
    }

    // The fields BaseReceiverOp copies into the CaptureMetadataT it emits with the frame; the
    // block's flags and the slot address have no schema field and are left out.
    auto metadata = std::make_shared<hololink::Metadata>();
    (*metadata)["psn"] = int64_t(v1_metadata.psn);
    (*metadata)["crc"] = int64_t(v1_metadata.crc);
    // The monotonic, wraparound-extended counter rather than the 16-bit wire value.
    (*metadata)["frame_number"] = int64_t(frame_info.frame_number);
    (*metadata)["timestamp_s"] = int64_t(v1_metadata.timestamp_s);
    (*metadata)["timestamp_ns"] = int64_t(v1_metadata.timestamp_ns);
    (*metadata)["bytes_written"] = int64_t(v1_metadata.bytes_written);
    (*metadata)["metadata_s"] = int64_t(v1_metadata.metadata_s);
    (*metadata)["metadata_ns"] = int64_t(v1_metadata.metadata_ns);
    (*metadata)["received_s"] = int64_t(frame_info.received_s);
    (*metadata)["received_ns"] = int64_t(frame_info.received_ns);
    (*metadata)["page_number"] = int64_t(frame_info.page_number);
    // The receiver's own completion count and the frames it lost to the consumer, as the RoCE
    // receiver reports received_frame_number and dropped.
    (*metadata)["received_frame_number"] = int64_t(frame_info.frames);
    (*metadata)["dropped"] = int64_t(frame_info.dropped);

    return { static_cast<CUdeviceptr>(frame_info.frame_memory), metadata };
}

template class BaseReceiverOp<PcieReceiverOp, PcieReceiverParams>;

} // namespace hololink::module::operators
