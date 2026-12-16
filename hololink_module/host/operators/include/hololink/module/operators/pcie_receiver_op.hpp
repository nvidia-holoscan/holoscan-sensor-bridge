/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef HOLOLINK_MODULE_OPERATORS_PCIE_RECEIVER_OP_HPP
#define HOLOLINK_MODULE_OPERATORS_PCIE_RECEIVER_OP_HPP

/* PcieReceiverOp: Holoscan operator for the PCIe receive path, ported to Holoscan SDK 5.0's
 * Operator<Params> shape on the module BaseReceiverOp (base_receiver_op.hpp), like
 * RoceReceiverOp and LinuxReceiverOp. Both halves of the data path are services of the board's
 * module reached through get_service -- PcieReceiverInterfaceV1 (ring, dma-buf mapping,
 * MSI-X completion wait) and PcieDataChannelInterfaceV1 (the endpoint's registers). This
 * header is core-free and names only those service interfaces, so consumers need neither the
 * receiver's implementation headers nor the driver ABI. */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <tuple>

#include <cuda.h>

#include <holoscan/core/parameter_schema.hpp>

#include "hololink/module/operators/base_receiver_op.hpp"

#include "hololink/module/core_pcie/pcie_data_channel.hpp"
#include "hololink/module/core_pcie/pcie_receiver.hpp"
#include "hololink/module/enumeration_metadata.hpp"
#include "hololink/module/frame_metadata.hpp"

// Forward declaration so consumers of this header don't need the full
// ReceiverMemoryDescriptor definition; it is reached inside the operator's .cpp.
namespace hololink::module {
class ReceiverMemoryDescriptor;
} // namespace hololink::module

namespace hololink::module::operators {

/**
 * @brief Flat parameter aggregate for PcieReceiverOp.
 *
 * Mirrors RoceReceiverParams where the two receivers share a notion (frame_context,
 * frame_size, pages, frame_limit, frame_limit_ends_run); the rest is the PCIe ring's own.
 */
struct PcieReceiverParams {
    CUcontext frame_context { nullptr };
    /// Bytes the endpoint writes per frame: the CSI converter's length, as for RoceReceiverOp.
    size_t frame_size { 0 };
    /// Which sensor interface on the endpoint; the module derives its PCIE_DP block and MSI-X
    /// vector from it.
    /// -1 reads the metadata's `sensor` key (Adapter::use_sensor); an explicit value must
    /// match the channel the metadata resolves to.
    int32_t sensor { -1 };
    /// Pages the endpoint cycles through (the receive ring; RoceReceiverOp's `pages`).
    uint32_t pages { 4 };
    /// Data TLP size in 128-byte pages (DP_PKT_LEN, shared by every sensor on the endpoint);
    /// 1 gives maximum-size TLPs. Passed to the channel's attach_receiver.
    uint32_t chunk_pages { 1 };
    /// Complete after this many frames (compute() calls), as HSDK4's CountCondition on the
    /// receiver did; 0 or less: no limit.
    int64_t frame_limit { 0 };
    /// Once this operator and every other one that sets frame_limit_ends_run have reached their
    /// frame_limit, end the whole run; see hololink::operators::FrameLimitRunGroup.
    bool frame_limit_ends_run { false };
};

// A partial schema: HSDK5 only needs the field BaseReceiverOp::setup() sizes the tensor pool's
// slots from; the other fields stay opaque to it.
HOLOSCAN_PARAM_SCHEMA(
    PcieReceiverParams,
    holoscan::param_schema("com.nvidia.hololink.module.operators.PcieReceiverParams", 1).partial(),
    holoscan::field<&PcieReceiverParams::frame_size>("frame_size")
        .description("Size of one received frame, in bytes; the tensor pool's slot size."));

/* PCIe receiver operator built against the module's V1 surface -- the board module's
 * PcieDataChannelInterfaceV1 for the endpoint's PCIE_DP / MSI-X programming and arming,
 * FrameMetadataInterfaceV1 for the end-of-frame block -- plus the module-native
 * PcieReceiver, which owns the ring memory, the device fd and the completion wait. The same
 * split as RoceReceiverOp's RoceDataChannelInterfaceV1 + RoceReceiverInterfaceV1.
 *
 * The application supplies the enumeration metadata (constructor argument, with the sensor's
 * start / stop hooks); start_receiver() derives the device node from its `peer_ip` key -- the
 * endpoint's PCI address "DDDD:BB:DD.F", resolved through sysfs -- resolves the per-channel
 * PcieDataChannelInterfaceV1 from the metadata (whose `sensor` / `pcie_vector` name the
 * sensor interface and its MSI-X vector; the `sensor` parameter, when not -1, must agree with it),
 * and lays the ring out from `frame_size` and `pages` exactly as RoceReceiverOp does.
 *
 * Lifecycle (see BaseReceiverOp for the shared start()/stop()/compute() shape):
 *   start_receiver() — resolve services, size the ring (page_size = round_up(frame_size, 128)
 *               + the 128-byte metadata block); when frame_context's GPU can dma-buf export
 *               (CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED) allocate it there and
 *               receiver->start(buffer, size, frame_size, page_size, pages) (dma-buf import,
 *               MSI-X routing, baseline), otherwise (an integrated GPU)
 *               receiver->start_endpoint_allocated(frame_size, page_size, pages), which
 *               allocates coherent host memory through the driver and maps it into the GPU;
 *               channel->attach_receiver(receiver, chunk_pages) (program + arm), spawn the
 *               monitor thread with frame_context current. The base then runs device_start.
 *   get_next_frame() — receiver->get_next_frame; the slot's end-of-frame block is decoded
 *               through FrameMetadataInterfaceV1 when the module publishes one, else from the
 *               receiver's own reading; the base copies the slot into a pool tensor and
 *               emits it with the CaptureMetadataT built from those fields.
 *   stop()    — stands the monitor down before the base runs device_stop (a sensor stopped
 *               mid-frame raises a completion without an end-of-frame block, which a running
 *               monitor would report as a miss), then stop_receiver(): detach_receiver
 *               (disarm), receiver->close, join the monitor thread. */
class PcieReceiverOp : public BaseReceiverOp<PcieReceiverOp, PcieReceiverParams> {
public:
    using BaseReceiverOp<PcieReceiverOp, PcieReceiverParams>::BaseReceiverOp;

    void stop() override;

    void start_receiver() override;
    void stop_receiver() override;
    std::tuple<CUdeviceptr, std::shared_ptr<hololink::Metadata>> get_next_frame(
        double timeout_ms, CUstream cuda_stream) override;
    bool frames_ready() override;

private:
    // Resolved in start_receiver(), held until stop_receiver().
    std::shared_ptr<hololink::module::core_pcie::PcieDataChannelInterfaceV1> channel_;
    std::shared_ptr<hololink::module::FrameMetadataInterfaceV1> frame_metadata_;
    // The ring on the dma-buf path; on the endpoint-allocated path the receiver owns it.
    std::shared_ptr<hololink::module::ReceiverMemoryDescriptor> frame_buffer_;
    // The module's receiver service; also the attachment the channel programs from.
    std::shared_ptr<hololink::module::core_pcie::PcieReceiverInterfaceV1> receiver_;
    std::shared_ptr<std::thread> monitor_thread_;
    // True between a successful attach_receiver and stop_receiver()'s detach_receiver.
    bool configured_ { false };
    /// The channel was asked to attach in this run, successfully or not: the endpoint may
    /// be armed, so the teardown has to disarm before the ring can go.
    bool attach_attempted_ { false };
};

} // namespace hololink::module::operators

#endif // HOLOLINK_MODULE_OPERATORS_PCIE_RECEIVER_OP_HPP
