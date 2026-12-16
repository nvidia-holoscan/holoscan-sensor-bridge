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

#ifndef HOLOLINK_MODULE_PCIE_PCIE_METADATA_SCAN_HPP
#define HOLOLINK_MODULE_PCIE_PCIE_METADATA_SCAN_HPP

/**
 * @file
 * @brief Device-side scan of a PCIe receive ring's metadata blocks.
 *
 * The receiver discovers the slot the endpoint just wrote by decoding every slot's 128-byte
 * metadata block. MetadataScanner does that decode on the GPU that owns the ring, in one
 * kernel over all slots, and hands the host a 16-byte summary per slot through pinned memory:
 * no per-slot copy out of device memory, and the same kernel whether the ring is device memory
 * (dma-buf exported) or host-coherent memory registered with CUDA.
 */

#include <cstddef>
#include <cstdint>

#include <cuda.h>

#include "pcie_rx_layout.hpp"

namespace hololink::module::pcie {

/**
 * @brief What the scan reports for one slot: parse_rx_metadata() of its block with fill 0.
 */
struct SlotScan {
    uint64_t valid_bytes { 0 }; ///< be64 at 0x18; 0 unless `parsed`
    uint32_t flags { 0 }; ///< be32 at 0x00; 0 unless `parsed`
    uint16_t frame_number { 0 }; ///< be16 at 0x22; 0 unless `parsed`
    bool written { false }; ///< any byte of the block is non-zero
    bool parsed { false }; ///< written and bytes 0x30..0x7f are zero: an HSB metadata block
};

/**
 * @brief Makes `context` current on the calling thread for the scope, unless it already is.
 *
 * Pushes and pops, so it works from a thread that has no context (a monitor thread) and
 * restores whatever that thread had.
 */
class ScopedCudaContext {
public:
    explicit ScopedCudaContext(CUcontext context);
    ~ScopedCudaContext();
    ScopedCudaContext(const ScopedCudaContext&) = delete;
    ScopedCudaContext& operator=(const ScopedCudaContext&) = delete;

private:
    bool pushed_ { false };
};

/**
 * @brief Scans every metadata block of one ring on the GPU.
 *
 * Built for the CUDA context current on the constructing thread, which must be the context the
 * ring belongs to; the kernel is compiled for that context's device at construction. scan() may
 * be called from any thread. Destroy it before the ring memory goes away.
 */
class MetadataScanner {
public:
    /**
     * @param layout The ring: slot count, stride and metadata offset.
     * @throws std::runtime_error when no CUDA context is current or the kernel cannot be
     *      compiled, loaded or given its stream and output memory.
     */
    explicit MetadataScanner(const RxRingLayout& layout);
    ~MetadataScanner();

    MetadataScanner(const MetadataScanner&) = delete;
    MetadataScanner& operator=(const MetadataScanner&) = delete;

    /**
     * @brief Decode every slot's metadata block.
     * @param ring Device address of slot 0; 8-byte aligned.
     * @param out Receives one entry per slot, `num_buffers()` of them.
     * @return True when `out` is valid; false when the launch or its completion failed (the
     *      first failure is logged), in which case `out` is untouched.
     */
    bool scan(CUdeviceptr ring, SlotScan* out);

    /// The context the scanner was built in and runs in.
    CUcontext context() const { return context_; }
    /// Entries scan() writes.
    uint32_t num_buffers() const { return layout_.num_buffers; }

private:
    void release();

    RxRingLayout layout_;
    CUcontext context_ { nullptr };
    CUmodule module_ { nullptr };
    CUfunction function_ { nullptr };
    CUstream stream_ { nullptr };
    unsigned long long* host_out_ { nullptr }; ///< pinned, device-mapped: 2 words per slot
    CUdeviceptr device_out_ { 0 }; ///< the kernel's view of host_out_
    bool warned_ { false };
};

} // namespace hololink::module::pcie

#endif // HOLOLINK_MODULE_PCIE_PCIE_METADATA_SCAN_HPP
