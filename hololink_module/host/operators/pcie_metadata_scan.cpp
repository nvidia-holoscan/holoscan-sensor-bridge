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

#include "hololink/module/operators/pcie_metadata_scan.hpp"

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nvrtc.h>

#include <hololink/module/cuda_unique.hpp>
#include <hololink/module/logging.hpp>

namespace hololink::module::pcie {

namespace {

    /// Threads per block for the one-thread-per-slot kernel.
    constexpr unsigned int SCAN_BLOCK_THREADS = 128;

    /*
     * One thread per slot. The block is read as 16 words through volatile loads: the writer
     * is the endpoint's DMA, not this GPU, so the loads must come from the point of coherence
     * (L2 for device memory, the system bus for registered host memory) rather than L1 or the
     * read-only path. Field decoding mirrors parse_rx_metadata() with fill 0: written when any
     * byte is non-zero, parsed when the padding 0x30..0x7f is zero, then flags (be32 at 0x00),
     * valid_bytes (be64 at 0x18) and frame_number (be16 at 0x22). Two words per slot go to
     * the host: valid_bytes, then flags | frame << 32 | written << 48 | parsed << 56, so the
     * host decodes a fixed layout instead of relying on a struct matching across compilers.
     */
    const char* SCAN_SOURCE = R"(
__device__ unsigned long long bswap64(unsigned long long x)
{
    const unsigned int lo = (unsigned int)(x & 0xffffffffull);
    const unsigned int hi = (unsigned int)(x >> 32);
    return ((unsigned long long)__byte_perm(lo, 0, 0x0123) << 32) | __byte_perm(hi, 0, 0x0123);
}

extern "C" __global__ void scanMetadata(const unsigned char* ring, unsigned long long slot_stride,
    unsigned long long metadata_offset, unsigned int num_buffers, unsigned long long* out)
{
    const unsigned int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= num_buffers) {
        return;
    }
    const volatile unsigned long long* block = reinterpret_cast<const volatile unsigned long long*>(
        ring + (unsigned long long)slot * slot_stride + metadata_offset);
    unsigned long long words[16];
    unsigned long long any = 0;
    unsigned long long padding = 0;
    for (int i = 0; i < 16; i++) {
        words[i] = block[i];
        any |= words[i];
    }
    for (int i = 6; i < 16; i++) {
        padding |= words[i];
    }
    const unsigned long long written = any != 0 ? 1 : 0;
    const unsigned long long parsed = (written && padding == 0) ? 1 : 0;
    unsigned long long valid_bytes = 0;
    unsigned long long flags = 0;
    unsigned long long frame = 0;
    if (parsed) {
        flags = __byte_perm((unsigned int)(words[0] & 0xffffffffull), 0, 0x0123);
        valid_bytes = bswap64(words[3]);
        const unsigned long long b22 = (words[4] >> 16) & 0xff;
        const unsigned long long b23 = (words[4] >> 24) & 0xff;
        frame = (b22 << 8) | b23;
    }
    out[2 * slot] = valid_bytes;
    out[2 * slot + 1] = flags | (frame << 32) | (written << 48) | (parsed << 56);
}
)";

    void nvrtc_check(nvrtcResult result, const char* what)
    {
        if (result != NVRTC_SUCCESS) {
            std::stringstream buf;
            buf << what << ": NVRTC error " << result << ": " << nvrtcGetErrorString(result);
            throw std::runtime_error(buf.str());
        }
    }

    /*
     * The minimum of hololink_module/host/operators/cuda_function_launcher.cpp this module
     * needs (that file is part of the Holoscan-gated operators library, which a module cannot
     * link): compile `source` for the current context's device with NVRTC, as CUBIN so the
     * driver's PTX JIT is not involved (rejected on some drivers when the NVRTC toolchain is
     * newer), load it and look `function` up.
     */
    void compile_kernel(const char* source, const char* function, CUmodule& module, CUfunction& out)
    {
        CUdevice device = 0;
        HOLOLINK_MODULE_CUDA_CHECK(cuCtxGetDevice(&device));
        int major = 0;
        int minor = 0;
        HOLOLINK_MODULE_CUDA_CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        HOLOLINK_MODULE_CUDA_CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        const std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
        const char* options[] = {
            arch.c_str(),
            "--include-path=/usr/local/cuda/include",
            "--include-path=/usr/local/cuda/include/cccl",
        };

        nvrtcProgram program = nullptr;
        nvrtc_check(nvrtcCreateProgram(&program, source, "scan_metadata.cu", 0, nullptr, nullptr),
            "nvrtcCreateProgram");
        struct ProgramGuard {
            nvrtcProgram& program;
            ~ProgramGuard() { nvrtcDestroyProgram(&program); }
        } guard { program };
        if (nvrtcCompileProgram(program, sizeof(options) / sizeof(options[0]), options) != NVRTC_SUCCESS) {
            size_t log_size = 0;
            nvrtc_check(nvrtcGetProgramLogSize(program, &log_size), "nvrtcGetProgramLogSize");
            std::unique_ptr<char[]> log(new char[log_size + 1]);
            nvrtc_check(nvrtcGetProgramLog(program, log.get()), "nvrtcGetProgramLog");
            log[log_size] = '\0';
            throw std::runtime_error(std::string("failed to compile the metadata scan kernel: ") + log.get());
        }
        size_t cubin_size = 0;
        nvrtc_check(nvrtcGetCUBINSize(program, &cubin_size), "nvrtcGetCUBINSize");
        std::vector<char> cubin(cubin_size);
        nvrtc_check(nvrtcGetCUBIN(program, cubin.data()), "nvrtcGetCUBIN");

        HOLOLINK_MODULE_CUDA_CHECK(cuModuleLoadDataEx(&module, cubin.data(), 0, nullptr, nullptr));
        HOLOLINK_MODULE_CUDA_CHECK(cuModuleGetFunction(&out, module, function));
    }

    const char* cuda_error_name(CUresult result)
    {
        const char* name = "";
        cuGetErrorName(result, &name);
        return name;
    }

} // namespace

ScopedCudaContext::ScopedCudaContext(CUcontext context)
{
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == context) {
        return;
    }
    pushed_ = cuCtxPushCurrent(context) == CUDA_SUCCESS;
}

ScopedCudaContext::~ScopedCudaContext()
{
    if (pushed_) {
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
    }
}

MetadataScanner::MetadataScanner(const RxRingLayout& layout)
    : layout_(layout)
{
    HOLOLINK_MODULE_CUDA_CHECK(cuCtxGetCurrent(&context_));
    if (!context_) {
        throw std::runtime_error("MetadataScanner: no CUDA context is current");
    }
    try {
        compile_kernel(SCAN_SOURCE, "scanMetadata", module_, function_);
        HOLOLINK_MODULE_CUDA_CHECK(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        // Two words per slot, written by the kernel and read by the host in place.
        const size_t bytes = static_cast<size_t>(layout_.num_buffers) * 2 * sizeof(unsigned long long);
        void* host = nullptr;
        HOLOLINK_MODULE_CUDA_CHECK(cuMemHostAlloc(&host, bytes, CU_MEMHOSTALLOC_DEVICEMAP));
        host_out_ = static_cast<unsigned long long*>(host);
        HOLOLINK_MODULE_CUDA_CHECK(cuMemHostGetDevicePointer(&device_out_, host, 0));
    } catch (...) {
        release();
        throw;
    }
}

MetadataScanner::~MetadataScanner()
{
    release();
}

void MetadataScanner::release()
{
    // Everything here belongs to context_; the caller's thread may have another (or none).
    ScopedCudaContext scope(context_);
    if (host_out_) {
        cuMemFreeHost(host_out_);
        host_out_ = nullptr;
        device_out_ = 0;
    }
    if (stream_) {
        cuStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (module_) {
        cuModuleUnload(module_);
        module_ = nullptr;
        function_ = nullptr;
    }
}

bool MetadataScanner::scan(CUdeviceptr ring, SlotScan* out)
{
    ScopedCudaContext scope(context_);
    if (ring % sizeof(unsigned long long) != 0) {
        if (!warned_) {
            HSB_LOG_WARN("MetadataScanner: ring address {:#x} is not 8-byte aligned; scanning on the CPU", ring);
            warned_ = true;
        }
        return false;
    }
    unsigned long long slot_stride = layout_.slot_stride;
    unsigned long long metadata_offset = layout_.metadata_offset;
    unsigned int num_buffers = layout_.num_buffers;
    CUdeviceptr out_device = device_out_;
    void* args[] = { &ring, &slot_stride, &metadata_offset, &num_buffers, &out_device };
    const unsigned int blocks = (num_buffers + SCAN_BLOCK_THREADS - 1) / SCAN_BLOCK_THREADS;
    CUresult result = cuLaunchKernel(function_, blocks, 1, 1, SCAN_BLOCK_THREADS, 1, 1, 0, stream_, args, nullptr);
    if (result == CUDA_SUCCESS) {
        result = cuStreamSynchronize(stream_);
    }
    if (result != CUDA_SUCCESS) {
        if (!warned_) {
            HSB_LOG_WARN("MetadataScanner: the metadata scan kernel failed ({}); scanning on the CPU",
                cuda_error_name(result));
            warned_ = true;
        }
        return false;
    }
    for (uint32_t slot = 0; slot < num_buffers; slot++) {
        const unsigned long long packed = host_out_[2 * slot + 1];
        SlotScan& entry = out[slot];
        entry.valid_bytes = host_out_[2 * slot];
        entry.flags = static_cast<uint32_t>(packed & 0xffffffffull);
        entry.frame_number = static_cast<uint16_t>((packed >> 32) & 0xffffull);
        entry.written = ((packed >> 48) & 0xffull) != 0;
        entry.parsed = ((packed >> 56) & 0xffull) != 0;
    }
    return true;
}

} // namespace hololink::module::pcie
