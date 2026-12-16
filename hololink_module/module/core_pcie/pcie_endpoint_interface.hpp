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

#ifndef HOLOLINK_MODULE_CORE_PCIE_PCIE_ENDPOINT_INTERFACE_HPP
#define HOLOLINK_MODULE_CORE_PCIE_PCIE_ENDPOINT_INTERFACE_HPP

/**
 * @file
 * @brief Abstract BAR0 register access to a Hololink PCIe endpoint.
 *
 * This is the seam between the address policy / ECB bridge and whatever actually
 * carries a 32-bit BAR0 access: the kernel driver (PcieEndpoint, next phase) or the
 * in-memory LoopbackPcieEndpoint used by the tests. It is the BAR-only subset of the
 * PCIEPeripheral surface in hsb_pcie/driver/src/hsb_pcie/msix_pcie.hpp -- DMA, dma-buf
 * and MSI-X are deliberately absent; the module-native receiver owns those on its own fd.
 */

#include <cstddef>
#include <cstdint>
#include <string>

namespace hololink::module::core_pcie {

/// 128-bit board UUID as programmed into HSB_UUID_0..3.
inline constexpr size_t UUID_BYTES = 16;

/// PcieIdentity::flags bits.
inline constexpr uint32_t IDENTITY_VERSION_VALID = 1u << 0;
inline constexpr uint32_t IDENTITY_MAGIC_VALID = 1u << 1;
inline constexpr uint32_t IDENTITY_UUID_VALID = 1u << 2;

/**
 * @brief What the endpoint reports about itself.
 *
 * Mirrors the driver's hl_pcie_identity_info (IDENTITY ioctl) plus the fields the
 * enumerator derives from sysfs, so a PcieHololink can re-identify a board after SYS_RST
 * and compare against the enumeration metadata.
 */
struct PcieIdentity {
    uint32_t hsb_version { 0 }; ///< HSB_VER (BAR0 0x80)
    uint32_t hsb_date { 0 }; ///< HSB_DATE (BAR0 0x84)
    uint32_t hsb_status { 0 }; ///< HSB_STAT (BAR0 0x88), the "HLPC" magic on bring-up bitfiles
    uint8_t uuid[UUID_BYTES] { 0 }; ///< HSB_UUID_3..0, byte order per msix_pcie.hpp UUID_REGS
    uint32_t flags { 0 }; ///< IDENTITY_*_VALID bits
    std::string bdf; ///< "DDDD:BB:DD.F"
    uint16_t requester_id { 0 }; ///< (bus << 8) | devfn, as the driver reports it
    uint32_t minor { 0 }; ///< N in /dev/hololink_pcieN
    uint32_t num_msix_vectors { 0 }; ///< allocated by the kernel
    /// Advertised by the function; 0 when the driver predates the field. Fewer allocated
    /// than advertised is an under-allocated host (see PcieHololink::check_msix_allocation).
    uint32_t num_msix_vectors_advertised { 0 };
    uint32_t bar0_len { 0 };
};

/**
 * @brief 32-bit register access to BAR0 of one endpoint.
 *
 * BAR0 is BAR0_LEN bytes; offsets must be 4-byte aligned and inside the window.
 * Implementations return Status::INVALID_ADDRESS for anything else and never touch
 * hardware for it -- the address policy relies on that to turn an out-of-window
 * access into an ECB RESPONSE_INVALID_ADDR.
 */
class PcieEndpointInterface {
public:
    /// BAR0 extent: USR_MODULE_END + 1 in the register map.
    static constexpr uint32_t BAR0_LEN = 0x100000u;
    static constexpr uint32_t REG_SIZE = 4u;

    enum class Status {
        SUCCESS = 0,
        INVALID_ADDRESS, ///< misaligned or outside BAR0
        READ_FAILED, ///< the carrier (ioctl/mmap) failed the read
        WRITE_FAILED, ///< the carrier failed the write
        NOT_ATTACHED, ///< open() has not succeeded (or close() was called)
        INVALID_VECTOR, ///< an MSI-X vector at or beyond the kernel's allocation
        TIMEOUT, ///< msix_wait() saw no interrupt within timeout_ms
        FAILED, ///< the carrier failed the request (errno logged)
        UNSUPPORTED, ///< the driver predates the ioctl
    };

    /// A coherent host DMA region the endpoint can write (HL_PCIE_IOC_DMA_ALLOC + mmap):
    /// `iova` is what the FPGA is programmed with, `cpu` the host mapping.
    struct HostDmaRegion {
        uint64_t iova { 0 };
        uint64_t handle { 0 };
        void* cpu { nullptr };
        size_t size { 0 };
    };

    virtual ~PcieEndpointInterface() = default;

    /// Attach to the endpoint. Returns true when bar_read32/bar_write32 may be used.
    virtual bool open() = 0;
    /// Detach; subsequent register accesses return NOT_ATTACHED.
    virtual void close() = 0;
    virtual bool is_open() const = 0;

    virtual uint32_t minor() const = 0;
    virtual const std::string& bdf() const = 0;
    virtual uint16_t requester_id() const = 0;
    /**
     * Snapshot of what the endpoint currently reports. Returned by value: implementations
     * refresh their identity under a lock on every call, so handing out a reference would
     * let a concurrent caller (e.g. an enumerator) observe a torn std::string bdf.
     */
    virtual PcieIdentity identity() const = 0;

    virtual Status bar_read32(uint32_t offset, uint32_t& value) = 0;
    virtual Status bar_write32(uint32_t offset, uint32_t value) = 0;

    /// True when `offset` names an aligned 32-bit word inside BAR0.
    // ---- host DMA memory and MSI-X, for the control-event ring --------------------------
    /// Allocate `size` bytes of coherent DMA memory owned by this endpoint's fd and map it.
    virtual Status dma_alloc(size_t size, HostDmaRegion& region) = 0;
    /// Unmap and free a region from dma_alloc(); `region` is zeroed.
    virtual Status dma_free(HostDmaRegion& region) = 0;
    /// Enable (or disable) delivery of `vector` for this fd (HL_PCIE_IOC_MSIX_CTRL).
    virtual Status msix_enable(uint32_t vector, bool enable) = 0;
    /// Block up to `timeout_ms` until `vector`'s interrupt count differs from `last_count`
    /// (HL_PCIE_IOC_MSIX_WAIT); `count` is the current count on SUCCESS and on TIMEOUT.
    /// timeout_ms == 0 polls.
    virtual Status msix_wait(uint32_t vector, uint32_t timeout_ms, uint32_t last_count, uint32_t& count) = 0;

    static constexpr bool valid_offset(uint32_t offset)
    {
        return ((offset & (REG_SIZE - 1u)) == 0u) && (offset < BAR0_LEN);
    }
};

const char* to_string(PcieEndpointInterface::Status status);

} // namespace hololink::module::core_pcie

#endif /* HOLOLINK_MODULE_CORE_PCIE_PCIE_ENDPOINT_INTERFACE_HPP */
