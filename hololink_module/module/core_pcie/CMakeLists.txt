# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# core_pcie: what every module of a board that carries the HSB IP behind a PCIe
# endpoint is built from, the PCIe counterpart of module/core for the
# Ethernet boards. The control plane (HSB register access over BAR0), the
# data channel, the publisher base and the driver access live here; the kernel
# driver's ABI headers are used from src/ehsb/kmod/include, where the driver
# keeps them. A board's module directory (module/cpnxversa_100,
# ...) holds its module entry and what differs. The receiver's sources sit
# with the operators (host/operators: pcie_receiver, pcie_receiver_v1,
# pcie_metadata_scan, pcie_rx_layout) and are compiled from there into the
# archive and the modules below, the way module/core compiles the RoCE
# receiver out of src/hololink/operators; every PCIe module publishes it as
# PcieReceiverInterfaceV1.
#
# Targets:
#   hololink::core_pcie::headers
#                             INTERFACE target for the public service headers
#                             under include/hololink/module/core_pcie/:
#                             pcie_data_channel.hpp (PcieDataChannelInterfaceV1
#                             + PcieReceiverAttachmentV1) and pcie_receiver.hpp
#                             (PcieReceiverInterfaceV1). Host code --
#                             PcieReceiverOp, the examples -- links this and
#                             never a module .so.
#   hololink::core_pcie::kernel_abi
#                             INTERFACE target for the kernel driver's ABI
#                             headers, hololink_pcie_uapi.h (the ioctls) and
#                             hololink_pcie_bootp.h (the bootp announcement):
#                             the driver's own files in src/ehsb/kmod/include
#                             in the build tree, and installed copies of them
#                             under <prefix>/include/hololink/pcie for a
#                             consumer of the installed package. Exported.
#   hololink::core_pcie::abi_headers
#                             INTERFACE target for the header-only pieces that
#                             are not part of the service surface: this
#                             directory's BAR0 map (pcie_regs.hpp) and sysfs
#                             helpers (pcie_sysfs.hpp), plus kernel_abi above.
#                             Build tree only, not installed.
#   hololink::core_pcie::core STATIC archive with everything that does not
#                             need the module framework's dlopen path --
#                             address policy, software APB sequencer, control
#                             event ring, endpoint interface, the driver-backed
#                             PcieEndpoint, the loopback endpoint, PcieHololink,
#                             the driver access (PcieDeviceAccess) and the
#                             receive path's backing (PcieReceiver, from
#                             host/operators) -- so the policy / hololink /
#                             receiver tests link it directly.
#   add_hololink_pcie_module() A board's module .so: add_hololink_module() with
#                             the per-module service sources (PcieHololinkV1,
#                             PcieDataChannelV1, PcieReceiverV1), the include
#                             directories and the archives above.

include(GNUInstallDirs)
find_package(CUDAToolkit REQUIRED)

# ---- public service headers ------------------------------------------------
# Header-only: linking it drags in no module .so, so hololink::operators and
# out-of-tree applications can call PcieReceiverInterfaceV1::get_service /
# PcieDataChannelInterfaceV1::get_service while staying free of the modules
# and of the legacy core. Installed alongside the framework headers.
add_library(hololink_core_pcie_headers INTERFACE)
add_library(hololink::core_pcie::headers ALIAS hololink_core_pcie_headers)
target_include_directories(hololink_core_pcie_headers
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(hololink_core_pcie_headers
    INTERFACE
        hololink::module_headers)
target_compile_features(hololink_core_pcie_headers INTERFACE cxx_std_17)
set_target_properties(hololink_core_pcie_headers PROPERTIES
    EXPORT_NAME core_pcie::headers)
install(TARGETS hololink_core_pcie_headers
    EXPORT HololinkTargets
    COMPONENT hololink-module)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/hololink
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT hololink-module)

# ---- the kernel driver's ABI headers ---------------------------------------
# hololink_pcie_uapi.h and hololink_pcie_bootp.h are the kernel driver's own
# files: one copy in the tree, so the ioctl numbers, the struct sizes and the
# announcement layout cannot differ between the driver and userspace. The
# install rules for them are here, with the userspace that uses them, so that
# src/ehsb/kmod holds the driver and how to build it and nothing about the
# hololink package. An installed consumer gets the same two files (and the MIT
# notice they are under) below <prefix>/include/hololink/pcie, through the
# exported hololink::core_pcie::kernel_abi.
set(HOLOLINK_PCIE_KMOD_INCLUDE_DIR "${hololink_SOURCE_DIR}/src/ehsb/kmod/include")
set(HOLOLINK_PCIE_KERNEL_ABI_HEADERS hololink_pcie_uapi.h hololink_pcie_bootp.h)
set(_kernel_abi_files "")
foreach(_kmod_header IN LISTS HOLOLINK_PCIE_KERNEL_ABI_HEADERS)
    if(NOT EXISTS "${HOLOLINK_PCIE_KMOD_INCLUDE_DIR}/${_kmod_header}")
        message(FATAL_ERROR
            "core_pcie: ${HOLOLINK_PCIE_KMOD_INCLUDE_DIR}/${_kmod_header} not found; "
            "the PCIe modules compile the kernel driver's ABI headers from there.")
    endif()
    list(APPEND _kernel_abi_files "${HOLOLINK_PCIE_KMOD_INCLUDE_DIR}/${_kmod_header}")
endforeach()
set(HOLOLINK_PCIE_KERNEL_ABI_INSTALL_DIR "${CMAKE_INSTALL_INCLUDEDIR}/hololink/pcie")
add_library(hololink_core_pcie_kernel_abi INTERFACE)
add_library(hololink::core_pcie::kernel_abi ALIAS hololink_core_pcie_kernel_abi)
target_include_directories(hololink_core_pcie_kernel_abi
    INTERFACE
        $<BUILD_INTERFACE:${HOLOLINK_PCIE_KMOD_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${HOLOLINK_PCIE_KERNEL_ABI_INSTALL_DIR}>)
set_target_properties(hololink_core_pcie_kernel_abi PROPERTIES
    EXPORT_NAME core_pcie::kernel_abi)
install(TARGETS hololink_core_pcie_kernel_abi
    EXPORT HololinkTargets
    COMPONENT hololink-module)
install(FILES ${_kernel_abi_files} "${HOLOLINK_PCIE_KMOD_INCLUDE_DIR}/LICENSE"
    DESTINATION ${HOLOLINK_PCIE_KERNEL_ABI_INSTALL_DIR}
    COMPONENT hololink-module)

# ---- BAR0 map, sysfs helpers (header-only, build tree only) -----------------
add_library(hololink_core_pcie_abi_headers INTERFACE)
add_library(hololink::core_pcie::abi_headers ALIAS hololink_core_pcie_abi_headers)
target_include_directories(hololink_core_pcie_abi_headers
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(hololink_core_pcie_abi_headers
    INTERFACE
        hololink::module_headers
        hololink::core_pcie::kernel_abi)
target_compile_features(hololink_core_pcie_abi_headers INTERFACE cxx_std_17)

# ---- control plane + receive-path backing ------------------------------------
# The receiver's sources live with the operators; this is where they are built.
set(HOLOLINK_PCIE_OPERATORS_DIR "${hololink_SOURCE_DIR}/hololink_module/host/operators"
    CACHE INTERNAL "host/operators source directory (the PCIe receiver / transmitter sources)")
add_library(hololink_core_pcie_core STATIC
    address_policy.cpp
    apb_sequencer.cpp
    control_event_ring.cpp
    loopback_pcie_endpoint.cpp
    pcie_device_access.cpp
    pcie_endpoint.cpp
    pcie_hololink.cpp
    ${HOLOLINK_PCIE_OPERATORS_DIR}/pcie_metadata_scan.cpp
    ${HOLOLINK_PCIE_OPERATORS_DIR}/pcie_receiver.cpp)
add_library(hololink::core_pcie::core ALIAS hololink_core_pcie_core)

target_compile_features(hololink_core_pcie_core PUBLIC cxx_std_17)

# ${hololink_SOURCE_DIR}/src provides <hololink/core/*.hpp> (the Hololink
# base class and the RESPONSE_* codes the policy reports). ../core is needed
# for the header-only module_core::LegacyHololinkAccess (hololink_default.hpp)
# that PcieHololink derives from -- header only, so the archive does not
# link hololink::module_core and the policy test stays free of the
# dependencies module_core drags in.
target_include_directories(hololink_core_pcie_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../core>
        $<BUILD_INTERFACE:${HOLOLINK_PCIE_OPERATORS_DIR}/include>
        $<BUILD_INTERFACE:${hololink_SOURCE_DIR}/src>)

# CUDA::cuda_driver: the receiver dma-buf exports the frame buffer and reads
# slot metadata out of VRAM through the driver API.
# CUDA::nvrtc: the receiver compiles its metadata scan kernel at start() for
# whichever GPU owns the ring (pcie_metadata_scan.cpp). It is a toolkit
# library, so a PCIe module .so needs libnvrtc.so to load -- the same
# requirement the Holoscan operators already carry.
target_link_libraries(hololink_core_pcie_core
    PUBLIC
        hololink::module_headers
        hololink::core_pcie::headers
        hololink::core_pcie::abi_headers
        hololink::module_runtime
        hololink::core
        CUDA::cuda_driver
    PRIVATE
        CUDA::nvrtc)

set_target_properties(hololink_core_pcie_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON)

# ---- a board's module .so --------------------------------------------------------
# add_hololink_pcie_module(NAME <name> UUID <uuid> SOURCES <module_entry.cpp ...>)
#
# NO_COMPAT_SUFFIX: the PCIe boards are provisioned with one UUID each and no
# compat_id is stamped, so Adapter::enumerate resolves the bare
# hololink_<UUID>.so. The receiver-construct TUs are deliberately kept (no
# NO_RECEIVER_CONSTRUCTS): HsbIpPublisher declares construct_roce_receiver /
# construct_linux_receiver and dlopen would fail on the missing vtable
# entries without them.
#
# The per-module service sources are compiled into each module rather than
# into the archive above because they need hololink::module_core, and because
# a board sets its own compile definitions on them.
set(HOLOLINK_CORE_PCIE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE INTERNAL
    "module/core_pcie source directory")
function(add_hololink_pcie_module)
    cmake_parse_arguments(ARG "" "NAME;UUID" "SOURCES" ${ARGN})
    add_hololink_module(
        NAME ${ARG_NAME}
        UUID ${ARG_UUID}
        NO_COMPAT_SUFFIX
        SOURCES
            ${ARG_SOURCES}
            ${HOLOLINK_CORE_PCIE_DIR}/pcie_data_channel_v1.cpp
            ${HOLOLINK_CORE_PCIE_DIR}/pcie_hololink_v1.cpp
            ${HOLOLINK_PCIE_OPERATORS_DIR}/pcie_receiver_v1.cpp
    )
    target_include_directories(${ARG_NAME}
        PRIVATE
            ${HOLOLINK_CORE_PCIE_DIR}
            $<TARGET_PROPERTY:hololink::module_core,INCLUDE_DIRECTORIES>)
    target_link_libraries(${ARG_NAME}
        PRIVATE
            hololink::module_core
            hololink::core_pcie::core
            hololink::core_pcie::headers)
endfunction()
