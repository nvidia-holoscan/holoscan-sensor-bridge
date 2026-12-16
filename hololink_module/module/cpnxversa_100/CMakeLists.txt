# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# cpnxversa_100 module: the Lattice CertusPro-NX Versa board's PCIe endpoint.
# The board adds nothing to the common PCIe transport of module/core_pcie, so
# this directory is the module entry alone.
add_hololink_pcie_module(
    NAME cpnxversa_100
    UUID 58c1419b-1e7a-4120-95fd-4efc156187c1
    SOURCES
        module_entry.cpp
)
