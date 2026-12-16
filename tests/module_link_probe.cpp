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
 */

// Link-hygiene probe for hololink::module_core (hololink_module_link_hygiene_test).
//
// The smallest consumer of module_core: one exported function that uses one of its classes, so
// the archive is really linked. tests/CMakeLists.txt links this .so with --no-as-needed, which
// turns every library on module_core's link interface into a DT_NEEDED of the probe whether or
// not a symbol was resolved from it. module_link_hygiene.sh then rejects any Holoscan, GXF or
// host-side libhololink entry: a check of module_core's link interface itself, independent of
// which symbols today's board modules happen to pull in.

#include <cstddef>

#include "frame_metadata_default.hpp"

extern "C" __attribute__((visibility("default"))) size_t hololink_module_link_probe_block_size()
{
    static const hololink::module::module_core::FrameMetadataV1 frame_metadata;
    return frame_metadata.block_size();
}
