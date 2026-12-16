#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# A hololink_module .so must load on a host with no Holoscan SDK: it absorbs its own copy of the
# hololink core and talks to the host only through the module ABI. Checks that no hololink_*.so in
# the given directories records a DT_NEEDED on a Holoscan or GXF library, or on a host-side
# libhololink*.so. The build passes two directories:
#
#   - the build tree's lib/hololink/modules. A stale .so left behind by an earlier build against
#     another SDK fails this too, which is the point: the Adapter loads every module a bootp
#     announcement names, so one unloadable file in that directory breaks every application.
#   - the directory holding hololink_module_link_probe.so (tests/module_link_probe.cpp), a
#     one-function consumer of hololink::module_core linked with --no-as-needed. The modules
#     above are linked with --as-needed, so a Holoscan library on their link line leaves no
#     trace until some symbol happens to resolve there; in the probe every library on
#     module_core's link interface is recorded, so this checks the interface itself.
#
#   module_link_hygiene.sh <dir>...

set -e

[ $# -ge 1 ] || { echo "usage: module_link_hygiene.sh <dir>..." >&2; exit 2; }
forbidden='holoscan|gxf|libhololink'
status=0
count=0
for dir in "$@"; do
    found=0
    for so in "$dir"/hololink_*.so; do
        [ -e "$so" ] || continue
        found=1
        count=$((count + 1))
        # readelf's status must be checked on its own: in a pipeline, awk's success would mask a
        # corrupt or unreadable .so and the file would be reported ok without a dependency check.
        if ! dynamic=$(readelf -d "$so"); then
            echo "FAIL: readelf cannot inspect $so" >&2
            status=1
            continue
        fi
        needed=$(printf '%s\n' "$dynamic" | awk '/\(NEEDED\)/ { gsub(/[][]/, "", $NF); print $NF }')
        bad=$(printf '%s\n' "$needed" | grep -Ei "$forbidden" || true)
        if [ -n "$bad" ]; then
            echo "FAIL: $so depends on: $(printf '%s' "$bad" | tr '\n' ' ')" >&2
            status=1
        else
            echo "ok:   $(basename "$so"): $(printf '%s' "$needed" | tr '\n' ' ')"
        fi
    done
    if [ "$found" -eq 0 ]; then
        echo "FAIL: no hololink_*.so under $dir" >&2
        status=1
    fi
done
echo "$count .so file(s) checked"
exit $status
