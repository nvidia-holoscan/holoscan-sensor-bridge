#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calculate static-packetizer repeat, boundary, frame, and bandwidth sizes.

Usage:
  calculate_static_packetizer_sizing.py --catalog <catalog.json>
      --map-dir <dir> --pattern <key|name|id> --width <bits>
      --input-bytes-per-boundary <bytes> [--boundaries-per-frame <n>]
      [--frames-per-second <rate>] [--pad-to-64] [--output-copies <n>]

Arguments:
  --catalog                   catalog JSON describing the patterns
  --map-dir                   directory holding <key>_<width>b_sort_select_map.csv
  --pattern                   catalog key, symbol name, or numeric ID
  --width                     SIF_RX_WIDTH in bits
  --input-bytes-per-boundary  bus bytes per boundary; must be whole beats
  --boundaries-per-frame      boundaries per frame or group (default 1)
  --frames-per-second         optional rate for bandwidth figures
  --pad-to-64                 apply 64-byte boundary padding
  --output-copies             total output copies including VP0 (default 1)

Output:
  JSON sizing report on stdout, including tail_input_beats and
  zero_filled_input_beats for a boundary that ends mid-repeat.

Exit codes:
  0  report produced
  1  invalid input (error on stderr)
  2  argument error
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from generate_fixed_pattern_maps import load_catalog, width_value

BITS_PER_BYTE = 8
BOUNDARY_PAD_BYTES = 64


def align_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


def map_row_count(path):
    rows = set()
    with path.open(newline="") as stream:
        for entry in csv.DictReader(stream):
            rows.add(int(entry["pattern_row"]))
    if not rows or rows != set(range(max(rows) + 1)):
        raise ValueError("{} has missing or non-contiguous rows".format(path))
    return len(rows)


def find_pattern(patterns, selector):
    for pattern in patterns:
        if (
            pattern["key"] == selector
            or pattern["name"] == selector
            or str(pattern["id"]) == selector
        ):
            return pattern
    raise ValueError("pattern {!r} was not found in the catalog".format(selector))


def calculate_sizing(
    pattern,
    map_dir,
    width,
    input_bytes_per_boundary,
    boundaries_per_frame=1,
    frames_per_second=None,
    pad_to_64=False,
    output_copies=1,
):
    if width % BITS_PER_BYTE:
        raise ValueError("SIF_RX_WIDTH must be byte aligned")
    if input_bytes_per_boundary <= 0:
        raise ValueError("input bytes per boundary must be positive")
    if boundaries_per_frame <= 0 or output_copies <= 0:
        raise ValueError("boundary and copy counts must be positive")

    widths = pattern["widths"]
    if str(width) not in widths:
        raise ValueError(
            "{} does not support SIF_RX_WIDTH {}".format(pattern["name"], width)
        )
    map_path = map_dir / "{}_{}b_sort_select_map.csv".format(
        pattern["key"], width
    )
    pattern_rows = map_row_count(map_path)
    ld_arr = width_value(pattern, "ld_arr", width)
    active_mask = (1 << pattern_rows) - 1
    if ld_arr & ~active_mask:
        raise ValueError("LD_ARR has bits above the declared pattern rows")
    input_beats_per_repeat = bin(ld_arr & active_mask).count("1")
    if input_beats_per_repeat == 0:
        raise ValueError("LD_ARR consumes no input beats")

    bytes_per_beat = width // BITS_PER_BYTE
    input_bytes_per_repeat = input_beats_per_repeat * bytes_per_beat
    output_bytes_per_repeat = pattern_rows * bytes_per_beat
    if input_bytes_per_boundary % bytes_per_beat:
        raise ValueError(
            "input boundary size {} is not a whole number of {}-byte bus beats; "
            "the packetizer ignores tkeep, so pack or fill the final beat "
            "upstream and count full beats".format(
                input_bytes_per_boundary, bytes_per_beat
            )
        )

    # At end of boundary, packetizer_top emits the remaining rows of a partial
    # repeat (PACK_PATTERN) while shifting in zeroed input beats.
    input_beats_per_boundary = input_bytes_per_boundary // bytes_per_beat
    full_repeats, tail_input_beats = divmod(
        input_beats_per_boundary, input_beats_per_repeat
    )
    repeats_per_boundary = full_repeats + (1 if tail_input_beats else 0)
    zero_filled_input_beats = (
        input_beats_per_repeat - tail_input_beats if tail_input_beats else 0
    )
    unpadded_output_bytes = repeats_per_boundary * output_bytes_per_repeat
    output_bytes_per_boundary = (
        align_up(unpadded_output_bytes, BOUNDARY_PAD_BYTES)
        if pad_to_64
        else unpadded_output_bytes
    )
    alignment_padding_bytes = output_bytes_per_boundary - unpadded_output_bytes
    input_bytes_per_frame = input_bytes_per_boundary * boundaries_per_frame
    output_bytes_per_frame_per_copy = (
        output_bytes_per_boundary * boundaries_per_frame
    )
    aggregate_output_bytes_per_frame = (
        output_bytes_per_frame_per_copy * output_copies
    )

    result = {
        "pattern": pattern["name"],
        "pattern_id": int(pattern["id"]),
        "sif_rx_width_bits": width,
        "bytes_per_beat": bytes_per_beat,
        "pattern_rows": pattern_rows,
        "input_beats_per_repeat": input_beats_per_repeat,
        "input_bytes_per_repeat": input_bytes_per_repeat,
        "output_bytes_per_repeat": output_bytes_per_repeat,
        "repeat_expansion_ratio": (
            float(output_bytes_per_repeat) / input_bytes_per_repeat
        ),
        "input_bytes_per_boundary": input_bytes_per_boundary,
        "input_beats_per_boundary": input_beats_per_boundary,
        "full_repeats_per_boundary": full_repeats,
        "tail_input_beats": tail_input_beats,
        "zero_filled_input_beats": zero_filled_input_beats,
        "repeats_per_boundary": repeats_per_boundary,
        "unpadded_output_bytes_per_boundary": unpadded_output_bytes,
        "alignment_padding_bytes_per_boundary": alignment_padding_bytes,
        "output_bytes_per_boundary_per_copy": output_bytes_per_boundary,
        "boundaries_per_frame": boundaries_per_frame,
        "input_bytes_per_frame": input_bytes_per_frame,
        "output_copies": output_copies,
        "output_bytes_per_frame_per_copy": output_bytes_per_frame_per_copy,
        "aggregate_output_bytes_per_frame": aggregate_output_bytes_per_frame,
    }
    if frames_per_second is not None:
        if frames_per_second <= 0:
            raise ValueError("frames per second must be positive")
        result.update(
            {
                "frames_per_second": frames_per_second,
                "input_bits_per_second": (
                    input_bytes_per_frame * frames_per_second * BITS_PER_BYTE
                ),
                "output_bits_per_second_per_copy": (
                    output_bytes_per_frame_per_copy * frames_per_second * BITS_PER_BYTE
                ),
                "aggregate_output_bits_per_second": (
                    aggregate_output_bytes_per_frame * frames_per_second * BITS_PER_BYTE
                ),
            }
        )
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument(
        "--pattern",
        required=True,
        help="Catalog key, symbol name, or numeric pattern ID.",
    )
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--input-bytes-per-boundary", type=int, required=True)
    parser.add_argument("--boundaries-per-frame", type=int, default=1)
    parser.add_argument("--frames-per-second", type=float)
    parser.add_argument("--pad-to-64", action="store_true")
    parser.add_argument("--output-copies", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        patterns = load_catalog(args.catalog)
        pattern = find_pattern(patterns, args.pattern)
        result = calculate_sizing(
            pattern=pattern,
            map_dir=args.map_dir,
            width=args.width,
            input_bytes_per_boundary=args.input_bytes_per_boundary,
            boundaries_per_frame=args.boundaries_per_frame,
            frames_per_second=args.frames_per_second,
            pad_to_64=args.pad_to_64,
            output_copies=args.output_copies,
        )
    except (OSError, ValueError, KeyError) as error:
        print("error: {}".format(error), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
