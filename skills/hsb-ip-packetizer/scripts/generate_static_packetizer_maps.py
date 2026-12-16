#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate verified static selector maps for RAW10, RAW12, and RAW14.

Usage:
  generate_static_packetizer_maps.py --output-dir <dir>
      [--format raw10|raw12|raw14|all] [--width 8|16|32|64|all]

Arguments:
  --output-dir  directory for <format>_<width>b_sort_select_map.csv files
  --format      map family; 'all' (default) regenerates the baseline
                RAW10/RAW12 catalog maps; raw14 is the 32-bit padded layout
  --width       SIF_RX_WIDTH to generate (default all supported widths)

Output:
  Selector CSVs in --output-dir, and one line per map on stdout with the
  path, schedule, and history cycles.

Exit codes:
  0  every requested map generated and verified
  1  unsupported format/width combination or verification failure
  2  argument error
"""

import argparse
import itertools
import sys
from pathlib import Path

WIDTHS = (64, 32, 16, 8)

FORMAT_CONFIG = {
    "raw10": {
        "pattern_rows": 16,
        "input_beats": {64: 15, 32: 15, 16: 15, 8: 15},
        "num_cycles": {64: 3, 32: 4, 16: 5, 8: 7},
        "start_beat": {64: 1, 32: 2, 16: 3, 8: 5},
        "hold_rows": (3,),
    },
    "raw12": {
        "pattern_rows": {64: 3, 32: 3, 16: 3, 8: 3},
        "input_beats": {64: 3, 32: 3, 16: 3, 8: 3},
        "num_cycles": {64: 3, 32: 3, 16: 3, 8: 4},
        "start_beat": {64: 1, 32: 1, 16: 1, 8: 2},
    },
    "raw14": {
        "pattern_rows": {32: 8},
        "input_beats": {32: 7},
        "num_cycles": {32: 3},
        "start_beat": {32: 1},
        "hold_rows": (3,),
    },
}


def raw10_source_bit(pixel, pixel_bit):
    group = pixel // 4
    in_group = pixel % 4
    if pixel_bit < 2:
        return group * 40 + 32 + in_group * 2 + pixel_bit
    return group * 40 + in_group * 8 + (pixel_bit - 2)


def raw12_source_bit(pixel, pixel_bit):
    group = pixel // 2
    in_group = pixel % 2
    if pixel_bit < 4:
        return group * 24 + 16 + in_group * 4 + pixel_bit
    return group * 24 + in_group * 8 + (pixel_bit - 4)


def raw14_source_bit(pixel, pixel_bit):
    """Return a bit in CSI-2 RAW14's four-pixel/seven-byte packing."""
    group = pixel // 4
    in_group = pixel % 4
    if pixel_bit < 6:
        return group * 56 + 32 + in_group * 6 + pixel_bit
    return group * 56 + in_group * 8 + (pixel_bit - 6)


def output_to_source(fmt, bus_width, pattern_row, output_bit):
    global_output_bit = pattern_row * bus_width + output_bit
    if fmt == "raw10":
        packed_bit = global_output_bit % 32
        if packed_bit >= 30:
            return None, True
        pixel = (global_output_bit // 32) * 3 + packed_bit // 10
        return raw10_source_bit(pixel, packed_bit % 10), False
    if fmt == "raw12":
        pixel = global_output_bit // 12
        return raw12_source_bit(pixel, global_output_bit % 12), False
    if fmt == "raw14":
        if bus_width != 32:
            raise ValueError("raw14 supports only a 32-bit SIF")
        lane = output_bit // 16
        pixel_bit = output_bit % 16
        if pixel_bit >= 14:
            return None, True
        pixel = pattern_row * 2 + lane
        return raw14_source_bit(pixel, pixel_bit), False
    raise ValueError("unsupported format: {}".format(fmt))


def row_source_beats(fmt, bus_width, pattern_row):
    beats = []
    for output_bit in range(bus_width):
        source, clear = output_to_source(
            fmt, bus_width, pattern_row, output_bit)
        if not clear:
            beats.append(source // bus_width)
    return beats


def choose_schedule(fmt, bus_width):
    cfg = FORMAT_CONFIG[fmt]
    configured_rows = cfg["pattern_rows"]
    rows = (configured_rows[bus_width]
            if isinstance(configured_rows, dict) else configured_rows)
    input_beats = cfg["input_beats"][bus_width]
    num_cycles = cfg["num_cycles"][bus_width]
    source_ranges = [
        (min(row_source_beats(fmt, bus_width, row)),
         max(row_source_beats(fmt, bus_width, row)))
        for row in range(rows)
    ]

    repeat_count = rows - input_beats
    starts = [cfg["start_beat"][bus_width]]
    for start in starts:
        repeat_options = (
            [cfg["hold_rows"]]
            if "hold_rows" in cfg
            else itertools.combinations(range(1, rows), repeat_count)
        )
        for repeats_tuple in repeat_options:
            if len(repeats_tuple) != repeat_count:
                raise RuntimeError(
                    "hold_rows does not match input-beat schedule")
            repeats = set(repeats_tuple)
            current = []
            beat = start
            for row in range(rows):
                if row and row not in repeats:
                    beat += 1
                current.append(beat)
            if current[-1] - current[0] != input_beats - 1:
                continue
            if all(
                beat >= high and beat - low <= num_cycles - 1
                for beat, (low, high) in zip(current, source_ranges)
            ):
                return current
    raise RuntimeError("no schedule for {} {}b".format(fmt, bus_width))


def generate_compact_map(fmt, bus_width, output_dir):
    cfg = FORMAT_CONFIG[fmt]
    configured_rows = cfg["pattern_rows"]
    rows = (configured_rows[bus_width]
            if isinstance(configured_rows, dict) else configured_rows)
    num_cycles = cfg["num_cycles"][bus_width]
    schedule = choose_schedule(fmt, bus_width)

    csv_rows = [["pattern_row", "output_bit", "input_cycle", "input_bit"]]
    for row in range(rows):
        current = schedule[row]
        for output_bit in range(bus_width):
            source, clear = output_to_source(
                fmt, bus_width, row, output_bit)
            if clear:
                csv_rows.append([row, output_bit, "CLEAR", "CLEAR"])
                continue
            source_beat = source // bus_width
            input_cycle = current - source_beat
            if not 0 <= input_cycle < num_cycles:
                raise RuntimeError(
                    (fmt, bus_width, row, output_bit, input_cycle))
            csv_rows.append([
                row,
                output_bit,
                input_cycle,
                source % bus_width,
            ])

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "{}_{}b_sort_select_map.csv".format(
        fmt, bus_width)
    path.write_text(
        "\n".join(",".join(map(str, row)) for row in csv_rows) + "\n")
    verify_two_repeats(fmt, bus_width, schedule, num_cycles)
    return path, schedule, num_cycles


def verify_two_repeats(fmt, bus_width, schedule, num_cycles):
    """Verify source selectors remain valid across a repeat boundary."""
    rows = len(schedule)
    input_beats = FORMAT_CONFIG[fmt]["input_beats"][bus_width]
    for repeat in range(2):
        for row in range(rows):
            current = schedule[row] + repeat * input_beats
            for output_bit in range(bus_width):
                source, clear = output_to_source(
                    fmt, bus_width, row, output_bit)
                if clear:
                    continue
                expected_source = source + repeat * input_beats * bus_width
                source_beat = expected_source // bus_width
                input_cycle = current - source_beat
                if not 0 <= input_cycle < num_cycles:
                    raise RuntimeError(
                        "two-repeat verification failed: {}".format(
                            (fmt, bus_width, repeat, row, output_bit,
                             input_cycle)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for generated selector CSVs.",
    )
    parser.add_argument(
        "--format",
        choices=("raw10", "raw12", "raw14", "all"),
        default="all",
        help="'all' regenerates the baseline RAW10/RAW12 catalog maps.",
    )
    parser.add_argument(
        "--width", choices=("64", "32", "16", "8", "all"), default="all")
    return parser.parse_args()


def main():
    args = parse_args()
    formats = ("raw10", "raw12") if args.format == "all" else (args.format,)
    for fmt in formats:
        supported_widths = tuple(FORMAT_CONFIG[fmt]["input_beats"])
        if args.width == "all":
            widths = tuple(
                width for width in WIDTHS if width in supported_widths)
        else:
            widths = (int(args.width),)
            if widths[0] not in supported_widths:
                raise ValueError(
                    "{} does not support a {}-bit SIF".format(
                        fmt, widths[0]))
        for width in widths:
            path, schedule, num_cycles = generate_compact_map(
                fmt, width, args.output_dir)
            print("{} schedule={} num_cycles={}".format(
                path, schedule, num_cycles))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print("error: {}".format(error), file=sys.stderr)
        sys.exit(1)
