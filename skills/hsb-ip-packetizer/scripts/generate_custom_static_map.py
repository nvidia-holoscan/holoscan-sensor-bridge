#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate and semantically verify selector CSVs from a bit-field mapping.

Usage:
  generate_custom_static_map.py --spec <mapping.json> --output-dir <dir>

Arguments:
  --spec        JSON with key, input_repeat_bits, output_repeat_bits, widths,
                fields (inclusive bit ranges, or "clear": true), and optional
                startup_input_beat per width
  --output-dir  directory for <key>_<width>b_sort_select_map.csv files

Output:
  One selector CSV per width, plus a JSON summary on stdout with rows,
  input beats, ld_arr, latency, num_cycles, and the schedule per width.

Exit codes:
  0  every width generated and passed semantic verification
  1  invalid spec, schedule limit violation, or verification failure
  2  argument error
"""

import argparse
import itertools
import json
from math import gcd
from pathlib import Path
import re
import sys


VALID_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
MAX_PATTERN_ROWS = 16
MAX_HISTORY_CYCLES = 15
MAX_LATENCY = 15
VERIFIED_REPEATS = 2


def lcm(left, right):
    return left * right // gcd(left, right)


def validate_key(key):
    if not isinstance(key, str) or not VALID_KEY.fullmatch(key):
        raise ValueError(
            "key must match ^[a-z][a-z0-9_]*$ and may not contain path "
            "separators, '..', or a leading '.'"
        )
    return key


def build_output_mapping(spec):
    input_bits = int(spec["input_repeat_bits"])
    output_bits = int(spec["output_repeat_bits"])
    mapping = [None] * output_bits
    assigned = set()
    for field in spec["fields"]:
        output_low = int(field["output_low"])
        output_high = int(field["output_high"])
        if not 0 <= output_low <= output_high < output_bits:
            raise ValueError("output field is outside output_repeat_bits")
        output_range = list(range(output_low, output_high + 1))
        if assigned.intersection(output_range):
            raise ValueError("output fields overlap")
        assigned.update(output_range)

        if field.get("clear", False):
            continue
        source_low = int(field["source_low"])
        source_high = int(field["source_high"])
        if source_high - source_low != output_high - output_low:
            raise ValueError("source and output field widths differ")
        if not 0 <= source_low <= source_high < input_bits:
            raise ValueError("source field is outside input_repeat_bits")
        for offset, output_bit in enumerate(output_range):
            mapping[output_bit] = source_low + offset

    if assigned != set(range(output_bits)):
        missing = sorted(set(range(output_bits)) - assigned)
        raise ValueError("output fields do not cover bits {}".format(missing))
    return mapping


def expanded_mapping(spec, width):
    input_repeat_bits = int(spec["input_repeat_bits"])
    output_mapping = build_output_mapping(spec)
    output_repeat_bits = len(output_mapping)
    # Smallest spec-repeat count whose input and output both fill whole beats.
    repeats = lcm(
        width // gcd(input_repeat_bits, width),
        width // gcd(output_repeat_bits, width),
    )
    input_beats = repeats * input_repeat_bits // width
    rows = repeats * output_repeat_bits // width
    if input_beats > rows:
        raise ValueError(
            "mapping consumes {} input beats but has only {} output rows; "
            "static cadence cannot consume more than one beat per row".format(
                input_beats, rows
            )
        )
    if rows > MAX_PATTERN_ROWS:
        raise ValueError(
            "mapping needs {} rows; static catalog limit is {}".format(
                rows, MAX_PATTERN_ROWS
            )
        )

    absolute = []
    for output_bit in range(rows * width):
        repeat = output_bit // output_repeat_bits
        mapped_bit = output_mapping[output_bit % output_repeat_bits]
        absolute.append(
            None
            if mapped_bit is None
            else repeat * input_repeat_bits + mapped_bit
        )
    return absolute, input_beats, rows


def derive_schedule(absolute_mapping, width, input_beats, rows, startup=None):
    source_ranges = []
    for row in range(rows):
        sources = [
            source // width
            for source in absolute_mapping[row * width:(row + 1) * width]
            if source is not None
        ]
        if not sources:
            raise ValueError(
                "row {} is entirely CLEAR; the automatic scheduler does not "
                "support all-CLEAR rows".format(row)
            )
        source_ranges.append((min(sources), max(sources)))

    hold_count = rows - input_beats
    starts = (
        [int(startup)]
        if startup is not None
        else range(source_ranges[0][1], source_ranges[0][1] + MAX_LATENCY + 1)
    )
    candidates = []
    for start in starts:
        for holds_tuple in itertools.combinations(range(1, rows), hold_count):
            holds = set(holds_tuple)
            current = []
            beat = start
            for row in range(rows):
                if row and row not in holds:
                    beat += 1
                current.append(beat)
            if current[-1] - current[0] != input_beats - 1:
                continue
            if any(
                beat < high
                for beat, (_, high) in zip(current, source_ranges)
            ):
                continue
            cycles = max(
                beat - low + 1
                for beat, (low, _) in zip(current, source_ranges)
            )
            if cycles <= MAX_HISTORY_CYCLES and start <= MAX_LATENCY:
                candidates.append((cycles, start, current))
    if not candidates:
        raise ValueError(
            "no schedule fits the {}-row/{}-cycle constraints".format(
                MAX_PATTERN_ROWS, MAX_HISTORY_CYCLES
            )
        )
    _, _, schedule = min(candidates)
    return schedule


def ld_arr_for_schedule(schedule):
    value = 1
    for row in range(1, len(schedule)):
        if schedule[row] > schedule[row - 1]:
            value |= 1 << row
    return value


def spec_expected_source(spec, output_stream_bit):
    """Return the absolute input bit for an output stream bit, or None if CLEAR.

    Computed directly from the spec fields so it is independent of
    build_output_mapping and the selector entries under test.
    """
    input_repeat_bits = int(spec["input_repeat_bits"])
    output_repeat_bits = int(spec["output_repeat_bits"])
    repeat, offset = divmod(output_stream_bit, output_repeat_bits)
    for field in spec["fields"]:
        low = int(field["output_low"])
        if low <= offset <= int(field["output_high"]):
            if field.get("clear", False):
                return None
            return (
                repeat * input_repeat_bits
                + int(field["source_low"])
                + offset
                - low
            )
    raise ValueError("output bit {} is not covered".format(offset))


def simulate_selectors(
    spec, width, rows, latency, ld_arr, entries, num_cycles, repeats=VERIFIED_REPEATS
):
    """Simulate emitted selectors and compare every output bit to the spec.

    Each input bit carries a unique label (its absolute stream index), so a
    wrong beat, wrong bit, or nonzero CLEAR is detected. The current input
    beat advances from LD_ARR exactly as the hardware schedule does.
    """
    beat = latency
    for repeat in range(repeats):
        for row in range(rows):
            if (repeat or row) and (ld_arr >> row) & 1:
                beat += 1
            for output_bit in range(width):
                selector = entries[row][output_bit]
                if selector is None:
                    actual = None
                else:
                    input_cycle, input_bit = selector
                    source_beat = beat - input_cycle
                    if not 0 <= input_cycle < num_cycles or source_beat < 0:
                        raise ValueError(
                            "semantic verification failed at repeat {}, row "
                            "{}, output bit {}: history cycle {} is outside "
                            "the pipeline".format(
                                repeat, row, output_bit, input_cycle
                            )
                        )
                    actual = source_beat * width + input_bit
                stream_bit = (repeat * rows + row) * width + output_bit
                expected = spec_expected_source(spec, stream_bit)
                if actual != expected:
                    raise ValueError(
                        "semantic verification failed at repeat {}, row {}, "
                        "output bit {}: got {}, expected {}".format(
                            repeat,
                            row,
                            output_bit,
                            "CLEAR" if actual is None else actual,
                            "CLEAR" if expected is None else expected,
                        )
                    )


def generate_width(spec, width, output_dir):
    key = validate_key(spec.get("key"))
    absolute, input_beats, rows = expanded_mapping(spec, width)
    startup = spec.get("startup_input_beat", {}).get(str(width))
    schedule = derive_schedule(
        absolute, width, input_beats, rows, startup=startup
    )
    num_cycles = max(
        schedule[row] - source // width + 1
        for row in range(rows)
        for source in absolute[row * width:(row + 1) * width]
        if source is not None
    )

    entries = []
    for row in range(rows):
        row_entries = []
        for output_bit in range(width):
            source = absolute[row * width + output_bit]
            if source is None:
                row_entries.append(None)
            else:
                source_beat, source_bit = divmod(source, width)
                row_entries.append((schedule[row] - source_beat, source_bit))
        entries.append(row_entries)

    ld_arr = ld_arr_for_schedule(schedule)
    simulate_selectors(
        spec, width, rows, schedule[0], ld_arr, entries, num_cycles
    )

    lines = ["pattern_row,output_bit,input_cycle,input_bit"]
    for row, row_entries in enumerate(entries):
        for output_bit, selector in enumerate(row_entries):
            if selector is None:
                lines.append("{},{},CLEAR,CLEAR".format(row, output_bit))
            else:
                lines.append("{},{},{},{}".format(row, output_bit, *selector))

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "{}_{}b_sort_select_map.csv".format(
        key, width
    )
    path.write_text("\n".join(lines) + "\n")
    return {
        "path": str(path),
        "width": width,
        "rows": rows,
        "input_beats": input_beats,
        "num_cycles": num_cycles,
        "latency": schedule[0],
        "ld_arr": "0x{:04X}".format(ld_arr),
        "schedule": schedule,
        "semantic_two_repeat_verification": "passed",
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    spec = json.loads(args.spec.read_text())
    validate_key(spec.get("key"))
    widths = [int(width) for width in spec["widths"]]
    results = [
        generate_width(spec, width, args.output_dir) for width in widths
    ]
    print(
        json.dumps(
            {
                "key": spec["key"],
                "input_repeat_bits": int(spec["input_repeat_bits"]),
                "output_repeat_bits": int(spec["output_repeat_bits"]),
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("error: {}".format(error), file=sys.stderr)
        sys.exit(1)
