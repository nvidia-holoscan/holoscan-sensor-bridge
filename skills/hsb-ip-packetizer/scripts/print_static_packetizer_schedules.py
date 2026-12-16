#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print static packetizer schedules and history-cycle requirements.

Usage:
  print_static_packetizer_schedules.py [--format raw10|raw12|raw14|all]
      [--width 8|16|32|64|all]

Arguments:
  --format  map family to print (default all)
  --width   SIF_RX_WIDTH to print (default every supported width)

Output:
  One block per format on stdout listing rows, input beats, history cycles,
  and the per-row input-beat schedule for each supported width.

Exit codes:
  0  schedules printed
  1  no schedule exists for the requested format and width
  2  argument error
"""

import argparse
import sys

from generate_static_packetizer_maps import FORMAT_CONFIG, WIDTHS, choose_schedule

FORMATS = ("raw10", "raw12", "raw14")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=FORMATS + ("all",), default="all")
    parser.add_argument(
        "--width",
        choices=tuple(str(width) for width in WIDTHS) + ("all",),
        default="all",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    formats = FORMATS if args.format == "all" else (args.format,)
    printed = 0
    for fmt in formats:
        cfg = FORMAT_CONFIG[fmt]
        supported_widths = cfg["input_beats"]
        widths = [
            width
            for width in WIDTHS
            if width in supported_widths
            and args.width in ("all", str(width))
        ]
        if not widths:
            continue
        print(fmt.upper())
        for width in widths:
            configured_rows = cfg["pattern_rows"]
            rows = (configured_rows[width]
                    if isinstance(configured_rows, dict)
                    else configured_rows)
            schedule = choose_schedule(fmt, width)
            print(
                "  {0:>2}b: rows={1}, input_beats={2}, "
                "num_cycles={3}, schedule={4}".format(
                    width, rows, supported_widths[width],
                    cfg["num_cycles"][width], schedule))
            printed += 1
    if not printed:
        print(
            "error: no schedule for format {} at width {}".format(
                args.format, args.width),
            file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, RuntimeError) as error:
        print("error: {}".format(error), file=sys.stderr)
        sys.exit(1)
