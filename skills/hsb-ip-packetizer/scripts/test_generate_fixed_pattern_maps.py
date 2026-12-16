#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for static selector, package, and sizing generation.

Usage:
  python3 -m unittest test_generate_fixed_pattern_maps   (from scripts/)

Arguments:
  Standard unittest options only, for example -v or a test name.

Output:
  unittest progress and failure details on stderr.

Exit codes:
  0  all tests passed
  1  one or more tests failed
"""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import generate_fixed_pattern_maps
from generate_fixed_pattern_maps import load_catalog, render_package
from generate_static_packetizer_maps import generate_compact_map
from calculate_static_packetizer_sizing import calculate_sizing
from generate_custom_static_map import generate_width, simulate_selectors


BASELINE_CATALOG = SCRIPT_DIR / "fixed_pattern_catalog.json"
BASELINE_MAP_HASHES = {
    "raw10_8b_sort_select_map.csv": "8a33726e407ac6cab34632545c46225820cb19272f3ef9e7651c56d61781dbc0",
    "raw10_16b_sort_select_map.csv": "be54d38deff9be16550c5fd0bc2790a4e7041fd058de7ca447628c3b393489e3",
    "raw10_32b_sort_select_map.csv": "bd95b977e94d7b62b95b59b9fe75503842e0870e692022f1bc6964f53d510856",
    "raw10_64b_sort_select_map.csv": "edb4bb5f71511d0a54e5a2e504ecb7bb631efe1d79c9801ab0c74e5c7769e511",
    "raw12_8b_sort_select_map.csv": "0319f66bdbef77d0e9062b648adc973a6ff4b9bcb683a2d87252aea377607fb5",
    "raw12_16b_sort_select_map.csv": "17a73afb895c5c42f68657038edd0be36d1c665cf2f7d4c9732384d9fb696b57",
    "raw12_32b_sort_select_map.csv": "9f86853452e8a5a2bb4246cc8788f41a2c3483fb696ddf548b92d8f277262228",
    "raw12_64b_sort_select_map.csv": "2037e05a3c7fa2e99d07ccfc27927221f361b199e78f3f24c5af94dbd2973a7b",
}


def run_generator(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        generate_fixed_pattern_maps.main(argv)


def generate_baseline_maps(map_dir):
    for pattern in ("raw10", "raw12"):
        for width in (8, 16, 32, 64):
            generate_compact_map(pattern, width, map_dir)


class FixedPatternGeneratorTest(unittest.TestCase):
    def test_baseline_maps_match_recovered_production_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            map_dir = Path(directory) / "maps"
            generate_baseline_maps(map_dir)
            actual = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in map_dir.iterdir()
            }

        self.assertEqual(actual, BASELINE_MAP_HASHES)

    def test_raw14_map_matches_verified_padded_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            path, schedule, cycles = generate_compact_map(
                "raw14", 32, Path(directory)
            )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()

        self.assertEqual(
            digest,
            "6da74c6bb2895dc342a1b976c121b62a402e2129ee4a53b0a1631df62da205cd",
        )
        self.assertEqual(schedule, [1, 2, 3, 3, 4, 5, 6, 7])
        self.assertEqual(cycles, 3)

    def test_custom_field_map_is_generated_and_semantically_verified(self):
        spec = {
            "key": "field_shuffle",
            "input_repeat_bits": 32,
            "output_repeat_bits": 32,
            "widths": [32],
            "fields": [
                {
                    "output_high": 31,
                    "output_low": 24,
                    "source_high": 15,
                    "source_low": 8,
                },
                {
                    "output_high": 23,
                    "output_low": 16,
                    "source_high": 31,
                    "source_low": 24,
                },
                {
                    "output_high": 15,
                    "output_low": 8,
                    "source_high": 7,
                    "source_low": 0,
                },
                {
                    "output_high": 7,
                    "output_low": 0,
                    "source_high": 23,
                    "source_low": 16,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            result = generate_width(spec, 32, Path(directory))
            generated = Path(result["path"]).read_text()

        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["input_beats"], 1)
        self.assertEqual(result["ld_arr"], "0x0001")
        self.assertEqual(
            result["semantic_two_repeat_verification"], "passed"
        )
        self.assertIn("0,0,0,16", generated)
        self.assertIn("0,8,0,0", generated)
        self.assertIn("0,16,0,24", generated)
        self.assertIn("0,24,0,8", generated)

    def test_custom_field_map_expands_unaligned_repeat(self):
        spec = {
            "key": "pack30_to_32",
            "input_repeat_bits": 30,
            "output_repeat_bits": 32,
            "widths": [32],
            "fields": [
                {
                    "output_high": 29,
                    "output_low": 0,
                    "source_high": 29,
                    "source_low": 0,
                },
                {"output_high": 31, "output_low": 30, "clear": True},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            result = generate_width(spec, 32, Path(directory))

        self.assertEqual(result["rows"], 16)
        self.assertEqual(result["input_beats"], 15)
        self.assertEqual(
            result["semantic_two_repeat_verification"], "passed"
        )

    def test_selector_simulation_rejects_corrupted_entries(self):
        spec = {
            "key": "swap_halves",
            "input_repeat_bits": 32,
            "output_repeat_bits": 32,
            "widths": [32],
            "fields": [
                {
                    "output_high": 15,
                    "output_low": 0,
                    "source_high": 31,
                    "source_low": 16,
                },
                {"output_high": 31, "output_low": 16, "clear": True},
            ],
        }
        good = [[(0, 16 + bit) for bit in range(16)] + [None] * 16]
        simulate_selectors(spec, 32, 1, 0, 0x1, good, 1)

        wrong_bit = [list(good[0])]
        wrong_bit[0][3] = (0, 3)
        nonzero_clear = [list(good[0])]
        nonzero_clear[0][20] = (0, 4)
        for entries in (wrong_bit, nonzero_clear):
            with self.subTest(entries=entries):
                with self.assertRaisesRegex(ValueError, "semantic verification"):
                    simulate_selectors(spec, 32, 1, 0, 0x1, entries, 1)

    def test_custom_field_map_rejects_unsafe_key_before_writing(self):
        base_spec = {
            "input_repeat_bits": 8,
            "output_repeat_bits": 8,
            "widths": [8],
            "fields": [
                {
                    "output_high": 7,
                    "output_low": 0,
                    "source_high": 7,
                    "source_low": 0,
                }
            ],
        }
        invalid_keys = (
            "../escape",
            "nested/name",
            r"nested\name",
            ".hidden",
            "UPPERCASE",
            "two..dots",
        )

        for key in invalid_keys:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                output_dir = Path(directory) / "maps"
                spec = dict(base_spec, key=key)
                with self.assertRaisesRegex(ValueError, "key must match"):
                    generate_width(spec, 8, output_dir)
                self.assertFalse(output_dir.exists())

    def test_baseline_catalog_renders_expected_symbols(self):
        with tempfile.TemporaryDirectory() as directory:
            map_dir = Path(directory) / "maps"
            generate_baseline_maps(map_dir)
            rendered = render_package(load_catalog(BASELINE_CATALOG), map_dir)

        self.assertIn("FIXED_PATTERN_COUNT = 2", rendered)
        self.assertIn("CSI2_RAW10_PATTERN_ID = 6'd1", rendered)
        self.assertIn("CSI2_RAW12_PATTERN_ID = 6'd2", rendered)
        self.assertIn(
            "FIXED_PATTERN_ALL_MASK = 64'h0000000000000006", rendered
        )

    def test_custom_pattern_can_create_and_check_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_dir = root / "maps"
            map_dir.mkdir()
            catalog = root / "catalog.json"
            output = root / "packetizer_pkg.sv"

            catalog.write_text(
                json.dumps(
                    {
                        "patterns": [
                            {
                                "key": "identity8",
                                "id": 3,
                                "name": "IDENTITY8",
                                "ld_arr": "0x1",
                                "latency": {"8": 0},
                                "widths": {"8": 1},
                            }
                        ]
                    }
                )
            )
            rows = ["pattern_row,output_bit,input_cycle,input_bit"]
            rows.extend("0,{0},0,{0}".format(bit) for bit in range(8))
            (map_dir / "identity8_8b_sort_select_map.csv").write_text(
                "\n".join(rows) + "\n"
            )

            command = [
                "--catalog",
                str(catalog),
                "--map-dir",
                str(map_dir),
                "--output",
                str(output),
            ]
            run_generator(command)
            run_generator(command + ["--check"])
            rendered = output.read_text()

        self.assertIn("IDENTITY8_PATTERN_ID = 6'd3", rendered)
        self.assertIn("PKT_IDENTITY8", rendered)

    def test_existing_baseline_package_can_be_updated_with_new_pattern(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_dir = root / "maps"
            generate_baseline_maps(map_dir)
            output = root / "packetizer_pkg.sv"
            base_command = [
                "--catalog",
                str(BASELINE_CATALOG),
                "--map-dir",
                str(map_dir),
                "--output",
                str(output),
            ]
            run_generator(base_command)

            catalog_data = json.loads(BASELINE_CATALOG.read_text())
            catalog_data["patterns"].append(
                {
                    "key": "identity8",
                    "id": 3,
                    "name": "IDENTITY8",
                    "ld_arr": "0x1",
                    "latency": {"8": 0},
                    "widths": {"8": 1},
                }
            )
            extended_catalog = root / "extended_catalog.json"
            extended_catalog.write_text(json.dumps(catalog_data))
            rows = ["pattern_row,output_bit,input_cycle,input_bit"]
            rows.extend("0,{0},0,{0}".format(bit) for bit in range(8))
            (map_dir / "identity8_8b_sort_select_map.csv").write_text(
                "\n".join(rows) + "\n"
            )
            update_command = list(base_command)
            update_command[update_command.index(str(BASELINE_CATALOG))] = str(
                extended_catalog
            )
            run_generator(update_command)
            rendered = output.read_text()

        self.assertIn("PKT_CSI2_RAW10", rendered)
        self.assertIn("PKT_CSI2_RAW12", rendered)
        self.assertIn("PKT_IDENTITY8", rendered)
        self.assertIn("FIXED_PATTERN_COUNT = 3", rendered)

    def test_existing_unknown_pattern_is_not_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_dir = root / "maps"
            generate_baseline_maps(map_dir)
            output = root / "packetizer_pkg.sv"
            output.write_text(
                "localparam logic [63:0] PKT_CUSTOM_EXISTING = 64'h8;\n"
            )
            command = [
                "--catalog",
                str(BASELINE_CATALOG),
                "--map-dir",
                str(map_dir),
                "--output",
                str(output),
            ]
            with self.assertRaisesRegex(
                ValueError, "refusing to drop existing patterns"
            ):
                run_generator(command)

    def test_staged_candidate_checks_symbols_in_production_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_dir = root / "maps"
            generate_baseline_maps(map_dir)
            production = root / "packetizer_pkg.sv"
            candidate = root / "packetizer_pkg.sv.candidate"
            production.write_text(
                "localparam logic [63:0] PKT_CUSTOM_EXISTING = 64'h8;\n"
            )
            with self.assertRaisesRegex(
                ValueError, "refusing to drop existing patterns"
            ):
                run_generator(
                    [
                        "--catalog",
                        str(BASELINE_CATALOG),
                        "--map-dir",
                        str(map_dir),
                        "--existing-package",
                        str(production),
                        "--output",
                        str(candidate),
                    ]
                )
            candidate_exists = candidate.exists()

        self.assertFalse(candidate_exists)

    def test_raw10_repeat_frame_and_bandwidth_sizing(self):
        with tempfile.TemporaryDirectory() as directory:
            map_dir = Path(directory)
            generate_baseline_maps(map_dir)
            raw10 = load_catalog(BASELINE_CATALOG)[0]
            result = calculate_sizing(
                raw10,
                map_dir,
                width=32,
                input_bytes_per_boundary=60,
                boundaries_per_frame=2,
                frames_per_second=60,
            )

        self.assertEqual(result["input_bytes_per_repeat"], 60)
        self.assertEqual(result["output_bytes_per_repeat"], 64)
        self.assertEqual(result["output_bytes_per_frame_per_copy"], 128)
        self.assertEqual(result["input_bits_per_second"], 57600)
        self.assertEqual(result["output_bits_per_second_per_copy"], 61440)

    def test_boundary_padding_and_repeat_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            map_dir = Path(directory)
            generate_baseline_maps(map_dir)
            raw12 = load_catalog(BASELINE_CATALOG)[1]
            result = calculate_sizing(
                raw12,
                map_dir,
                width=32,
                input_bytes_per_boundary=12,
                boundaries_per_frame=3,
                pad_to_64=True,
            )
            with self.assertRaisesRegex(ValueError, "whole number of 4-byte bus beats"):
                calculate_sizing(
                    raw12,
                    map_dir,
                    width=32,
                    input_bytes_per_boundary=13,
                )

        self.assertEqual(result["alignment_padding_bytes_per_boundary"], 52)
        self.assertEqual(result["output_bytes_per_boundary_per_copy"], 64)
        self.assertEqual(result["output_bytes_per_frame_per_copy"], 192)

    def test_partial_final_repeat_emits_remaining_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            map_dir = Path(directory)
            generate_baseline_maps(map_dir)
            raw10 = load_catalog(BASELINE_CATALOG)[0]
            result = calculate_sizing(
                raw10,
                map_dir,
                width=32,
                input_bytes_per_boundary=100,
            )

        self.assertEqual(result["input_beats_per_boundary"], 25)
        self.assertEqual(result["full_repeats_per_boundary"], 1)
        self.assertEqual(result["tail_input_beats"], 10)
        self.assertEqual(result["zero_filled_input_beats"], 5)
        self.assertEqual(result["repeats_per_boundary"], 2)
        self.assertEqual(result["unpadded_output_bytes_per_boundary"], 128)


if __name__ == "__main__":
    unittest.main()
