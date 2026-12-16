#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for static-packetizer def generation and validation.

Usage:
  python3 -m unittest test_static_packetizer_def   (from scripts/)

Arguments:
  Standard unittest options only, for example -v or a test name.

Output:
  unittest progress and failure details on stderr.

Exit codes:
  0  all tests passed
  1  one or more tests failed
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import generate_def

from lib.emitter import build_profile, emit_svh
from lib.parser import parse_text
from lib.rules import run_all_rules


def static_profile():
    profile, _ = build_profile(
        None,
        {
            "uuid": "128'h0000_0000_0000_0000_0000_0000_0000_0001",
            "sensor_rx_count": 2,
            "sif_rx_widths": [32, 32],
            "sif_rx_packetizer_en": [2, 0],
            "sif_rx_pck_patterns": ["PKT_CSI2_RAW10", "64'h0"],
            "sif_rx_vp_count": [1, 1],
            "sif_rx_sort_resolution": [2, 2],
            "sif_rx_vp_size": [32, 32],
            "sif_rx_num_cycles": [1, 1],
        },
    )
    return profile


def findings(text):
    return run_all_rules(parse_text(text))


class StaticPacketizerDefTests(unittest.TestCase):
    def test_generate_cli_accepts_static_overlay(self):
        profile = {
            "uuid": "128'h0000_0000_0000_0000_0000_0000_0000_0001",
            "sensor_rx_count": 1,
            "sif_rx_widths": [32],
            "sif_rx_packetizer_en": [2],
            "sif_rx_pck_patterns": ["PKT_CSI2_RAW10"],
            "sif_rx_vp_count": [1],
            "sif_rx_sort_resolution": [2],
            "sif_rx_vp_size": [32],
            "sif_rx_num_cycles": [1],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile_path = root / "profile.json"
            output_path = root / "HOLOLINK_def.svh"
            profile_path.write_text(json.dumps(profile))
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                returncode = generate_def.main(
                    ["--profile", str(profile_path), "--output", str(output_path)]
                )

            self.assertEqual(returncode, 0, stderr.getvalue())
            self.assertIn(
                "`define SIF_RX_PCK_PATTERNS '{PKT_CSI2_RAW10}",
                output_path.read_text(),
            )

    def test_mode_two_profile_emits_and_validates_pattern_macro(self):
        text = emit_svh(static_profile())

        self.assertIn(
            "`define SIF_RX_PCK_PATTERNS '{PKT_CSI2_RAW10, 64'h0}",
            text,
        )
        self.assertFalse(
            [finding for finding in findings(text) if finding.severity == "error"]
        )

    def test_positional_pattern_count_must_match_rx_count(self):
        text = emit_svh(static_profile()).replace(
            "`define SIF_RX_PCK_PATTERNS '{PKT_CSI2_RAW10, 64'h0}",
            "`define SIF_RX_PCK_PATTERNS '{PKT_CSI2_RAW10}",
        )

        self.assertIn("HD-E310", [finding.rule for finding in findings(text)])

    def test_zero_static_mask_warns(self):
        profile = static_profile()
        profile["sif_rx_pck_patterns"] = ["64'h0", "64'h0"]

        self.assertIn(
            "HD-W307",
            [finding.rule for finding in findings(emit_svh(profile))],
        )

    def test_static_mode_without_mask_warns_but_is_legal(self):
        profile = static_profile()
        profile["sif_rx_pck_patterns"] = None
        result = findings(emit_svh(profile))

        self.assertIn("HD-W308", [finding.rule for finding in result])
        self.assertNotIn(
            "HD-E310",
            [finding.rule for finding in result],
        )


if __name__ == "__main__":
    unittest.main()
