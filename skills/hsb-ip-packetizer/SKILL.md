---
name: hsb-ip-packetizer
description: Decide when HSB packetization replaces fixed CPU/GPU data rearrangement; configure, size, and add static patterns. Not for whole HOLOLINK_def.svh or FPGA_top.sv work.
license: Apache-2.0
compatibility: Targets HSB IP rev 16'h2609, whose RTL includes packetizer_static.sv, packetizer_pkg.sv, and SIF_RX_PCK_PATTERNS support. Prefer live packetizer source for locally modified or newer revisions. Designed to work standalone or with hsb-ip-def.
allowed-tools: Read Write Bash
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  version: "0.5.1"
  team: holoscan
  domain: fpga
  vendor: nvidia
  tags:
    - holoscan
    - hsb
    - fpga
    - packetizer
    - systemverilog
  languages:
    - systemverilog
    - python
  artifact: HOLOLINK_def.svh
  hsb-ip-version: "16'h2609"
---

# HSB IP Packetizer Skill

## Purpose

Decide whether HSB Sensor RX packetization is needed, choose the packetizer fields of `HOLOLINK_def.svh` (see **Deriving Fields**), size the stream, and add verified static catalog patterns. Use `hsb-ip-def` for whole-file work and non-packetizer macros.

## Prerequisites

- `SENSOR_RX_IF_INST` is defined and nonzero; otherwise no packetizer fields apply.
- Source gate: either a checked-out HSB IP source tree is available, or the user targets unmodified rev `16'h2609`, the only revision the bundled references cover. If neither holds, ask for the target revision and emit no enabled configuration. `references/source-policy.md` defines the gate.
- Script gate: before the first script run, confirm that the script it needs exists under `scripts/` (see **Available Scripts**) and runs under `python3`. If one is missing, report it by name and stop that path instead of reimplementing it inline.
- If `hsb-ip-def` is not available, still emit the selected output (the overlay in a def-generation context, otherwise the Standalone SVH block) and note that whole-file validation is outstanding.

## Inputs

- Required before enabled values are derived: `SENSOR_RX_IF_INST`, each `SIF_RX_WIDTH[i]`, the downstream consumer and its required layout, the incoming layout, and the intent for each interface.
- Required for sizing: the boundary size, count, rate, padding, and copies.
- Optional: a live HSB source root, and def-flow context from `hsb-ip-def`.

## Instructions

- Classify the request as Standalone SVH, Def-Skill Handoff, Explain, pattern-only, or runtime APB pattern-RAM. For Def-Skill Handoff, load `references/handoff-contract.md` and make `packetizer_profile_overlay` the first non-empty output after any required clarification.
- Question discipline: ask only the single most blocking missing data-description fact, then end the turn. Do not batch quick-path or discovery questions, and derive macro values from facts instead of asking for per-macro confirmation.
- Use sensor-agnostic language ("sensor data", "data word", "stream"); use camera terms only after the user says the data is image data.
- Begin with the downstream consumer and current software work. Packetization helps only when the incoming packed layout differs from what the consumer needs. Never infer it from a platform name such as Thor; ask what consumes the data.
- Say "bundled known catalog" until the checked-out `packetizer_pkg.sv` has been read.
- Treat the incoming format and the required output contract as separate facts. Words such as "unpack," "swizzle," "reorder," or a matching RAW name do not prove a catalog pattern fits.
- Never silently default enabled fields. Derive them from the stated layout and intent, print the complete field set in one block, then explain what it enables and assumes.
- Mode choice: use bypass `0` when no manipulation is required, static `2` when a compiled transform can satisfy it (check the live catalog first), and programmable `1` only for an explicit runtime-defined or legacy requirement or when different data must go to more than one virtual port.
- Static capability gate: the static datapath writes every transformed word to virtual port 0 (`packetizer/packetizer_static.sv`, `gen_vp`); other virtual ports only receive identical copies when duplication is enabled. Before selecting mode `2` or adding a pattern, confirm the transform is one VP0 stream, optionally duplicated. Otherwise explain the limit and offer mode `1` or a stated new RTL feature.
- Static tradeoff: fewer FPGA resources (no pattern RAM or general sorting network), but each new transform needs catalog regeneration and an FPGA rebuild; runtime software only selects a compiled pattern or bypass.
- If CPU or CUDA code repeats the same fixed rearrangement on every sample, static packetization may remove that pass; do not promise unmeasured gains. Packetization only selects, clears, and rearranges bits; it does no image processing or arithmetic.
- Avoid "typical", "common", or corpus-frequency claims; anchor statements to HSB docs, RTL, or the user's requirements.
- Mode `1`: emit the derived def fields and state that pattern-RAM contents are programmed at runtime over APB and are not generated by this skill (v1). Load `references/packetizer-architecture.md` only if the user asks how.
- In a handoff from `hsb-ip-def`, reuse facts the def flow already has; if RX count, intent, widths, stream count, and cycle window are given, emit the overlay without re-asking.

## Security Considerations

Pattern creation runs scripts that can modify maps, catalog metadata, and RTL in a live HSB tree. State each command and path and get confirmation first unless the user requested that exact operation. Write exploratory CSVs to an isolated directory. Never splice or hand-edit `packetizer_pkg.sv`; regenerate it with `scripts/generate_fixed_pattern_maps.py` or a verified compatible live generator.

## Live HSB IP Source Policy

Live source is the authority for the checked-out IP; the bundled references describe rev `16'h2609`. Before deriving any enabled field or catalog result, load `references/source-policy.md` and pass its source gate. If live RTL is newer, unknown, or disagrees with the bundled references and its mapping cannot be verified, emit no enabled overlay or SVH block; end the turn with the `packetizer_blocked_state` block defined there.

## Reference Loading

| File | When to load |
|---|---|
| `references/source-policy.md` | Before any enabled output: source gate, live RTL verification, `packetizer_blocked_state` |
| `references/camera-isp-quick-path.md` | Camera or hardware-ISP requests: quick-path questions, Thor caveat, width selection |
| `references/requirement-discovery.md` | Requests the quick path does not resolve: ordered discovery facts |
| `references/packetizer-def-fields.md` | Choosing or explaining fields, index ordering, placeholders, RTL constraints, standalone SVH formatting |
| `references/handoff-contract.md` | Producing `packetizer_profile_overlay` for `hsb-ip-def` |
| `references/static-hardware-integration.md` | Static tradeoff, the **Required software register programming** block |
| `references/add-catalog-pattern.md` | Adding a pattern: procedure, ID assignment, promotion and rollback, failure and result schemas |
| `references/static-pattern-generation.md` | Selector CSV format, map generation, semantic simulation, command forms |
| `references/bandwidth-and-sizing.md` | Repeat expansion, boundaries and tails, padding, frame size, bandwidth, duplication, FIFO |
| `references/packetizer-architecture.md` | Blocks, data flow, clocks, APB registers, runtime-vs-def split |

## Workflow Decision

Classify on two axes:

1. Final output: **Def-Skill Handoff** (always, in a def-file generation context), **Standalone SVH** (direct request for def-file lines), **Explain**, or a pattern-only result.
2. Technical path, which may compose: camera, ISP, CSI-2, RAW10, or RAW12 starts with **Camera / Hardware ISP Quick Path**; a missing static transform runs **Add Catalog Pattern**; sizing, padding, throughput, FIFO, or an expanding transform runs **Bandwidth and Sizing**; a pattern-RAM request gets the runtime-only explanation.

Every path that ends in an enabled overlay, SVH block, or catalog result passes the source gate first; a blocked state ends the turn. Emit only the selected final output, never both an SVH block and an overlay unless the user asks for both. Clarifications, mismatch reports, command disclosures, and authorization requests before verification do not violate the overlay-first rule.

## Camera / Hardware ISP Quick Path

Load `references/camera-isp-quick-path.md` and ask its questions one per turn, skipping supplied facts.

Select the map from `SIF_RX_WIDTH[i]`, not `DATAPATH_WIDTH`. State the bundled pattern's output layout (see **Deriving Fields**) and select mode `2` only after the user confirms that exact layout matches the ISP contract and the width is supported. A different required layout goes to **Add Catalog Pattern**. For a non-ISP consumer that accepts the incoming layout, select build-time bypass `0`; runtime bypass in a mode-2 image leaves the static hardware present, while mode `0` removes it. Other formats or widths go to **Requirement Discovery**. A static result states the FPGA resource benefit and the rebuild cost for new patterns.

After every static recommendation, overlay, or new-pattern result, emit the complete bold **Required software register programming** block from `references/static-hardware-integration.md` with the actual Sensor RX index and pattern ID. Take the ID from `<NAME>_PATTERN_ID` in live `packetizer_pkg.sv`; bundled IDs `1` (RAW10) and `2` (RAW12) apply only to an unmodified rev `16'h2609` catalog. For duplicate copies also set `pack_ctrl[17]` (enable plus duplicate is `0x10020000`). Do not abbreviate the block.

## Requirement Discovery

When the quick path does not resolve the request, load `references/requirement-discovery.md` and collect its facts in order, one question per turn. Stop once the layouts, boundary, widths, RX index, mode, and hardware need are known.

## Deriving Fields

- `SIF_RX_PACKETIZER_EN[i]`: `0` pass-through, `2` static, `1` explicit programmable or legacy, or different data to more than one virtual port.
- `SIF_RX_PCK_PATTERNS[i]`: OR of requested `PKT_*` masks present in live `packetizer_pkg.sv`; `64'h0` at non-static indices. Never invent a symbol. Several masks compile several patterns; `pack_scratch[5:0]` selects one ID at runtime without a rebuild.
- `SIF_RX_VP_COUNT[i]`: mode `1` uses the number of distinct streams; mode `2` uses `1`, or `1 + N` for `N` identical copies of VP0; mode `0` uses `1`.
- `SIF_RX_VP_SIZE[i]`: per-virtual-port width; for an equal contiguous split into `N` ports use `SIF_RX_WIDTH[i] / N` when it is a power-of-two divisor.
- `SIF_RX_SORT_RESOLUTION[i]`: rearrangement granularity in bits; use the stated lane size when legal, or `SIF_RX_WIDTH[i]` to disable sorting for a pure split or copy.
- `SIF_RX_NUM_CYCLES[i]`: input cycles in the manipulation window; `1` for single-cycle operations.
- Disabled entries in a mixed design take the RTL bypass placeholders: VP count `1`, sort resolution `2`, VP size `32`, cycles `1`. These are fill values, not derived settings; an enabled entry uses them only for mode `2` static-ignored fields.

The bundled catalog contains, for widths 8, 16, 32, and 64: `PKT_CSI2_RAW10` (three 10-bit pixels plus two clear bits per 32-bit output word) and `PKT_CSI2_RAW12` (contiguous packed 12-bit pixels, no per-pixel padding). Do not select a pattern because the format name matches; if the output layout differs, run **Add Catalog Pattern** first.

If several profiles remain plausible, ask one question about the distinguishing behavior. If the user cannot supply a required fact, or it stays unanswered after one follow-up, stop and present plain text titled "Partial Discovery Result" listing the plausible profiles, the distinguishing fact, and the offered alternatives (bypass or explanation). Emit no SVH block or overlay in that state. If the user later supplies the fact, resume discovery.

## Output Format

Return one of: a Standalone SVH block, a `packetizer_profile_overlay`, `static_packetizer_catalog_result` or `static_packetizer_failure`, `packetizer_blocked_state`, a "Partial Discovery Result", or an explanation. Field rules:

- The enable array has exactly `SENSOR_RX_IF_INST` entries. If any entry is `2`, emit `SIF_RX_PCK_PATTERNS` with the same number of masks; `HOLOLINK_top` already imports `packetizer_pkg`.
- If any entry is nonzero, emit all four peer arrays at full length; static mode ignores sorter geometry, but `SIF_RX_VP_COUNT` stays meaningful. If every entry is `0`, emit only the enable array.
- Index ordering: arrays are declared `[N-1:0]`, where `N` is `SENSOR_RX_IF_INST`, so the leftmost list element is the highest index and the rightmost is RX0. Overlay lists use the same order. RX0 static with RX1 bypassed is `[0, 2]`.
- Never emit `SENSOR_RX_IF_INST`, `SIF_RX_WIDTH[]`, `DATAPATH_WIDTH`, or other non-packetizer macros.
- Put the explanation after the fenced output.

## Bandwidth and Sizing

Load `references/bandwidth-and-sizing.md` for any transform that changes cadence, inserts clear bits, duplicates output, or enables 64-byte padding. Count the bytes actually on the Sensor RX bus as whole beats (the packetizer ignores input `tkeep`), and report per-boundary, per-frame, and sustained sizes including duplication. Clear bits and padding consume real bandwidth, and expansion can backpressure the source. Use `scripts/calculate_static_packetizer_sizing.py` when numeric inputs are known; if it rejects the boundary, emit no enabled configuration.

## Standalone SVH

1. Gather the required facts and load `references/packetizer-def-fields.md`.
2. Emit one fenced `systemverilog` block with only packetizer localparams, plus `SIF_RX_PCK_PATTERNS` in static mode.
3. Explain which interfaces use packetizer hardware, stream count and width, rearrangement granularity, and cycle window.
4. Note that whole-file validation belongs to `hsb-ip-def` or its `validate_def.py`.

## Def-Skill Handoff

1. Gather only packetizer facts the def flow lacks, then load `references/handoff-contract.md`.
2. Emit the `packetizer_profile_overlay` label and YAML first, with no introductory sentence. Keys: `sif_rx_packetizer_en`; `sif_rx_pck_patterns` when any entry is `2`; `sif_rx_vp_count`, `sif_rx_sort_resolution`, `sif_rx_vp_size`, and `sif_rx_num_cycles` when any entry is nonzero.
3. Explain the settings afterwards; for mode `2` include the resource benefit and build-time limitation. `hsb-ip-def` merges, generates, and validates.

## Add Catalog Pattern

Use this when manipulation is required, the transform passes the static capability gate, and no live catalog entry matches both the input format and output layout. Load `references/add-catalog-pattern.md`, `references/static-pattern-generation.md`, and `references/static-hardware-integration.md`, then follow the procedure in order. Its invariants:

- Confirm the exact layouts including clear bits, the repeat boundary, and every requested width before generating files; never inherit a width from an earlier profile.
- Work in the customer's HSB tree with a staged candidate; never treat an installed skill copy or old prototype workspace as the production source.
- Show paths and planned commands and get confirmation before writing production files.
- Fit each width's schedule in at most 16 rows and simulate at least two complete repeats bit by bit; package `--check` is not semantic verification.
- Assign the next unused ID in `1`–`63` without renumbering; stop if none is free.
- If the live package holds custom patterns whose sources are missing, never replace it; offer the step 9 fallbacks (patch-only deliverable, mode `1`, or confirmed bypass).
- Verify a candidate package in staging with the required tests, elaboration, and sizing, then promote with backup and rollback.
- Emit `static_packetizer_failure` on failure, or `static_packetizer_catalog_result` plus the software register block on success.

## Available Scripts

Run each script with `python3` from the skill directory, through Bash or the host's `run_script()` tool when it exists. `references/static-pattern-generation.md` gives full command forms.

| Script | Purpose | Key arguments |
|---|---|---|
| `scripts/generate_static_packetizer_maps.py` | Known RAW10/RAW12 selector CSVs and the 32-bit RAW14-to-padded-16 map | `--output-dir`, `--format`, `--width` |
| `scripts/generate_custom_static_map.py` | Derive and verify selector CSVs from a field-map specification | `--spec`, `--output-dir` |
| `scripts/print_static_packetizer_schedules.py` | Print the bundled schedules | optional `--format`, `--width` |
| `scripts/generate_fixed_pattern_maps.py` | Render a complete `packetizer_pkg.sv`; refuses to drop existing symbols | `--catalog`, `--map-dir`, `--output`, `--existing-package`, `--check` |
| `scripts/calculate_static_packetizer_sizing.py` | Repeat, boundary, frame, and bandwidth sizing, including zero-filled tail beats | `--catalog`, `--map-dir`, `--pattern`, `--width`, `--input-bytes-per-boundary`; optional frame, rate, padding, and copy flags |

## Explain

Load `references/packetizer-def-fields.md` for fields and `references/packetizer-architecture.md` for architecture or APB behavior. Cite the live `file:line` you inspected, or else the bundled rev `16'h2609` location `top/HOLOLINK_top.sv:1465-1471`. For whole-file legality, state the packetizer-local concern and direct validation to `hsb-ip-def`.

## Troubleshooting

- Sensor RX disabled: emit no packetizer arrays.
- Missing data-shape facts: ask one question about stream count, lane width, cycle window, or ordering.
- Missing static transform: run **Add Catalog Pattern**; do not silently fall back to programmable mode.
- Wrong pixels: compare bypass with the selected pattern and check sensor mode, bit depth, byte order, boundary size, stride, ISP mode, pattern ID, `pack_ctrl[28]`, and `tuser[0]`; call packetization the fix only when evidence shows a layout mismatch.
- Boundary ends mid-repeat: the RTL completes the repeat with zero-filled input beats, so size with `ceil(beats / L)` repeats, not the simple ratio. Name the zero-filled outputs and confirm a tail option from `references/bandwidth-and-sizing.md`.
- Source cannot tolerate backpressure: size the upstream FIFO from a complete boundary burst.

## Examples

- `RX0 is 512 bits and must split each word into four 128-bit virtual streams; RX1 is pass-through.` The static gate fails (VP0 only), so emit Standalone SVH with mode `1` for RX0: enable `{0, 1}`, VP count `{1, 4}`, VP size `{32, 128}`, sort resolution equal to 512 for a contiguous split.
- `hsb-ip-def needs packetizer values. RX0 rearranges 16-bit lanes into four virtual streams; RX1 is pass-through.` Def-Skill Handoff with `sif_rx_packetizer_en: [0, 1]`, `sif_rx_vp_count: [1, 4]`, `sif_rx_sort_resolution: [2, 16]`, and full-length placeholders.
- `My RAW10 camera feeds a hardware ISP. What packetizer settings do I need?` Quick path: ask for `SIF_RX_WIDTH` if unknown, confirm the ISP needs three pixels plus two clear bits per word, then select mode `2` with `PKT_CSI2_RAW10` and the register block.
- `One RX switches between RAW10 and RAW12 at runtime.` Compile both masks and give the writes for IDs `1` and `2` plus bypass.

## Limitations

- No full `HOLOLINK_def.svh` generation or validation, and no pattern-RAM contents in v1.
- Static patterns cannot be added or changed at runtime.
