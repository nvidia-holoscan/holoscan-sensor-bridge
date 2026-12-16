---
name: hsb-ip-create-top
description: Create or explain fixed-format HSB FPGA_top.sv wrappers from validated HOLOLINK_def.svh files. Do not use for def generation or validation.
license: Apache-2.0
compatibility: Targets HSB IP rev 2609. HSB IP rev 2606 has a different SPI o_spi_oen shape. Prefer live source for locally modified or other HSB IP revisions. Designed to work standalone or as a companion to hsb-ip-def.
allowed-tools: Read Write
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  version: "0.2.5"
  team: holoscan
  domain: fpga
  vendor: nvidia
  tags:
    - holoscan
    - hsb
    - fpga
    - top-level
    - systemverilog
  languages:
    - systemverilog
  artifact: FPGA_top.sv
  source-artifact: HOLOLINK_def.svh
  hsb-ip-version: "2609"
---

# HSB IP Create Top Skill

## Purpose

Create a fixed-format SystemVerilog top-level scaffold that instantiates `HOLOLINK_top` and declares the HSB-facing signals required by a validated `HOLOLINK_def.svh`.

This skill owns only the top-level scaffold around the HSB IP:

- SPDX/Apache license header
- `HOLOLINK_def.svh` include
- `FPGA_top` module shell
- HSB-facing signal declarations
- `HOLOLINK_top` instantiation
- comments/TODOs for top-level integration

Use `hsb-ip-def` for `HOLOLINK_def.svh` generation and validation. Do not create or validate the defs file here.

## Prerequisites

- A validated `HOLOLINK_def.svh` path or pasted file content is required before generating `FPGA_top.sv`.
- Live `HOLOLINK_top.sv` source is preferred for port extraction. Bundled references describe the verified rev `2609` shape and identify the rev `2606` SPI difference.
- The user must provide or accept the output path when writing a scaffold file.
- The `hsb-ip-def` skill must be available to create or validate the defs file when the user does not already have a validated one.

## Inputs

- Required: a validated `HOLOLINK_def.svh`, given as a path or pasted content.
- Optional: an HSB IP source root containing `top/HOLOLINK_top.sv`, and the target revision.
- Optional: an output path, defaulting to `FPGA_top.sv`.
- Optional, in a handoff: the profile and source-root context from `hsb-ip-def`.

## Instructions

- Require a validated `HOLOLINK_def.svh` before creating `FPGA_top.sv`. If the user does not have one, invoke or direct them to `hsb-ip-def` first.
- Treat live `HOLOLINK_top.sv` as the source of truth for ports, directions, macro gates, and HSB IP revision-specific behavior whenever it is available.
- First classify the request as Standalone Create Top, Def-Skill Handoff, or Explain. Load only the references required for that workflow and do not re-read the same reference just to reconfirm formatting.
- Use `references/fixed-format.md` as the baked formatting and naming style. Do not inspect example top-level files just to confirm formatting during normal generation.
- Emit a fixed-format scaffold, not a complete project top. Because the surrounding design is unknown, the generated `FPGA_top` module normally has no top-level ports.
- Derive active signal groups from the validated defs file. Do not connect ports that are absent from `HOLOLINK_top` under the active macro set.
- Preserve `HOLOLINK_top` port shapes exactly: keep packed vector widths before the signal name and unpacked interface-array dimensions after the signal name.
- When using the bundled rev `2609` reference, still preserve the signal shapes in `references/fixed-format.md`, including unpacked arrays for multi-interface `*_tdata`, `*_tkeep`, and `*_tuser` buses and the APB shape documented there.
- In rev `2609`, `i_*_clk` ports are inputs driven by the wrapper and matching `o_*_rst` ports are resets driven by HSB; with live source, take directions from the declaration. In particular, connect `.i_apb_clk(apb_clk)` and `.o_apb_rst(apb_rst)`; there is no `o_apb_clk`.
- Declare `sif_event` and `sw_sen_rst` with the live `HOLOLINK_top.sv` widths; for rev `2609` and the bundled reference these are 16 and 32 bits. If live source differs, use the live widths and note the difference in the summary. Preserve per-SPI-instance unpacked dimensions, including the rev `2609` four-bit `o_spi_oen` shape.
- Document GPIO direction as `0 = drive output`, `1 = input/high-Z`. Do not describe `gpio_dir` as output-active-high.
- Document that the verified RTL resets the software reset control register to 0 but drives `o_sw_sen_rst = ~control`, so the 32 output pins reset to 1. A directly connected active-low sensor reset is therefore deasserted at reset; verify live-source polarity before adapting it.
- Use sensor-agnostic language. Say "sensor data", "sensor interface", and "stream"; use camera-specific language only after the user says the design is camera-specific.
- Ask one plain-language question per turn when information is missing. Keep source-selection questions as plain-language prompts rather than radio buttons, structured choices, or multi-question prompts.
- Do not invent project-specific integration details. Leave concise TODO comments where the surrounding design must connect to HSB.
- For packetizer comments in `FPGA_top.sv`, use generic wording such as "data manipulation behavior".
- In final summaries, include the defs validation/source status, the port-map source used, and the emitted HSB signal groups. Do not enumerate what is outside the scaffold's scope. Use only this generic note: "This file is a reference/template for hooking up top-level signals and companion IP to the HSB IP."

## Live HSB IP Source Policy

Live `HOLOLINK_top.sv` is the authority for the checked-out IP; the bundled port map is verified only for rev `2609`. Load `references/source-policy.md` for the known roots, revision checks, and the plain-language source question. This skill has no directory-search tool: use `Read` on `top/HOLOLINK_top.sv` under a user-supplied root, the workspace root, and each known root, and do not scan elsewhere.

Decide the port source this way:

- Readable live source: read the revision and the module declaration, and take every port name, direction, width, order, and gate from it.
- No readable source and rev `2609` or no stated revision: use the bundled rev `2609` reference and say so. A file that exists but cannot be read counts as unavailable.
- No readable source and rev `2606` or another revision: ask for that checkout; do not generate from the bundled map.
- The user already authorized the bundled fallback and the revision is `2609` or unstated: try the reads above once, then use the bundled reference; the source question is already answered. Authorization never overrides the rule for rev `2606` or another revision.

## Reference Loading

Load only the reference needed for the user's task:

| File | When to load |
|---|---|
| `references/source-policy.md` | Finding live HSB IP source, handling unknown revisions, or deciding source/reference precedence |
| `references/fixed-format.md` | Generating or explaining the fixed `FPGA_top.sv` scaffold format |
| `references/handoff-contract.md` | Standalone prerequisite handling or def-skill handoff behavior |

## Workflow Decision

1. If invoked by `hsb-ip-def` after a successful defs generation/validation, use **Def-Skill Handoff**.
2. If the user directly asks to create `FPGA_top.sv`, instantiate `HOLOLINK_top`, or make a top-level wrapper, use **Standalone Create Top**.
3. If the user asks about revision handling, port groups, or why a signal appears, use **Explain**.

## Standalone Create Top

Use this when the user invokes this skill directly.

Steps:

1. Ask for the path to a validated `HOLOLINK_def.svh`, or accept pasted content. If the user does not have a defs file, stop and direct them to `hsb-ip-def` to create and validate it first.
2. If validation status is unknown, invoke or direct the user to `hsb-ip-def` validation. Do not proceed from an unvalidated defs file.
3. Try `Read` on `top/HOLOLINK_top.sv` under the roots in `## Live HSB IP Source Policy`. If none is readable and the port source is still undecided by that section's rules (the revision is unknown, or the user has not authorized the bundled rev `2609` fallback), ask the source question from `references/source-policy.md`. Do not show path options as radio buttons.
4. Load `references/source-policy.md` and `references/fixed-format.md`.
5. Derive the active macro set from the validated defs file.
6. Derive or verify `HOLOLINK_top` port groups from live source when available.
7. Produce `FPGA_top.sv` in the fixed format in memory; do not write it yet.
8. Check the in-memory scaffold: every connected port exists in the live or bundled `HOLOLINK_top` declaration with the same direction and shape, every emitted group matches an active defs macro, and no gated-off port is connected. Fix each mismatch in place: rename the connection to the declared port, change the wire to the declared direction and packed/unpacked shape, or remove a connection that its macro gates off. Then re-check once; do not iterate further. If a mismatch remains, remove that connection and name it in the summary. If a port cannot be resolved, omit it and name it in the summary, unless an active defs macro requires it and the bundled rev `2609` reference does not list it; in that case ask once for live source. If the user cannot supply it, omit the port, name it and its macro in the summary, and mark the scaffold incomplete for that macro.
9. Write the checked scaffold. Default filename is `FPGA_top.sv` unless the user provides a path. If the destination already exists, ask before overwriting it; if the user declines, return the scaffold as a fenced block and say the file was not written. If `Write` fails, report the failure and return the scaffold as a fenced block; never say the file was written.
10. Explain that the result is an HSB integration scaffold. Use the generic reference/template note in `## Instructions`; do not enumerate what is outside the scaffold's scope.

## Def-Skill Handoff

Use this when `hsb-ip-def` has just completed a validated `HOLOLINK_def.svh` and the user chooses to create a matching top-level scaffold.

Steps:

1. Accept the validated defs file path/content and any known profile/source-root context from `hsb-ip-def`.
2. Do not re-ask for defs-file decisions already completed by the def skill.
3. Ask only for missing top-generation facts, such as output path or HSB IP source root when needed. If source root is missing, ask the source question from `references/source-policy.md` unless the user already authorized bundled known-rev fallback; do not use radio buttons or structured choices.
4. Load `references/handoff-contract.md` and `references/fixed-format.md`, plus `references/source-policy.md` when step 3 needs the source question.
5. Generate the fixed-format `FPGA_top.sv` scaffold in memory from the active defs macros and live `HOLOLINK_top.sv` when available.
6. Run the same check as Standalone step 8, with the same omission rule, then write it following Standalone step 9.
7. Return a concise summary of which HSB signal groups were emitted, then use the generic reference/template note in `## Instructions`. Do not enumerate what is outside the scaffold's scope.

## Explain

Use this when the user asks why a port or signal group appears, how macro settings affect the top scaffold, or how the skill handles IP revisions.

Steps:

1. For port questions, prefer live `HOLOLINK_top.sv` when available. Otherwise load `references/fixed-format.md`.
2. For HSB IP revision/source questions, load `references/source-policy.md`.
3. For defs-file macro questions, first state which scaffold signal groups the macro emits or omits, then defer detailed macro semantics to `hsb-ip-def`.

## Troubleshooting

- Missing or unvalidated defs file: stop before generation and send the user to `hsb-ip-def` validation.
- HSB IP revision other than `2609` or `2606`: require live source for generation, state that the bundled port map is not authoritative, and extract the checked-out declaration rather than assuming rev `2609` compatibility.
- Port missing under the active macro set: omit that connection and name the def macro that disabled the signal group in the final summary's list of emitted and omitted groups (for example, "Sensor TX omitted: `SENSOR_TX_IF_INST` undefined").

## Examples

- `Use hsb-ip-create-top to create an FPGA_top.sv scaffold from my validated HOLOLINK_def.svh. Use the bundled rev 2609 port reference if no HSB IP source checkout is obvious.` Treat as Standalone Create Top, require the validated defs file, load `references/source-policy.md` and `references/fixed-format.md`, use bundled rev `2609` ports after trying the known root paths with `Read`, and report the defs status, port-map source, and emitted signal groups.
- `Create a top-level FPGA_top.sv wrapper for HSB, but I do not have a HOLOLINK_def.svh yet.` Stop before generation, direct the user to `hsb-ip-def`, and ask for a validated defs file path or content before proceeding.
- `Why does the generated FPGA_top.sv include different HSB signal groups depending on my HOLOLINK_def.svh macros?` Treat as Explain, say that validated defs macros gate the HSB-facing signal groups and that the live `HOLOLINK_top.sv` port map wins when available; defer detailed macro semantics to `hsb-ip-def`.

## Limitations

- Do not generate `HOLOLINK_def.svh`.
- Do not validate full `HOLOLINK_def.svh` files.
- Do not generate project-specific integration outside the HSB-facing scaffold.
- Do not infer signal meanings, polarity, sources, or behavior outside the HSB port map.
- Do not copy example project logic into the scaffold unless the user explicitly requests project-specific adaptation.
