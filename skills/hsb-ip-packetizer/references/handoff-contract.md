# Packetizer Handoff Contract

Use this reference when emitting output from `hsb-ip-packetizer`.

## Modes

There are two output modes:

- **Standalone SVH**: for a user adding lines to an existing or new `HOLOLINK_def.svh`.
- **Def-skill overlay**: for `hsb-ip-def`, which consumes flat YAML keys and continues full-file generation and validation.

Do not mix both modes in the same answer unless the user explicitly asks for both.

## Standalone SVH Contract

Use `references/packetizer-def-fields.md` as the canonical source for standalone SVH output formatting examples.

Emit one fenced `systemverilog` block containing only packetizer localparams and the `SIF_RX_PCK_PATTERNS` macro when static mode is used. Do not emit `SENSOR_RX_IF_INST`, `SIF_RX_WIDTH[]`, package imports, or non-packetizer macros.

After the block, explain how the emitted settings map to the user's data description. Keep this explanation after the fenced block so the block is easy to copy or consume.

End with a short validation note:

`Run full-file validation with hsb-ip-def after inserting this into HOLOLINK_def.svh.`

## Def-Skill Overlay Contract

When invoked by `hsb-ip-def`, emit a labeled YAML overlay and no standalone SVH block. Put the overlay first, then add a concise explanation of what the settings allow for the user's input data and manipulation needs.

Label line:

`packetizer_profile_overlay`

All-disabled output:

packetizer_profile_overlay
```yaml
sif_rx_packetizer_en: [0, 0]
```

List order: every list runs from the highest RX index on the left to RX0 on the right, because `hsb-ip-def` emits them verbatim into arrays declared `[N-1:0]`, where `N` is `SENSOR_RX_IF_INST`. See the index-ordering rule in `packetizer-def-fields.md`.

Explicit programmable/legacy mixed output (RX2, RX1, RX0):

packetizer_profile_overlay
```yaml
sif_rx_packetizer_en: [1, 0, 1]
sif_rx_vp_count: [4, 1, 2]
sif_rx_sort_resolution: [16, 2, 32]
sif_rx_vp_size: [128, 32, 256]
sif_rx_num_cycles: [1, 1, 3]
```

Static output, with RX1 bypassed and RX0 using `PKT_CSI2_RAW10`:

packetizer_profile_overlay
```yaml
sif_rx_packetizer_en: [0, 2]
sif_rx_pck_patterns:
  - "64'h0"
  - "PKT_CSI2_RAW10"
sif_rx_vp_count: [1, 1]
sif_rx_sort_resolution: [2, 2]
sif_rx_vp_size: [32, 32]
sif_rx_num_cycles: [1, 1]
```

Explicit programmable/legacy uniform output:

packetizer_profile_overlay
```yaml
sif_rx_packetizer_en: [1, 1]
sif_rx_vp_count: [4, 4]
sif_rx_sort_resolution: [16, 16]
sif_rx_vp_size: [128, 128]
sif_rx_num_cycles: [1, 1]
```

The def skill merges these keys into the profile used by `scripts/generate_def.py`. It remains responsible for:

- reconciling with the full design profile,
- emitting the final `HOLOLINK_def.svh`,
- running the full def validator,
- reporting any whole-file errors or warnings.

The explanation may describe:

- which RX interfaces are pass-through and which instantiate packetizer hardware,
- how `sif_rx_vp_count` maps to the requested virtual streams,
- how `sif_rx_vp_size` maps to each stream's width/size,
- how `sif_rx_sort_resolution` maps to the data-rearrangement granularity or disables sorting when equal to the RX width,
- how `sif_rx_num_cycles` maps to the stated single-cycle or multi-cycle manipulation window,
- that disabled-interface peer entries are placeholders ignored by the RTL.
- which static catalog mask is compiled for each mode-2 interface;
- that static patterns are build-time artifacts and runtime software only selects a compiled ID or bypass.

## Catalog Pattern Result

When a requested static transform is missing, complete the pattern workflow before emitting an overlay. For a pattern-only request, return `static_packetizer_catalog_result` with the verified name, ID, `PKT_*` mask symbol, supported widths, layouts, generated files, and verification status. For a def-skill handoff, consume that verified mask symbol in `sif_rx_pck_patterns`.

After any overlay containing mode `2`, append the bold **Required software register programming** block from `static-hardware-integration.md`. Use the selected catalog ID, actual Sensor RX index, effective register addresses, and complete 32-bit values. Keep the overlay first so `hsb-ip-def` can consume it.

If the selected transform expands the stream, inserts clear bits, duplicates output, or enables 64-byte boundary padding, append a separate sizing summary after the software block. Include repeat expansion and any boundary/frame/bandwidth values that can be derived from confirmed inputs. This summary is design guidance, not an additional overlay key.

## Placeholder Rule

When any interface is enabled and another is disabled, still emit every peer list at full length, with the bypass placeholders from the "Disabled Entries" table in `packetizer-def-fields.md` at each disabled index. The static example above shows the result for RX1 disabled.
