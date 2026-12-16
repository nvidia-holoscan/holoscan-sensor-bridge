# Add Catalog Pattern Procedure

Use this reference when manipulation is required, the transform passes the static capability gate (a single VP0 output stream, optionally duplicated), and no live static catalog entry exactly matches both the input format and the output layout. Load `static-pattern-generation.md` for selector CSV format and command forms, and `static-hardware-integration.md` for the software register block.

## Procedure

1. If the requested output spreads different data across several virtual ports, stop and apply the static capability gate instead of generating a map.
2. Collect the exact repeating input layout, exact output beat layout including clear bits, repeat boundary, and every requested `SIF_RX_WIDTH`. Distinguish requested widths from widths proven by map simulation and RTL elaboration. Do not inherit one width accidentally from an earlier example.
3. If the user asks for a recommendation, describe a candidate layout as provisional and confirm it against the downstream consumer's interface contract before generating files.
4. Collect the target Sensor RX index, whether 64-byte boundary padding is required, the boundary input-byte size, boundaries per frame/group, rate if bandwidth is needed, and any duplicated output copies.
5. Locate the authoritative live HSB source root and read `packetizer_static.sv`, `packetizer_pkg.sv`, and any existing catalog metadata and selector-map sources. Prefer a path supplied by the user or an HSB repository already established in the conversation.
6. Use a verified compatible live generator when one exists. Otherwise use this skill's path-independent `scripts/generate_fixed_pattern_maps.py`.
7. Treat copied RTL snapshots, exploratory output directories, and old prototype workspaces as read-only examples, not dependencies or production destinations. Never invoke an old standalone `static-packetizer-pattern` workspace. Use bundled tooling from this skill, but create catalog and map sources in the customer's HSB tree.
8. Establish a complete source catalog before replacing an existing package. If the package contains only bundled RAW10/RAW12 symbols, bootstrap their maps and catalog. If it contains additional `PKT_*` symbols, locate and include every corresponding source. The generator refuses to silently drop existing symbols.
9. If existing custom patterns cannot be reconstructed from source maps, do not replace the package and do not splice generated SystemVerilog. Request those sources once. If they remain unavailable, offer these fallbacks and let the user choose one:
   - **Patch-only deliverable:** run steps 11–14 in staging for the new pattern only, then deliver its selector CSVs, catalog entry, and simulation evidence for whoever owns the missing sources to regenerate the package. Until a regenerated package containing `<NAME>_PATTERN_ID` is verified: do not assign a final ID (the live IDs are not fully known), do not emit enabled def fields for the new symbol, and do not give register writes for it.
   - **Programmable mode `1`:** only when the runtime-programmed path meets the requirement; pattern-RAM contents stay outside this skill.
   - **Bypass `0`:** only when the user confirms the consumer can accept the incoming layout.
10. Before running commands or writing production files, show the resolved catalog path, map directory, output package, and planned commands; obtain confirmation unless the user explicitly authorized those exact operations.
11. Model each output bit as `(source_input_beat, source_bit)` or `CLEAR`; derive a monotonic schedule in at most 16 rows for every requested width.
12. Simulate at least two complete repeats with distinguishable source bits and compare every output bit, not only selector ranges, to the user-confirmed semantic layout. `CLEAR` outputs must be `0`. If the user's boundary ends mid-repeat, also check the tail repeat with zero-filled missing beats. Package `--check` is not a substitute for semantic simulation.
13. Assign the next unused pattern ID without renumbering existing IDs. IDs are 6 bits and ID `0` is bypass (`FIXED_PATTERN_BYPASS_ID` in `packetizer_pkg.sv`), so usable IDs are `1` through `63`. If all are occupied, stop and emit `static_packetizer_failure` with `stage: catalog_regeneration` and a `next_action` to remove an unused pattern; never assign an out-of-range ID.
14. Add width-specific selector CSVs and one catalog entry in a staging copy of the catalog and map directory, not in the production sources.
15. Generate a complete candidate package from the staged catalog and maps in the same isolated staging location. Pass the live package through `--existing-package` so the drop guard checks production symbols even though `--output` names the candidate. Never hand-edit or textually append to either package.
16. Confirm the candidate contains `<NAME>_PATTERN_ID`, `PKT_<NAME>`, every requested width map, a `fixed_pattern_map` case, and the corresponding `FIXED_PATTERN_ALL_MASK` bit.
17. If project policy for unit tests and RTL elaboration is not already known, ask whether each is required; if the user does not know, treat both as required. Run `--check` on the candidate, then repository tests and width-specific `packetizer_static` elaboration in a disposable worktree or other setup that can install the candidate without risking the production package.
18. Run **Bandwidth and Sizing** for the candidate pattern with the user's boundary parameters. If the boundary ends mid-repeat and the user has not confirmed a tail option, or if sizing cannot be completed, do not promote; emit `static_packetizer_failure` with `stage: sizing_verification`. Passing sizing does not permit enabled def fields; a generated candidate still needs step 19 first.
19. Promote only after every required check and sizing pass, as one transaction:
    1. Copy the live `packetizer_pkg.sv`, the catalog, and every selector CSV that will be overwritten into a backup directory beside the staging directory. Record every staged path that does not yet exist in production.
    2. Copy the staged catalog, selector CSVs, and candidate package over the production files.
    3. Run `--check` against the promoted production sources and confirm the live package contains `<NAME>_PATTERN_ID`.
    4. If any write or check fails, restore every backed-up file, delete every newly created path recorded in step 1, and rerun `--check`. Emit `static_packetizer_failure` with `stage: promotion` and `production_package_changed: false` when the restore check passes, or `unknown` when it does not.
    5. After a successful promotion, delete the backup and staging directories.

On any failure before promotion, never touch production sources. Discard the staging directory, except for the patch-only deliverable: keep its verified CSVs, catalog entry, and evidence, and list their paths in `staged_artifacts`. Report catalog generation, semantic simulation, package check, tests, elaboration, sizing, and promotion as separate statuses; never imply an unavailable simulator passed.

## Failure handling

- Missing original sources for existing custom catalog symbols (`stage: missing_source_catalog`): request the complete catalog and selector CSVs. If they are unavailable, abort replacement and emit `static_packetizer_failure` with `status: failed`, `production_package_changed: false`, and a `next_action` naming the step 9 fallback the user chose. For the patch-only deliverable, list the staged files under `staged_artifacts`.
- Boundary ends mid-repeat (`stage: sizing_verification`): the hardware completes the final repeat with zero-filled input beats (see `bandwidth-and-sizing.md`, **Partial repeats (tails)**). Simulate that case for the new pattern and confirm a tail option with the user. If the user does not confirm one, do not promote. Do not invent tail maps.
- No schedule fits 16 rows or 15 history cycles (`stage: schedule_limit_violation`): report the violated limit and retry only with a user-approved narrower supported-width set, a smaller repeat, or multiple independently selectable patterns. Otherwise report the transform as unsupported by static mode and offer programmable mode `1` when the runtime-programmed path meets the requirement.
- Script, package check, unit test, semantic simulation, or available elaboration failure: stop, preserve the original production package, report the failed command and evidence, and require correction before retrying. Do not emit `static_packetizer_catalog_result` or enabled def fields.
- Missing tool or simulator: use an equivalent verified repository tool if available; otherwise mark that check `unavailable`. Never convert `unavailable` into `passed`, and do not claim production readiness when a project-required check was unavailable.

On failure, emit `static_packetizer_failure` instead of the success result:

```yaml
stage: missing_source_catalog | schedule_limit_violation | semantic_simulation | catalog_regeneration | package_check | unit_tests | rtl_elaboration | sizing_verification | promotion
status: failed | unavailable
candidate_package: "<staged path, if created>"
production_package_changed: false | true | unknown   # re-read the live package; use unknown only if it cannot be verified
evidence: "<failed command, error, or missing required tool>"
next_action: "<specific correction or environment needed>"
staged_artifacts: []   # optional; verified patch-only files for missing_source_catalog
```

## Success result

For a pattern-only request, return this result only after every required check and production promotion pass. `unavailable` is allowed only for a check that project policy marks optional; otherwise emit `static_packetizer_failure`.

`static_packetizer_catalog_result`

```yaml
pattern_name: CSI2_EXAMPLE
pattern_id: 3
mask_symbol: PKT_CSI2_EXAMPLE
supported_sif_rx_widths: [8, 16, 32, 64]
input_layout: "<verified input layout>"
output_layout: "<verified output layout>"
generated_files:
  - "<selector CSV>"
  - "packetizer_pkg.sv"
verification:
  selector_simulation: passed
  catalog_regeneration: passed
  package_check: passed
  unit_tests: passed | unavailable
  rtl_elaboration: passed | unavailable
  sizing_verification: passed
  production_promotion: passed
sizing:
  input_bytes_per_boundary: <bytes>
  output_bytes_per_boundary: <bytes>
  output_bytes_per_frame_or_group: <bytes>
  aggregate_output_bits_per_second: <rate or unknown>
```

In a Def-Skill Handoff context, consume the verified `mask_symbol` in `sif_rx_pck_patterns` and continue to `packetizer_profile_overlay`. For a direct request for def-file lines, use the verified symbol in the Standalone SVH block instead. In every case, follow the result with the bold **Required software register programming** block using the assigned pattern ID.
