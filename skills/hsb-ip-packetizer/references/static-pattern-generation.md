# Static Selector-Map Generation

## Selector format

Compact CSV maps use:

```text
pattern_row,output_bit,input_cycle,input_bit
```

- `pattern_row`: one static schedule/output step.
- `output_bit`: bit within the output Sensor RX-width word.
- `input_cycle`: `0` for newest buffered input beat, `1` for one beat older, and so on.
- `input_bit`: selected bit in that buffered beat.
- `CLEAR`: drive zero instead of selecting a source bit.

These files are selector maps, not programmable packet-RAM images.

## Supplied output conventions

RAW10:

```text
bits [9:0]   = pixel0[9:0]
bits [19:10] = pixel1[9:0]
bits [29:20] = pixel2[9:0]
bits [31:30] = CLEAR
```

RAW12:

```text
output stream = pixel0[11:0], pixel1[11:0], pixel2[11:0], ...
```

RAW12 is truly packed and has no per-pixel padding. A request for padded RAW12 is a different pattern even though the source format is also RAW12.

The bundled map generator also supports an opt-in 32-bit RAW14 transform whose output is two `{2'b0, pixel[13:0]}` lanes per 32-bit word. It is not included in the baseline catalog automatically; add it only after confirming that exact downstream layout.

## Known schedules

| Format | Width | Rows | Input beats | Catalog `NUM_CYCLES` |
|---|---:|---:|---:|---:|
| RAW10 | 64 | 16 | 15 | 3 |
| RAW10 | 32 | 16 | 15 | 4 |
| RAW10 | 16 | 16 | 15 | 5 |
| RAW10 | 8 | 16 | 15 | 7 |
| packed RAW12 | 64 | 3 | 3 | 3 |
| packed RAW12 | 32 | 3 | 3 | 3 |
| packed RAW12 | 16 | 3 | 3 | 4 |
| packed RAW12 | 8 | 3 | 3 | 7 |
| RAW14 padded to 16 | 32 | 8 | 7 | 3 |

These are the values preserved by the authoritative rev-2609 catalog and generated package. The map-derivation helper can prove a smaller selector-history span for some RAW12 widths, but that does not authorize changing production catalog metadata. Preserve the live catalog's `NUM_CYCLES` when regenerating an existing pattern. Earlier span-only estimates are insufficient because they can ignore dependencies across repeat boundaries.

## Generation algorithm

1. Express every desired output bit as an absolute source-stream bit or `CLEAR`.
2. Convert each source bit to `(source_beat, source_bit)` for a target width.
3. Determine the source-beat range required by each output row.
4. Search monotonic current-beat schedules with no more than 16 rows.
5. Require every row's source beats to fit:

   ```text
   0 <= current_beat - source_beat < history_cycles
   ```

6. Emit `input_cycle = current_beat - source_beat`.
7. Simulate at least two consecutive repeats, not only the first repeat.
8. Compare every simulated output bit to the user-confirmed semantic mapping. Selector-range validation alone cannot prove pixel/field ordering.

## Adding a catalog pattern

Follow `add-catalog-pattern.md` for the procedure. This file owns only the selector format, generation algorithm, catalog metadata, and command forms it references. If no valid schedule fits the 16-row limit, stop instead of emitting a partial pattern.

Report each verification stage as `passed`, `failed`, or `unavailable`. An unavailable optional simulator remains `unavailable`, never `passed`; if project policy requires that check, the pattern remains blocked pending that environment.

## Catalog metadata

The package generator consumes JSON with a `patterns` list. Each entry contains:

- `key`: lowercase filename prefix, such as `raw10`;
- `id`: stable runtime ID from 1 through 63;
- `name`: uppercase SystemVerilog symbol stem, such as `CSI2_RAW10`;
- `ld_arr`: one integer/hex string shared by all widths, or an object keyed by width;
- `latency`: integer or object keyed by width;
- `widths`: object mapping each supported `SIF_RX_WIDTH` to its `NUM_CYCLES`.

For key `example` and width `32`, the corresponding source file is `example_32b_sort_select_map.csv`.

To update an existing pattern, retain its `id`, `key`, and `name`, replace only the verified metadata/map sources that changed, and regenerate the complete package. To add a pattern, append an entry with the next unused ID and add all declared width maps. To create a package from scratch, begin with `scripts/fixed_pattern_catalog.json`, generate the known RAW10/RAW12 maps, then add any verified customer patterns before generation.

After generation, use `bandwidth-and-sizing.md` to derive repeat expansion from `LD_ARR`, map row count, and `SIF_RX_WIDTH`. A bit-correct map may still exceed downstream line/record bandwidth.

## Live-source and write boundary

Do not describe a catalog as live until the checked-out HSB source and generated `packetizer_pkg.sv` have been located and inspected.

The following are not production destinations:

- copied packetizer RTL or documentation snapshots;
- exploratory output directories;
- an older standalone static-packetizer prototype.

The bundled scripts and baseline catalog are executable tooling. Do not modify the installed skill to satisfy a customer request; create or update catalog/map sources in the customer's HSB source tree and point the bundled generator at those paths.

If an existing `packetizer_pkg.sv` contains symbols beyond bundled RAW10/RAW12, locate the complete catalog entries and CSV source maps for those patterns before replacement. The generator refuses to drop existing `PKT_*` symbols by default. This guard can only check names; preserving IDs, widths, and behavior still requires the original source catalog and maps. Do not use `--allow-drop-patterns` during normal updates.

Before production generation:

1. Confirm the downstream consumer's exact output contract, not only a proposed convenient layout.
2. Ask which `SIF_RX_WIDTH` values the FPGA build must support; do not inherit one width accidentally from an earlier def example.
3. Show the resolved production paths and planned commands before writing unless those exact operations were already authorized.

An isolated CSV is only an exploratory artifact. Generate one without live catalog integration only when the user explicitly asks for exploration, and label it as non-production output.

## Bundled scripts

For a custom repeating field map, create a customer-owned JSON specification:

```json
{
  "key": "field_shuffle",
  "input_repeat_bits": 32,
  "output_repeat_bits": 32,
  "widths": [32],
  "fields": [
    {"output_high": 31, "output_low": 24, "source_high": 15, "source_low": 8},
    {"output_high": 23, "output_low": 16, "source_high": 31, "source_low": 24},
    {"output_high": 15, "output_low": 8, "source_high": 7, "source_low": 0},
    {"output_high": 7, "output_low": 0, "source_high": 23, "source_low": 16}
  ]
}
```

Fields use explicit inclusive bit ranges. Add `"clear": true` instead of source ranges for zero-filled output bits. For each requested width, the tool derives a repeat-aligned schedule, enforces the 16-row limit, writes a selector CSV, and verifies two semantic repeats. Verification simulates the emitted selectors with the `LD_ARR` cadence on uniquely labelled input bits. It compares every output bit, including `CLEAR` bits, which must be zero, with values computed directly from the spec fields, so a mapping or schedule error cannot verify itself:

The `key` becomes part of a generated filename and must match `^[a-z][a-z0-9_]*$`. The generator rejects path separators, `..`, leading dots, uppercase characters, and other unsafe names before creating the output directory.

```bash
python3 scripts/generate_custom_static_map.py \
  --spec <mapping.json> \
  --output-dir <customer-map-directory>
```

The emitted JSON reports `ld_arr`, `latency`, `num_cycles`, rows, input beats, and schedule for the catalog entry. If hardware pipeline requirements demand a specific starting beat, add `"startup_input_beat": {"32": 1}` and verify with RTL elaboration. Do not treat semantic simulation as a replacement for width-specific RTL tests.

Generate known RAW10/RAW12 selector CSVs:

```bash
python3 scripts/generate_static_packetizer_maps.py \
  --output-dir <directory> --format all --width all
```

Generate the opt-in 32-bit RAW14-to-padded-16 selector CSV:

```bash
python3 scripts/generate_static_packetizer_maps.py \
  --output-dir <directory> --format raw14 --width 32
```

Print schedules:

```bash
python3 scripts/print_static_packetizer_schedules.py
```

Create a staged complete package while checking that it preserves live symbols:

```bash
python3 scripts/generate_fixed_pattern_maps.py \
  --catalog <catalog.json> \
  --map-dir <selector-map-directory> \
  --existing-package <hsb-source>/packetizer/packetizer_pkg.sv \
  --output <staging-directory>/packetizer_pkg.sv.candidate
```

Verify that rerunning generation produces the candidate exactly:

```bash
python3 scripts/generate_fixed_pattern_maps.py \
  --catalog <catalog.json> \
  --map-dir <selector-map-directory> \
  --existing-package <hsb-source>/packetizer/packetizer_pkg.sv \
  --output <staging-directory>/packetizer_pkg.sv.candidate \
  --check
```

Run required tests against that candidate in a disposable worktree or equivalent isolated checkout. After they pass, show and obtain authorization for the final atomic promotion path; replace the live package with the candidate without an intermediate partial write.

`scripts/fixed_pattern_catalog.json` is the baseline RAW10/RAW12 catalog. The map generator reproduces those production CSVs and the tested 32-bit RAW14 padded-layout CSV. For another format, add semantically verified width-specific CSVs and metadata to a customer-owned catalog, then regenerate the package. The package generator is format-agnostic; arbitrary map derivation remains format-specific and must be proved with a two-repeat semantic simulation.
