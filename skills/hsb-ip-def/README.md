# `hsb-ip-def` — HSB IP `HOLOLINK_def.svh` Skill

An Agent Skill following the [agentskills.io specification](https://agentskills.io/specification) for generating, validating, and explaining `HOLOLINK_def.svh` configuration headers for the NVIDIA Holoscan Sensor Bridge (HSB) FPGA IP.

This skill is **self-contained**: drop the `hsb-ip-def/` directory into any repo and it works without external example files or HSB IP source access at runtime.

## What this skill provides

- **Validator** (`scripts/validate_def.py`) — lints a `HOLOLINK_def.svh` against the rules in `references/validation-rules.md`. Emits structured JSON or human-readable text.
- **Generator** (`scripts/generate_def.py`) — emits a valid `HOLOLINK_def.svh` from one of 6 archetypes plus a YAML/JSON profile of overrides. Refuses to emit if the result fails validation.
- **Comparer** (`scripts/compare_defs.py`) — semantic diff between two `HOLOLINK_def.svh` files; ignores whitespace, comments, and equivalent syntactic forms.
- **References** (`references/*.md`) — authoritative per-macro spec, validation rule catalog, archetype samples, init_reg cookbook, port map, and advanced-macro coverage.
- **Bundled example metadata** (`assets/metadata/*.json`) — anonymized records used to maintain the example library.
- **`SKILL.md`** — the entrypoint the assistant reads when this skill activates. Contains the trigger phrases and workflow definitions.

## Quick start

```bash
# Validate an existing file
scripts/validate_def.py path/to/HOLOLINK_def.svh --text

# Generate a new file from an archetype
scripts/generate_def.py --archetype mid-bandwidth-baseline \
    --profile my-profile.yaml -o HOLOLINK_def.svh

# Diff two files semantically
scripts/compare_defs.py a.svh b.svh --text
```

The 6 archetypes:

- `high-bandwidth-single-sensor` — ≥200 MHz HIF, 512+ bit datapath, dual host
- `mid-bandwidth-baseline` — 64-bit datapath, dual host, 156.25 MHz HIF
- `gigabit-baseline` — 8-bit host @ 125 MHz (1 GbE), single sensor each direction
- `minimal-gateway` — 1 sensor, 1 host, no TX, 1500 MTU
- `ultra-minimal` — 8-bit datapath, TX-only
- `very-high-speed` — 322 MHz HIF, 512-bit datapath, single sensor

## Requirements

- Python >= 3.9
- `PyYAML` (system-installed in the original build environment; otherwise `pip install pyyaml`)

## Repository layout

```
hsb-ip-def/
├── SKILL.md                # entrypoint — frontmatter + 3 workflows
├── README.md               # this file
├── references/             # authoritative reference docs (loaded on demand)
├── assets/metadata/        # bundled anonymized example records + stats
└── scripts/                # validator, generator, comparer + lib/
```

## Example metadata

The bundled `assets/metadata/corpus.json` and
`assets/metadata/corpus-stats.json` are static, anonymized maintenance data.
Runtime skill usage never reads source project files to rebuild them. Refresh
these snapshots only through the team's reviewed offline maintenance process;
do not use their value frequencies as user guidance.

## Documentation

| File | Purpose |
|---|---|
| [SKILL.md](SKILL.md) | Skill entrypoint — workflow definitions and trigger phrases |
| [references/macro-reference.md](references/macro-reference.md) | Authoritative per-macro spec with RTL line citations |
| [references/validation-rules.md](references/validation-rules.md) | Stable rule IDs (HD-Exxx/Wxxx/Ixxx) emitted by the validator |
| [references/archetypes.md](references/archetypes.md) | 6 archetypes with synthetic sample defs |
| [references/init-reg-cookbook.md](references/init-reg-cookbook.md) | `init_reg[]` address-space conventions and templates |
| [references/top-port-map.md](references/top-port-map.md) | `HOLOLINK_top` ports grouped by gating macro |
| [references/advanced-macros.md](references/advanced-macros.md) | Advanced IP macros (CDC tightening, RAM overrides, feature disables) |

The public HSB user-guide baseline and its precedence rule are in [references/macro-reference.md](references/macro-reference.md).

## License

Apache-2.0.
