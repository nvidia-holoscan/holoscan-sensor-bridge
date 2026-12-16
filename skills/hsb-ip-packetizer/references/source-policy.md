# Live HSB IP Source Policy

Use this reference before emitting any enabled packetizer configuration or catalog result, and whenever live RTL might differ from the bundled rev `16'h2609` references.

## Source authority

Live HSB IP source is the authority for the checked-out IP. The bundled references describe HSB IP rev `16'h2609`, whose `HOLOLINK_BACKWARD_COMPAT_REV` is `16'h2603`.

## Source gate

Before deriving enabled fields, confirm exactly one of these:

1. A live HSB IP source root has been read and verified with the steps below.
2. The user targets unmodified rev `16'h2609` and no live source is available; use the bundled references and say so.
3. The user supplied a target revision; if it is not `16'h2609` and no live source is available, ask for a checkout.

If none holds, ask for the target revision and do not emit enabled fields.

## Verifying live source

1. Read `HOLOLINK_top.sv` plus the packetizer RTL files:
   - `<hsb-ip-root>/top/HOLOLINK_top.sv`
   - `<hsb-ip-root>/packetizer/packetizer_top.sv`
   - `<hsb-ip-root>/packetizer/packetizer.sv`
   - `<hsb-ip-root>/packetizer/packetizer_static.sv`
   - `<hsb-ip-root>/packetizer/packetizer_pkg.sv`
   - `<hsb-ip-root>/packetizer/virtual_port.sv`
   - `<hsb-ip-root>/packetizer/odd_even_gen.sv`
2. Read `HOLOLINK_REV` and `HOLOLINK_BACKWARD_COMPAT_REV` from `HOLOLINK_top.sv` when present.
3. Verify that `HOLOLINK_top` still maps the packetizer def fields and `SIF_RX_PCK_PATTERNS` into `packetizer_top` as documented before making source-sensitive claims.
4. If the revision is newer, unknown, or the live RTL disagrees with the bundled references, state the mismatch and trust the live RTL for explanation.

Call the bundled catalog the "bundled known catalog" until the checked-out `packetizer_pkg.sv` has been read.

## Blocked state

If live RTL is newer, unknown, or disagrees with the bundled references and its field mapping cannot be verified, do not emit an unverified enabled overlay or SVH block. End the turn with one `packetizer_blocked_state` block, then a one-sentence plain-language summary. An explanation may still cite the live RTL.

If the user's next reply supplies only partial evidence, re-emit the block with the updated `observed` value and remaining recovery options, at most twice; after that, summarize what is still unverified and stop. If it supplies no new evidence, restate the same block once and stop; do not loop on the same missing evidence. When the evidence verifies the mapping, leave the blocked state and continue with field derivation.

`packetizer_blocked_state`

```yaml
mismatch: "<what differs, or what could not be verified>"
expected: "<bundled rev 16'h2609 behavior or mapping>"
observed: "<live RTL evidence with file:line, or 'source not located'>"
target_revision: "<HOLOLINK_REV from live source, or unknown>"
blocked_outputs: [svh_block | profile_overlay | catalog_result]
recovery_options:
  - provide_live_source_root
  - locate_revision_matched_catalog_or_generator
  - update_skill_revision_support
  - choose_bypass   # only when no transform is required
```

List `choose_bypass` only after the user has confirmed that the consumer accepts the incoming layout unchanged. If a transform is required or that need is still unknown, omit it; do not ask about bypass just to offer it.

Example, for a request that needs a static transform, so bypass is not offered:

```yaml
mismatch: "HOLOLINK_top no longer passes SIF_RX_PCK_PATTERNS to packetizer_top"
expected: "PACK_PATTERN_MASKS assigned from the SIF_RX_PCK_PATTERNS macro"
observed: "top/HOLOLINK_top.sv: no SIF_RX_PCK_PATTERNS reference found"
target_revision: "16'h2611"
blocked_outputs: [svh_block, profile_overlay]
recovery_options:
  - provide_live_source_root
  - locate_revision_matched_catalog_or_generator
```
