# Static Packetizer Hardware Integration

## Datapath

The static packetizer sits on each Sensor RX AXI-Stream before the host data plane. `SIF_RX_PACKETIZER_EN[i]` selects:

- `0`: bypass;
- `1`: programmable packetizer with pattern RAM;
- `2`: generated static packetizer.

Static mode is a resource-management choice. It removes pattern RAM and the programmable odd-even sort network, replacing general runtime programmability with only the selector logic needed by the compiled catalog. `packetizer_pkg.sv` contains the generated schedules and per-bit selector maps.

Patterns are build-time artifacts. Runtime software may select one compiled pattern ID or bypass, but it cannot write, add, or alter a static pattern. Adding a transform requires regenerating `packetizer_pkg.sv` and rebuilding the FPGA image.

This fits fixed-format traffic, especially camera data whose CSI-2 packing is known when the image is built. RAW10/RAW12 patterns can produce deterministic, ISP-friendly output layouts while using fewer FPGA resources than the programmable packetizer.

Use `camera-isp-quick-path.md` when packed camera data feeds a hardware ISP. The downstream ISP contract—not the platform name—determines whether repacking is needed. Do not infer packetization merely from "Thor"; a RoCE/UDP path may not use the ISP.

Pattern ID `0` always bypasses. An unsupported or pruned pattern ID also bypasses instead of applying an incomplete map.

## Def-file fields

Use mode `2` and explicitly prune the catalog:

```systemverilog
localparam integer SIF_RX_PACKETIZER_EN [`SENSOR_RX_IF_INST-1:0] =
    '{default:2};
localparam integer SIF_RX_VP_COUNT [`SENSOR_RX_IF_INST-1:0] =
    '{default:1};

`define SIF_RX_PCK_PATTERNS '{default:(PKT_CSI2_RAW10 | PKT_CSI2_RAW12)}
```

`SIF_RX_PCK_PATTERNS` is an assignment-pattern macro, not a localparam array. `HOLOLINK_top` imports `packetizer_pkg`. If the macro is omitted, static-capable RTL compiles every generated catalog pattern.

`SIF_RX_SORT_RESOLUTION`, `SIF_RX_VP_SIZE`, and `SIF_RX_NUM_CYCLES` are ignored by the static datapath; generated pattern metadata supplies its history depth and schedule. Keep valid placeholders because the surrounding top-level parameter block still consumes the arrays. `SIF_RX_VP_COUNT` remains meaningful.

Array assignment follows SystemVerilog indexing. Verify mixed-interface ordering against the board's existing def-file convention.

## Runtime selection

Each Sensor RX channel uses packetizer base:

```text
0x0100_0000 + sensor_index * 0x0001_0000
```

Relevant registers:

| Offset | Purpose in static mode |
|---:|---|
| `0x00` | `pack_scratch[5:0]`: generated pattern ID |
| `0x04` | Pattern RAM address; unused |
| `0x08` | Pattern RAM data; unused |
| `0x0C` | `pack_ctrl[28]`: runtime enable; `0` forces bypass |

Select the ID while the packetizer is idle and before the next frame/line transaction. Do not write programmable packet-RAM images in static mode.

`pack_ctrl[16]` retains the existing end-of-line 64-byte padding control. Generated metadata supplies load schedule, row count, and startup latency.

## Required software register programming

Every static recommendation, overlay, or generated-pattern result must include this complete block, with the actual sensor index, effective addresses, pattern ID, and padding choice substituted. Do not shorten it to two writes; all meanings and cautions are required.

**Required software register programming**

```text
PACKETIZER_BASE(sensor_index) = 0x01000000 + sensor_index * 0x00010000

1. Write PACKETIZER_BASE + 0x00 (pack_scratch) = pattern ID
2. Write PACKETIZER_BASE + 0x0C (pack_ctrl)    = 0x10000000
```

Meanings:

- `pack_scratch[5:0]` is the compiled static pattern ID. Write `1` for the bundled `PKT_CSI2_RAW10` pattern or `2` for bundled `PKT_CSI2_RAW12`; use the assigned ID reported for a newly generated pattern. Keep reserved bits `[31:6]` zero.
- `pack_ctrl[28] = 1` permits packetizer processing, hence `0x10000000` when padding is disabled.
- If 64-byte end-of-line padding is explicitly required, also set `pack_ctrl[16]`: write `0x10010000`.
- `pack_ctrl[28] = 0` forces runtime bypass. Writing `0x00000000` is the simple bypass value.
- Do not program `PACKETIZER_BASE + 0x04` (`pack_ram_addr`) or `+ 0x08` (`pack_ram_data`) in static mode. Those registers are for mode `1` programmable pattern RAM.
- Input `tuser[0]` must be `0` for the selected static transform to run; `tuser[0] = 1` requests bypass.
- Write the selection while the packetizer is idle. It takes effect on the next line/pattern transaction.
- The compiled mask in `SIF_RX_PCK_PATTERNS` determines which patterns exist in the FPGA image; `pack_scratch` selects exactly one of those retained IDs at runtime.

Example for Sensor RX 0:

```text
RAW10: write 0x01000000 = 0x00000001
       write 0x0100000C = 0x10000000

RAW12: write 0x01000000 = 0x00000002
       write 0x0100000C = 0x10000000
```

Do not emit only symbolic register names. Always provide the effective addresses and complete 32-bit values for the user's Sensor RX index.

When padding is enabled, load `bandwidth-and-sizing.md` and report the additional bytes per boundary plus resulting frame/group and sustained bandwidth. `pack_ctrl[16]` inserts real zero bytes on the output stream; it is not metadata-only alignment.

## Widths

The generated map is selected by `SIF_RX_WIDTH`, not a register. The supplied RAW10 and RAW12 catalog entries support 8, 16, 32, and 64 bits. Unsupported widths bypass.

Narrow Sensor RX widths can require deeper input history and larger upstream buffering. Size the integration FIFO from the actual producer/consumer rate and full-line burst behavior; do not copy a depth from an unrelated board.
