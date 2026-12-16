# Packetizer Bandwidth, Boundary, and Frame Sizing

Use this reference whenever a transform inserts clear bits, changes the number of output rows per input repeat, enables 64-byte padding, duplicates output, or feeds a path with a finite bandwidth budget.

## Define the boundary first

Use **boundary** as the general term. For a camera it is usually one image line. For another sensor it may be a record, scan, packet, block, or other point where the pattern cadence restarts. `tlast` or `tuser[1]` can end a packetizer run; 64-byte padding is associated with the relevant packetizer boundary while the transform is active.

Before calculating sizes, establish:

- what one boundary means;
- its exact input payload size;
- whether the source presents only full `SIF_RX_WIDTH` beats;
- whether the pattern repeat divides the boundary exactly;
- boundaries per frame/record group;
- frames or record groups per second;
- whether 64-byte boundary padding is enabled;
- whether output is duplicated to additional virtual ports.

The packetizer ignores input `tkeep` and emits full-width writes. Partial final input beats therefore require explicit upstream packing/padding and must be included in the input bus-byte count.

## Pattern-repeat equations

For static mode define:

```text
W = SIF_RX_WIDTH in bits
R = PATTERN_ROWS = MAX_ADDR + 1
L = popcount(LD_ARR over rows 0 through R-1)
D = W / 8                         bytes per full input/output beat

Irepeat = L * D                    input bus bytes consumed per repeat
Orepeat = R * D                    output bytes emitted per repeat, per copy
E = Orepeat / Irepeat = R / L      stream expansion ratio
```

`Orepeat` includes bits intentionally cleared to zero, such as pixel padding. They still consume output bandwidth.

In the static datapath, each pattern row emits one full `W`-bit word to VP0. `LD_ARR` may hold the input while additional output rows are emitted, so `L <= R` and the transform cannot reduce bus bandwidth. It either preserves it or expands it. Duplication mirrors the stream and multiplies aggregate output bandwidth by the number of copies.

Examples:

- RAW10 at 32 bits: `L=15`, `R=16`, so `E=16/15`. Each repeat consumes 60 input bytes and emits 64 output bytes.
- Packed RAW12 at 32 bits: `L=3`, `R=3`, so `E=1`. Each repeat consumes and emits 12 bytes.
- RAW14 padded to 16 bits at 32 bits: `L=7`, `R=8`, so `E=8/7`. Each repeat consumes 28 input bytes and emits 32 output bytes.

## Boundary and line size

`Bin_boundary` must be a whole number of `D`-byte input beats. A final partial repeat is completed by the hardware (see **Partial repeats (tails)**), so:

```text
Nbeats = Bin_boundary / D
Nrepeat = ceil(Nbeats / L)
Bout_unpadded = Nrepeat * Orepeat
```

When 64-byte padding is disabled:

```text
Bout_boundary = Bout_unpadded
```

When it is enabled:

```text
Bpad = (64 - (Bout_unpadded mod 64)) mod 64
Bout_boundary = Bout_unpadded + Bpad
              = ceil(Bout_unpadded / 64) * 64
```

Do not multiply `Bin_boundary` by `E` when the boundary ends mid-repeat. A format name and pixel count alone are insufficient.

### Partial repeats (tails)

A tail is a final partial repeat: `Nbeats mod L = T`, with `T != 0`. In rev `16'h2609`, when the boundary's last beat arrives before the schedule reaches `MAX_ADDR`, `packetizer_top.sv` enters `PACK_PATTERN` and emits the remaining rows of that repeat (the `PACK_RUN` and `PACK_PATTERN` transitions). During those rows it stops reading input and shifts zeroed beats into the history, so:

- the tail repeat emits all `R` rows, the same `Orepeat` bytes as a full repeat;
- `L - T` input beats are zero-filled, and every output bit sourced from them is `0`;
- 64-byte padding, when enabled, follows the completed repeat.

There is no separate tail schedule, and the generator has no tail fields. Do not invent tail maps. Instead, before treating the sizes as final, confirm one of these with the user:

1. **Accept the zero-filled tail.** State which output samples or bytes in the last repeat come from zero-filled beats, and confirm that the consumer ignores or crops them. Software must not treat them as sensor data.
2. **Fill upstream to whole repeats.** Count the added beats in `Bin_boundary`; the output size is unchanged, and the filled content is known.
3. **Change the boundary packing** so that each boundary is a whole number of repeats, or reject the static layout for this stream.

To drop remainder data upstream instead, first state the exact bits per boundary that would be removed and what they represent, then get the user's explicit confirmation that they are disposable. The removal happens before the packetizer and changes `Bin_boundary`. Until the user confirms an option, report the sizes as provisional and do not promote a generated package. For a new pattern, also simulate a boundary that ends mid-repeat.

For tightly packed camera samples, a preliminary semantic payload estimate is:

```text
Bcamera_payload = ceil(active_pixels_per_line * input_bits_per_pixel / 8)
```

Then account for the actual CSI-2 packing group, embedded data, headers retained on the Sensor RX stream, and full-beat bus alignment. The value used as `Bin_boundary` must be the bytes actually presented to the packetizer, not merely the visible pixel payload.

For padded output samples, a semantic cross-check is:

```text
Bsemantic_out = active_samples_per_boundary * output_bits_per_sample / 8
```

This must agree with the repeat-derived `Bout_unpadded`, after excluding the output bytes sourced from zero-filled tail beats when the boundary ends mid-repeat. If it does not, the assumed layout, repeat boundary, or sample count is wrong.

## Frame or record-group size

For constant-size boundaries:

```text
Bin_frame = boundaries_per_frame * Bin_boundary
Bout_frame_per_copy = boundaries_per_frame * Bout_boundary
Bout_frame_aggregate = output_copies * Bout_frame_per_copy
```

For variable boundary sizes, calculate each boundary separately:

```text
Bin_frame = sum(Bin_boundary[i])
Bout_frame_per_copy = sum(Bout_boundary[i])
```

These are packetizer stream payload sizes. They do not include Ethernet, UDP, RoCE, CoE, DMA descriptor, or storage-container overhead unless those bytes are explicitly present on the packetizer input/output stream.

## Sustained bandwidth

At `F` frames or record groups per second:

```text
BWinput = Bin_frame * F * 8
BWoutput_per_copy = Bout_frame_per_copy * F * 8
BWoutput_aggregate = Bout_frame_aggregate * F * 8
```

Equivalently, before boundary padding and duplication, and only when every boundary is a whole number of repeats:

```text
BWoutput_unpadded = BWinput * E
```

When a boundary ends mid-repeat, compute output bandwidth from `Bout_unpadded`, which includes the completed tail repeat, instead of this ratio.

Add line/boundary padding explicitly:

```text
BWpadding_per_copy =
    Bpad * boundaries_per_frame * F * 8
```

The output and downstream host path must sustain the expanded rate. Extra output rows cause input backpressure while the packetizer emits them. If the source cannot pause, the upstream FIFO must absorb the resulting burst/rate mismatch; size it from the complete boundary or line behavior rather than an unrelated board default.

## GPU/software-offload interpretation

When CPU or CUDA software currently performs the same deterministic bit selection, clearing, or rearrangement for every sample, a static pattern can move that recurring work into FPGA logic. This may eliminate a software preprocessing pass and its frame-buffer reads/writes, preserving GPU compute and memory bandwidth for inference or other work.

Do not promise a performance gain without measuring the whole pipeline. The packetizer is not a general image processor: it does not demosaic, color-convert, denoise, resize, perform arithmetic conversion, or replace arbitrary CUDA behavior.

## Calculator

After catalog generation, use:

```bash
python3 scripts/calculate_static_packetizer_sizing.py \
  --catalog <catalog.json> \
  --map-dir <selector-map-directory> \
  --pattern <key-or-ID> \
  --width <SIF_RX_WIDTH> \
  --input-bytes-per-boundary <bytes> \
  --boundaries-per-frame <count> \
  --frames-per-second <rate> \
  [--pad-to-64] \
  [--output-copies <count>]
```

The calculator refuses a boundary that is not a whole number of bus beats. For a partial final repeat, it reports `tail_input_beats`, `zero_filled_input_beats`, and the completed-repeat output size; a nonzero `tail_input_beats` still needs one of the tail options above to be confirmed.
