# Camera-to-Hardware-ISP Quick Path

Use this reference when packed camera data will feed a hardware ISP.

## Use the downstream path, not the platform name

The packetizer decision is driven by what consumes the Sensor RX data:

- A hardware ISP path needs camera samples in the layout expected by that ISP, so packed CSI-2 RAW10/RAW12 requires packetization only when the ISP input layout differs from the CSI-2 packed layout.
- A RoCE or UDP path does not imply hardware-ISP consumption and must not automatically enable packetization.
- AGX Thor may use a CoE plus hardware-ISP camera path.
- IGX Thor may use RoCE without an ISP path.

Do not infer packetizer enablement from the word "Thor" alone. Ask whether the camera stream feeds a hardware ISP.

Explain the decision in novice terms: CSI-2 describes how camera samples arrive, while the ISP has a separate required input layout. The packetizer is useful only when those layouts differ. It changes deterministic bit layout; it does not correct the sensor mode, bit depth, stride, or ISP configuration.

## Questions

Ask only missing facts, one per turn:

1. Is this Sensor RX camera stream feeding a hardware ISP, or another consumer such as a RoCE/UDP path?
2. Is the input CSI-2 RAW10, CSI-2 RAW12, or another format?
3. What is the actual `SIF_RX_WIDTH[i]` entering HSB? If the user does not know, ask for the relevant `HOLOLINK_def.svh` or Sensor RX configuration line and RX index.
4. Does the ISP require the exact supplied output layout below? If unknown, ask for its mode/configuration or interface documentation.

Do not ask whether pixels need 16-bit alignment unless the hardware ISP interface specification explicitly requires that layout. The supplied static patterns do not produce one 16-bit word per pixel:

- `PKT_CSI2_RAW10` produces three 10-bit pixels and two clear bits in each 32-bit output word.
- `PKT_CSI2_RAW12` produces a contiguous packed stream of 12-bit pixels without per-pixel padding.

Treat input packing and output layout as separate facts. Explain this layout and use it only after it matches the hardware ISP input contract. Words such as "unpack," "reorder," and "swizzle" are insufficient because they may mean padded pixels, planarization, spatial changes, or another transform. If the ISP requires a different layout, use the in-skill **Add Catalog Pattern** workflow. For RAW14, offer the opt-in 32-bit RAW14-to-padded-16 pattern in `static-pattern-generation.md` only after the user confirms the ISP needs one zero-padded 16-bit lane per pixel.

## Width selection

Static catalog maps are selected by `SIF_RX_WIDTH[i]`, not by `DATAPATH_WIDTH`.

- Supported supplied widths: 8, 16, 32, and 64 bits.
- `DATAPATH_WIDTH` is the system-wide maximum sensor width.
- An interface may have `SIF_RX_WIDTH[i] < DATAPATH_WIDTH`; use the interface width in that case.

## Result

For an exact supplied match:

1. Set `SIF_RX_PACKETIZER_EN[i] = 2`.
2. Add the corresponding `PKT_CSI2_RAW10` or `PKT_CSI2_RAW12` mask to `SIF_RX_PCK_PATTERNS[i]`.
3. Use `SIF_RX_VP_COUNT[i] = 1`.
4. Fill the static-ignored geometry fields with valid placeholders.
5. Explain that the selected transform is compiled into the FPGA image. Runtime software selects the pattern ID or bypass; it cannot add a pattern.
6. If software currently performs the same fixed rearrangement, explain that moving it into the static FPGA datapath may remove a recurring CPU/CUDA preprocessing and memory-copy pass, preserving GPU resources. Do not promise a measured performance gain.
7. State that the packetizer performs bit routing/clearing only—not demosaicing, color conversion, denoising, scaling, arithmetic conversion, or arbitrary image processing.
8. Calculate line and frame expansion when the pattern adds clear bits or 64-byte boundary padding. Use `bandwidth-and-sizing.md`; clear bits consume output bandwidth.

If the stream does not feed a hardware ISP, determine whether its real downstream consumer can accept the incoming layout unchanged. Use bypass when no transformation is needed.
