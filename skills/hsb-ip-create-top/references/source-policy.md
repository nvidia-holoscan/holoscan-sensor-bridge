# Source And Revision Policy

Use this reference when locating the HSB IP source or handling HSB IP revision differences.

## Source Authority

Live HSB IP source is authoritative when available. The bundled shape is verified against rev `2609`. Rev `2606` has a narrower `o_spi_oen` port. A checked-out `HOLOLINK_top.sv` always wins for the user design.

Known source roots:

| Layout | Root path |
|---|---|
| NVIDIA-internal workspace | `hw/nvcpu_dgx_fpga/vrtl/hololink/` |
| NVIDIA-internal sibling checkout | `hsb_agent/hw/nvcpu_dgx_fpga/vrtl/hololink/` |
| Public release | `fpga/nv_hsb_ip/` |

These are candidate paths for the agent to try with `Read`, relative to the workspace root and to any path the user supplied. This skill has no directory-search tool, so do not scan the filesystem. Do not present them as radio-button choices to the user.

The top-level module source is:

```text
<hsb-ip-root>/top/HOLOLINK_top.sv
```

## Revision Check

Identify the HSB IP revision from `HOLOLINK_top.sv` when available:

- Rev `2606`: parse live source when available. Its `o_spi_oen` is one bit per SPI instance.
- Rev `2609`: the bundled reference is verified for this revision; `o_spi_oen` is four bits per SPI instance.
- Another revision or a locally modified checkout: do not infer port compatibility from the revision number. Require and parse the live module declaration before generation.

HSB IP behavioral compatibility does not prove that every top-level port has the same SystemVerilog shape.

If the current working directory is not the HSB source checkout, try `Read` on `<root>/top/HOLOLINK_top.sv` for each known root above before falling back to bundled references. If none is readable and the source is still unclear, ask one plain-language question:

```text
Do you have a current HSB IP `HOLOLINK_top.sv` source checkout you want me to use for port extraction, or should I use the bundled rev `2609` port reference from this skill?
```

Accept either a path or a "use bundled reference" answer.

## Port Source Of Truth

For `FPGA_top.sv` generation, derive the HSB-facing signal groups from the live `HOLOLINK_top` module declaration:

- port name
- direction
- packed/unpacked width
- ordering
- comment group
- `ifdef` / `ifndef` gate

Do not rely on example top-level files as IO authority.

Check direction as well as spelling. The clock/reset convention in the verified sources is:

- wrapper drives `i_apb_clk`, `i_hif_clk`, `i_ptp_clk`, `i_sif_rx_clk[]`, and `i_sif_tx_clk[]`;
- HSB drives `o_apb_rst`, `o_hif_rst`, `o_ptp_rst`, `o_sif_rx_rst[]`, and `o_sif_tx_rst[]`.

There is no `o_apb_clk`; `.i_apb_clk(apb_clk)` is the correct clock connection.

## Historical Example Top Files

The fixed output format is baked into `references/fixed-format.md`. Do not read example top files during normal generation just to confirm formatting.

Only inspect historical example top files when the user explicitly asks to compare, explain, or adapt a specific existing project:

- `hw/nvcpu_dgx_fpga/vrtl/bajoran_lite/top/FPGA_top.sv`
- `hw/nvcpu_dgx_fpga/vrtl/bajoran/top/FPGA_top.v`
- `hw/nvcpu_dgx_fpga/vrtl/bajoran_rfsoc/top/FPGA_top.sv`

Do not copy project-specific implementation logic unless the user explicitly requests a project-specific adaptation.
