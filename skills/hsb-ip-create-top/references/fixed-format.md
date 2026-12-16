# Fixed `FPGA_top.sv` Format

Use this reference when generating the top-level scaffold.

## Output Intent

The generated file is an HSB integration scaffold, not a complete project top. It instantiates `HOLOLINK_top` and declares HSB-facing signals according to the active `HOLOLINK_def.svh` macros. This file is a reference/template for hooking up top-level signals and companion IP to the HSB IP.

## Required Order

Emit sections in this order:

1. SPDX/Apache license header.
2. `` `include "HOLOLINK_def.svh" ``.
3. `module FPGA_top` declaration, normally with no top-level ports.
4. HSB-facing declarations in fixed section order.
5. `HOLOLINK_top` instantiation.
6. `endmodule`.

## Module Shell

Use this shape unless the user explicitly asks for board ports:

```systemverilog
`include "HOLOLINK_def.svh"

module FPGA_top
  import HOLOLINK_pkg::*;
  import apb_pkg::*;
#(
  // Build identifier reported by HSB status/version registers:
  // BUILD_REV[47:16] = build date, BUILD_REV[15:0] = build revision.
  parameter BUILD_REV = 48'h0
)();
```

## Comment Banner

Use this baked banner style:

```systemverilog
//------------------------------------------------------------------------------
// Section Name
//------------------------------------------------------------------------------
```

Inside the `HOLOLINK_top` port map, use the same banner style for major groups and concise single-line comments for subgroups.

## Signal Shape Rules

Preserve the `HOLOLINK_top.sv` declaration shape. Keep packed vector widths before the signal name and keep unpacked interface-array dimensions after the signal name. Do not collapse these ports into packed two-dimensional vectors.

Use this shape for multi-interface data buses:

```systemverilog
logic [`DATAPATH_WIDTH-1:0]   sif_rx_axis_tdata [`SENSOR_RX_IF_INST-1:0];
logic [`DATAKEEP_WIDTH-1:0]   sif_rx_axis_tkeep [`SENSOR_RX_IF_INST-1:0];
logic [`DATAUSER_WIDTH-1:0]   sif_rx_axis_tuser [`SENSOR_RX_IF_INST-1:0];

logic [`DATAPATH_WIDTH-1:0]   sif_tx_axis_tdata [`SENSOR_TX_IF_INST-1:0];
logic [`DATAKEEP_WIDTH-1:0]   sif_tx_axis_tkeep [`SENSOR_TX_IF_INST-1:0];
logic [`DATAUSER_WIDTH-1:0]   sif_tx_axis_tuser [`SENSOR_TX_IF_INST-1:0];

logic [`HOST_WIDTH-1:0]       hif_rx_axis_tdata [`HOST_IF_INST-1:0];
logic [`HOSTKEEP_WIDTH-1:0]   hif_rx_axis_tkeep [`HOST_IF_INST-1:0];
logic [`HOSTUSER_WIDTH-1:0]   hif_rx_axis_tuser [`HOST_IF_INST-1:0];
logic [`HOST_WIDTH-1:0]       hif_tx_axis_tdata [`HOST_IF_INST-1:0];
logic [`HOSTKEEP_WIDTH-1:0]   hif_tx_axis_tkeep [`HOST_IF_INST-1:0];
logic [`HOSTUSER_WIDTH-1:0]   hif_tx_axis_tuser [`HOST_IF_INST-1:0];
```

Do not emit this packed 2-D form for those buses:

```systemverilog
logic [`SENSOR_RX_IF_INST-1:0][`DATAPATH_WIDTH-1:0] sif_rx_axis_tdata;
logic [`HOST_IF_INST-1:0][`HOST_WIDTH-1:0] hif_rx_axis_tdata;
```

Use packed vectors for one-bit-per-interface signals:

```systemverilog
logic [`SENSOR_RX_IF_INST-1:0] sif_rx_clk;
logic [`SENSOR_RX_IF_INST-1:0] sif_rx_rst;
logic [`SENSOR_RX_IF_INST-1:0] sif_rx_axis_tvalid;
logic [`SENSOR_RX_IF_INST-1:0] sif_rx_axis_tlast;
logic [`SENSOR_RX_IF_INST-1:0] sif_rx_axis_tready;

logic [`HOST_IF_INST-1:0] hif_rx_axis_tvalid;
logic [`HOST_IF_INST-1:0] hif_rx_axis_tlast;
logic [`HOST_IF_INST-1:0] hif_rx_axis_tready;
```

Use the APB register interface shape from `HOLOLINK_top.sv`; only `psel`, `pready`, and `pserr` are per-`REG_INST` vectors, and only `prdata` is a 32-bit unpacked array:

```systemverilog
logic [`REG_INST-1:0] apb_psel;
logic                 apb_penable;
logic [31:0]          apb_paddr;
logic [31:0]          apb_pwdata;
logic                 apb_pwrite;
logic [`REG_INST-1:0] apb_pready;
logic [31:0]          apb_prdata [`REG_INST-1:0];
logic [`REG_INST-1:0] apb_pserr;
```

When `ENUM_EEPROM` is undefined, declare the host-indexed MAC array as:

```systemverilog
logic [47:0] mac_addr [`HOST_IF_INST-1:0];
```

Use these exact always-present scalar/vector shapes:

```systemverilog
// The wrapper supplies clocks to HSB; HSB supplies the associated resets.
logic        sys_rst;
logic        apb_clk;
logic        apb_rst;
logic        hif_clk;
logic        hif_rst;
logic        ptp_clk;
logic        ptp_rst;

logic [15:0] sif_event;
logic        sw_sys_rst;
logic [31:0] sw_sen_rst;
```

Connect APB clock and reset by direction:

```systemverilog
.i_apb_clk ( apb_clk ),
.o_apb_rst ( apb_rst ),
```

Do not invent `.o_apb_clk`; `i_apb_clk` is an HSB input and `o_apb_rst` is the corresponding HSB output. Apply the same rule to HIF, PTP, Sensor RX, and Sensor TX clocks/resets.

When `SPI_INST` is defined, preserve the unpacked per-instance dimensions. Rev `16'h2609` uses four SDIO output-enable bits per SPI instance:

```systemverilog
logic [`SPI_INST-1:0] spi_csn;
logic [`SPI_INST-1:0] spi_sck;
logic [3:0]           spi_oen      [`SPI_INST-1:0];
logic [3:0]           spi_sdio_out [`SPI_INST-1:0];
logic [3:0]           spi_sdio_in  [`SPI_INST-1:0];
```

Rev `16'h2606` instead declares `output [SPI_INST-1:0] o_spi_oen`, one output-enable bit per instance:

```systemverilog
logic [`SPI_INST-1:0] spi_oen;
```

Use the live `HOLOLINK_top.sv` shape. Never apply the rev `16'h2609` shape to rev `16'h2606`, or assume another revision matches either one.

Remaining rev `16'h2609` shapes, each declared only under the gate shown:

```systemverilog
// ifndef ENUM_EEPROM (with mac_addr above)
logic [55:0]           board_sn;
logic                  enum_vld;
// always present
logic                  init_done;
// ifdef I2C_INST
logic [`I2C_INST-1:0]  i2c_scl;
logic [`I2C_INST-1:0]  i2c_sda;
logic [`I2C_INST-1:0]  i2c_scl_en;
logic [`I2C_INST-1:0]  i2c_sda_en;
// ifdef UART_INST
logic                  uart_tx;
logic                  uart_rx;
logic                  uart_busy;
logic                  uart_cts;
logic                  uart_rts;
// always present
logic [`GPIO_INST-1:0] gpio_in;
logic [`GPIO_INST-1:0] gpio_out;
logic [`GPIO_INST-1:0] gpio_dir;
// PTP time: HSB outputs when EXT_PTP is undefined, board inputs when defined
logic [47:0]           ptp_sec;
logic [31:0]           ptp_nanosec;
logic                  pps;      // only when EXT_PTP is undefined
```

Each wrapper signal connects to the `HOLOLINK_top` port with the same name plus an `i_` (HSB input) or `o_` (HSB output) prefix, for example `.i_board_sn ( board_sn )` and `.o_init_done ( init_done )`. These rev `16'h2609` names differ from that rule:

| Wrapper signal | `HOLOLINK_top` port |
|---|---|
| `sif_rx_axis_tvalid/tlast/tdata/tkeep/tuser` | `i_sif_axis_*` |
| `sif_rx_axis_tready` | `o_sif_axis_tready` |
| `sif_tx_axis_tvalid/tlast/tdata/tkeep/tuser` | `o_sif_axis_*` |
| `sif_tx_axis_tready` | `i_sif_axis_tready` |
| `hif_rx_axis_tvalid/tlast/tdata/tkeep/tuser` | `i_hif_axis_*` |
| `hif_rx_axis_tready` | `o_hif_axis_tready` |
| `hif_tx_axis_tvalid/tlast/tdata/tkeep/tuser` | `o_hif_axis_*` |
| `hif_tx_axis_tready` | `i_hif_axis_tready` |
| `spi_sdio_in` / `spi_sdio_out` | `i_spi_sdio` / `o_spi_sdio` |
| `gpio_in` / `gpio_out` / `gpio_dir` | `i_gpio` / `o_gpio` / `o_gpio_dir` |
| `ptp_sec`, `ptp_nanosec` | `o_ptp_*` without `EXT_PTP`; `i_ptp_*` with `EXT_PTP` |

Together with the shapes above, this section is the complete bundled rev `16'h2609` port contract for no-source generation. If a needed port is not listed here, require live source instead of guessing its shape.

## Declaration Sections

Emit these sections in order, omitting groups that are absent under the active defs macro set:

1. **Clock and Reset**
   - `sys_rst`
   - `apb_clk`, `apb_rst`
   - `hif_clk`, `hif_rst`
   - `ptp_clk`, `ptp_rst`
   - `sif_rx_clk`, `sif_rx_rst` only when `SENSOR_RX_IF_INST` is defined
   - `sif_tx_clk`, `sif_tx_rst` only when `SENSOR_TX_IF_INST` is defined

   Comment `sif_rx_rst` and `sif_tx_rst` at the declaration site. They are HSB outputs generated by `HOLOLINK_top` / `reset_gen` in the corresponding sensor interface clock domain.

2. **User APB Interface**
   - `apb_psel`
   - `apb_penable`
   - `apb_paddr`
   - `apb_pwdata`
   - `apb_pwrite`
   - `apb_pready`
   - `apb_prdata`
   - `apb_pserr`

3. **Board Enumeration**
   - Only when `ENUM_EEPROM` is undefined:
     - `mac_addr [HOST_IF_INST-1:0]`
     - `board_sn`
     - `enum_vld`

4. **Initialization**
   - `init_done`

5. **Sensor RX Interface**
   - Only when `SENSOR_RX_IF_INST` is defined:
     - `sif_rx_axis_tvalid`
     - `sif_rx_axis_tlast`
     - `sif_rx_axis_tdata`
     - `sif_rx_axis_tkeep`
     - `sif_rx_axis_tuser`
     - `sif_rx_axis_tready`

6. **Sensor TX Interface**
   - Only when `SENSOR_TX_IF_INST` is defined:
     - `sif_tx_axis_tvalid`
     - `sif_tx_axis_tlast`
     - `sif_tx_axis_tdata`
     - `sif_tx_axis_tkeep`
     - `sif_tx_axis_tuser`
     - `sif_tx_axis_tready`

7. **Sensor Event**
   - `sif_event`

8. **Host Interface**
   - `hif_rx_axis_*` for data entering HSB from the host side
   - `hif_tx_axis_*` for data leaving HSB toward the host side

9. **Peripheral Interfaces**
   - SPI only when `SPI_INST` is defined
   - I2C only when `I2C_INST` is defined
   - UART only when `UART_INST` is defined

10. **GPIO**
    - `gpio_in`
    - `gpio_out`
    - `gpio_dir`

   Add a declaration-site comment: `gpio_dir` is tristate control, where `0` drives `gpio_out` and `1` selects input/high-Z. A board-level bidirectional hookup therefore has this form:

   ```systemverilog
   assign gpio[i]    = gpio_dir[i] ? 1'bz : gpio_out[i];
   assign gpio_in[i] = gpio[i];
   ```

   In the verified RTL, `GPIO_RESET_VALUE` initializes `gpio_dir`; `'0` makes every configured GPIO an output at reset. The GPIO output-data registers reset low. Do not describe `GPIO_RESET_VALUE` as the reset value of `gpio_out`. This reset and direction behavior is verified for rev `2609`; with live source from another revision or modified RTL, confirm it in the live GPIO RTL before keeping these comments.

11. **Sensor Reset**
    - `sw_sys_rst`
    - `sw_sen_rst`

    Declare `sw_sen_rst` with the live `HOLOLINK_top.sv` width, independent of sensor-interface count; for rev `2609` and the bundled reference that is `logic [31:0]`. If live source differs, use the live width and note it in the summary. In the verified rev `2609` RTL, the software control register resets to 0 and `HOLOLINK_top` drives `o_sw_sen_rst = ~control`, so `sw_sen_rst` resets to `32'hFFFF_FFFF`. A direct active-low sensor-reset connection is deasserted at HSB reset. Add a comment stating this behavior, and require polarity adaptation to be checked against live RTL and the board schematic.

12. **PTP**
    - Always declare `ptp_clk` and `ptp_rst` in Clock and Reset.
    - When `EXT_PTP` is undefined, declare `ptp_sec`, `ptp_nanosec`, and `pps` as outputs from HSB.
    - When `EXT_PTP` is defined, declare board-provided `ptp_sec` and `ptp_nanosec` signals and connect them to the live-source `i_ptp_sec` and `i_ptp_nanosec` ports.

## Instantiation Rules

- Instantiate `HOLOLINK_top` as `u_hololink_top`.
- Pass `.BUILD_REV ( BUILD_REV )`.
- Declarations always follow the fixed section order above. In the port map, keep the same section grouping; within each group, use the live `HOLOLINK_top` port order when source is available, otherwise the order listed in this reference.
- Include only ports present under the active macro set.
- Avoid trailing comma on the final active port connection.
- Do not connect absent optional ports.

## Placeholder Policy

Do not invent project-specific drivers. Prefer declarations plus TODO comments:

```systemverilog
// TODO: Drive sys_rst from board reset and clock/reset logic.
logic sys_rst;
```

Use tie-offs only for inputs that no active defs macro or emitted signal group uses, when leaving them unconnected would be misleading, and call them out as placeholders. Do not tie off active sensor, host, APB, or clock paths as if that were complete integration.

## Packetizer Comment Language

When packetizer fields are enabled, summarize them in terms of data manipulation behavior:

```systemverilog
// TODO: Connect sif_rx_axis_* to the sensor-side source. Packetizer enabled
// (SIF_RX_PACKETIZER_EN[0]=1) with VP_COUNT=4, VP_SIZE=128,
// SORT_RESOLUTION=16, NUM_CYCLES=1 -- runtime APB programming routes
// virtual ports and controls the data manipulation behavior.
```

Generated comments should keep packetizer wording generic and describe the configured data manipulation behavior.
