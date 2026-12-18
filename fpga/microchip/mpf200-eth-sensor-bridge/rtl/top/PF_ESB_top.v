//=================================================================================================
//-- Copyright 2025-2026 Microchip Technology Inc. and its subsidiaries
//--
//-- Subject to your compliance with the terms and conditions of the license agreement accompanying
//-- this RTL, you may use this Microchip RTL and any derivatives exclusively with Microchip
//-- products. You are responsible for complying with third party license terms applicable to your
//-- use of third party RTL (including open source RTL) that may accompany this Microchip RTL.
//--
//-- Redistribution and use in source and binary forms, with or without
//-- modification, are permitted provided that the following conditions
//-- are met:
//-- 1. Redistributions of source code must retain the above copyright
//--    notice, this list of conditions and the following disclaimer.
//-- 2. Redistributions in binary form must reproduce the above copyright
//--    notice, this list of conditions and the following disclaimer in the
//--    documentation and/or other materials provided with the distribution.
//-- 3. Neither the name of Microchip Technology Inc. nor the names of its
//--    contributors may be used to endorse or promote products derived from
//--    this software without specific prior written permission.
//--
//-- THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
//-- AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//-- IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//-- DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//-- FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//-- DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//-- SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//-- CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
//-- OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//-- OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//=================================================================================================
//-- File Name                           : PF_ESB_top.v
//-- Targeted device                     : PolarFire
//-- Description                         : A top-level file for the PolarFire Ethernet sensor bridge  
//--                                       Libero SoC design provides an overview of the connections. 
//--
//=================================================================================================

`timescale 1ns / 100ps

// PF_ESB_top
module PF_ESB_top(
    // Inputs
    CAM1_RX_CLK_N,
    CAM1_RX_CLK_N_0,
    CAM1_RX_CLK_N_1,
    CAM1_RX_CLK_N_2,
    CAM1_RX_CLK_P,
    CAM1_RX_CLK_P_0,
    CAM1_RX_CLK_P_1,
    CAM1_RX_CLK_P_2,
    CLK_IN,
    DI,
    FLASH,
    IFACE,
    LANE0_RXD_N,
    LANE0_RXD_N_0,
    LANE0_RXD_P,
    LANE0_RXD_P_0,
    REF_CLK_PAD_N,
    REF_CLK_PAD_P,
    RXD,
    RXD_0,
    RXD_1,
    RXD_2,
    RXD_N,
    RXD_N_0,
    RXD_N_1,
    RXD_N_2,
    // Outputs
    CAM1_CLK,
    CAM1_EN,
    CAM2_CLK,
    CAM2_EN,
    CAM3_CLK,
    CAM3_EN,
    CAM4_CLK,
    CAM4_EN,
    DO,
    LANE0_TXD_N,
    LANE0_TXD_N_0,
    LANE0_TXD_P,
    LANE0_TXD_P_0,
    LED1,
    RX_CLK_G,
    RX_CLK_G_0,
    RX_CLK_G_1,
    RX_CLK_G_2,
    TEN,
    c1_frame_valid_o,
    pps_stretch_o,
    // Inouts
    CAM1_SCL,
    CAM1_SDA,
    CAM2_SCL,
    CAM2_SDA,
    CAM3_SCL,
    CAM3_SDA,
    CAM4_SCL,
    CAM4_SDA,
    CLK,
    EEPROM_SCL,
    EEPROM_SDA,
    GPIO,
    SS
);

//--------------------------------------------------------------------
// Input
//--------------------------------------------------------------------
input         CAM1_RX_CLK_N;
input         CAM1_RX_CLK_N_0;
input         CAM1_RX_CLK_N_1;
input         CAM1_RX_CLK_N_2;
input         CAM1_RX_CLK_P;
input         CAM1_RX_CLK_P_0;
input         CAM1_RX_CLK_P_1;
input         CAM1_RX_CLK_P_2;
input         CLK_IN;
input         DI;
input         FLASH;
input         IFACE;
input         LANE0_RXD_N;
input         LANE0_RXD_N_0;
input         LANE0_RXD_P;
input         LANE0_RXD_P_0;
input         REF_CLK_PAD_N;
input         REF_CLK_PAD_P;
input  [3:0]  RXD;
input  [3:0]  RXD_0;
input  [3:0]  RXD_1;
input  [3:0]  RXD_2;
input  [3:0]  RXD_N;
input  [3:0]  RXD_N_0;
input  [3:0]  RXD_N_1;
input  [3:0]  RXD_N_2;
//--------------------------------------------------------------------
// Output
//--------------------------------------------------------------------
output        CAM1_CLK;
output        CAM1_EN;
output        CAM2_CLK;
output        CAM2_EN;
output        CAM3_CLK;
output        CAM3_EN;
output        CAM4_CLK;
output        CAM4_EN;
output        DO;
output        LANE0_TXD_N;
output        LANE0_TXD_N_0;
output        LANE0_TXD_P;
output        LANE0_TXD_P_0;
output        LED1;
output        RX_CLK_G;
output        RX_CLK_G_0;
output        RX_CLK_G_1;
output        RX_CLK_G_2;
output        TEN;
output        c1_frame_valid_o;
output        pps_stretch_o;
//--------------------------------------------------------------------
// Inout
//--------------------------------------------------------------------
inout         CAM1_SCL;
inout         CAM1_SDA;
inout         CAM2_SCL;
inout         CAM2_SDA;
inout         CAM3_SCL;
inout         CAM3_SDA;
inout         CAM4_SCL;
inout         CAM4_SDA;
inout         CLK;
inout         EEPROM_SCL;
inout         EEPROM_SDA;
inout  [15:0] GPIO;
inout         SS;
//--------------------------------------------------------------------
// Nets
//--------------------------------------------------------------------
wire          c1_frame_valid_o_net_0;
wire          CAM1_EN_0;
wire          CAM1_RX_CLK_N;
wire          CAM1_RX_CLK_N_0;
wire          CAM1_RX_CLK_N_1;
wire          CAM1_RX_CLK_N_2;
wire          CAM1_RX_CLK_P;
wire          CAM1_RX_CLK_P_0;
wire          CAM1_RX_CLK_P_1;
wire          CAM1_RX_CLK_P_2;
wire          CAM1_SCL;
wire          CAM1_SDA;
wire          CAM2_EN_net_0;
wire          CAM2_SCL;
wire          CAM2_SDA;
wire          CAM3_CLK_net_0;
wire          CAM3_SCL;
wire          CAM3_SDA;
wire          CAM4_SCL;
wire          CAM4_SDA;
wire          CLK;
wire          CLK_IN;
wire          CORERESET_PF_C1_0_FABRIC_RESET_N_0;
wire          DI;
wire          DO_net_0;
wire          EEPROM_SCL;
wire          EEPROM_SDA;
wire          FLASH;
wire   [15:0] GPIO;
wire          IFACE;
wire   [63:0] IMX477_IF_TOP_0_BIF_1_TDATA;
wire   [7:0]  IMX477_IF_TOP_0_BIF_1_TKEEP;
wire          IMX477_IF_TOP_0_BIF_1_TLAST;
wire          IMX477_IF_TOP_0_BIF_1_TREADY;
wire   [7:0]  IMX477_IF_TOP_0_BIF_1_TSTRB;
wire          IMX477_IF_TOP_0_BIF_1_TVALID;
wire   [63:0] IMX477_IF_TOP_1_BIF_1_TDATA;
wire   [7:0]  IMX477_IF_TOP_1_BIF_1_TKEEP;
wire          IMX477_IF_TOP_1_BIF_1_TLAST;
wire          IMX477_IF_TOP_1_BIF_1_TREADY;
wire   [7:0]  IMX477_IF_TOP_1_BIF_1_TSTRB;
wire          IMX477_IF_TOP_1_BIF_1_TVALID;
wire   [63:0] IMX477_IF_TOP_2_BIF_1_TDATA;
wire   [7:0]  IMX477_IF_TOP_2_BIF_1_TKEEP;
wire          IMX477_IF_TOP_2_BIF_1_TLAST;
wire          IMX477_IF_TOP_2_BIF_1_TREADY;
wire   [7:0]  IMX477_IF_TOP_2_BIF_1_TSTRB;
wire          IMX477_IF_TOP_2_BIF_1_TVALID;
wire   [63:0] IMX477_IF_TOP_3_BIF_1_TDATA;
wire   [7:0]  IMX477_IF_TOP_3_BIF_1_TKEEP;
wire          IMX477_IF_TOP_3_BIF_1_TLAST;
wire          IMX477_IF_TOP_3_BIF_1_TREADY;
wire   [7:0]  IMX477_IF_TOP_3_BIF_1_TSTRB;
wire          IMX477_IF_TOP_3_BIF_1_TVALID;
wire          LANE0_RXD_N;
wire          LANE0_RXD_N_0;
wire          LANE0_RXD_P;
wire          LANE0_RXD_P_0;
wire          LANE0_TXD_N_net_0;
wire          LANE0_TXD_N_0_net_0;
wire          LANE0_TXD_P_net_0;
wire          LANE0_TXD_P_0_net_0;
wire          LED1_net_0;
wire          MAC_Hololink_0_CAM1_TRNG_RSTN;
wire          MAC_Hololink_0_CAM2_TRNG_RSTN;
wire          MAC_Hololink_0_OUT2_FABCLK_0_0;
wire          MAC_Hololink_0_PLL_LOCK_0;
wire          PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE;
wire          PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0;
wire          PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0;
wire          pps_stretch_o_net_0;
wire          REF_CLK_PAD_N;
wire          REF_CLK_PAD_P;
wire          RX_CLK_G_net_0;
wire          RX_CLK_G_0_net_0;
wire          RX_CLK_G_1_net_0;
wire          RX_CLK_G_2_net_0;
wire   [3:0]  RXD;
wire   [3:0]  RXD_0;
wire   [3:0]  RXD_1;
wire   [3:0]  RXD_2;
wire   [3:0]  RXD_N;
wire   [3:0]  RXD_N_0;
wire   [3:0]  RXD_N_1;
wire   [3:0]  RXD_N_2;
wire          SS;
wire          CAM3_CLK_net_1;
wire          CAM1_EN_0_net_0;
wire          CAM3_CLK_net_2;
wire          CAM2_EN_net_1;
wire          DO_net_1;
wire          LANE0_TXD_N_0_net_1;
wire          LANE0_TXD_N_net_1;
wire          LANE0_TXD_P_0_net_1;
wire          LANE0_TXD_P_net_1;
wire          LED1_net_1;
wire          RX_CLK_G_0_net_1;
wire          RX_CLK_G_net_1;
wire          c1_frame_valid_o_net_1;
wire          pps_stretch_o_net_1;
wire          RX_CLK_G_1_net_1;
wire          RX_CLK_G_2_net_1;
wire          CAM3_CLK_net_3;
wire          CAM3_CLK_net_4;
wire          CAM1_EN_0_net_1;
wire          CAM1_EN_0_net_2;
//--------------------------------------------------------------------
// TiedOff Nets
//--------------------------------------------------------------------
wire          GND_net;
wire          VCC_net;
//--------------------------------------------------------------------
// Bus Interface Nets Declarations - Unequal Pin Widths
//--------------------------------------------------------------------
wire   [3:0]  IMX477_IF_TOP_0_BIF_1_TUSER;
wire   [1:0]  IMX477_IF_TOP_0_BIF_1_TUSER_0;
wire   [1:0]  IMX477_IF_TOP_0_BIF_1_TUSER_0_1to0;
wire   [3:0]  IMX477_IF_TOP_1_BIF_1_TUSER;
wire   [1:0]  IMX477_IF_TOP_1_BIF_1_TUSER_0;
wire   [1:0]  IMX477_IF_TOP_1_BIF_1_TUSER_0_1to0;
wire   [3:0]  IMX477_IF_TOP_2_BIF_1_TUSER;
wire   [1:0]  IMX477_IF_TOP_2_BIF_1_TUSER_0;
wire   [1:0]  IMX477_IF_TOP_2_BIF_1_TUSER_0_1to0;
wire   [3:0]  IMX477_IF_TOP_3_BIF_1_TUSER;
wire   [1:0]  IMX477_IF_TOP_3_BIF_1_TUSER_0;
wire   [1:0]  IMX477_IF_TOP_3_BIF_1_TUSER_0_1to0;
//--------------------------------------------------------------------
// Constant assignments
//--------------------------------------------------------------------
assign GND_net = 1'b0;
assign VCC_net = 1'b1;
//--------------------------------------------------------------------
// TieOff assignments
//--------------------------------------------------------------------
assign TEN                    = 1'b0;
//--------------------------------------------------------------------
// Top level output port assignments
//--------------------------------------------------------------------
assign CAM3_CLK_net_1         = CAM3_CLK_net_0;
assign CAM1_CLK               = CAM3_CLK_net_1;
assign CAM1_EN_0_net_0        = CAM1_EN_0;
assign CAM1_EN                = CAM1_EN_0_net_0;
assign CAM3_CLK_net_2         = CAM3_CLK_net_0;
assign CAM2_CLK               = CAM3_CLK_net_2;
assign CAM2_EN_net_1          = CAM2_EN_net_0;
assign CAM2_EN                = CAM2_EN_net_1;
assign DO_net_1               = DO_net_0;
assign DO                     = DO_net_1;
assign LANE0_TXD_N_0_net_1    = LANE0_TXD_N_0_net_0;
assign LANE0_TXD_N_0          = LANE0_TXD_N_0_net_1;
assign LANE0_TXD_N_net_1      = LANE0_TXD_N_net_0;
assign LANE0_TXD_N            = LANE0_TXD_N_net_1;
assign LANE0_TXD_P_0_net_1    = LANE0_TXD_P_0_net_0;
assign LANE0_TXD_P_0          = LANE0_TXD_P_0_net_1;
assign LANE0_TXD_P_net_1      = LANE0_TXD_P_net_0;
assign LANE0_TXD_P            = LANE0_TXD_P_net_1;
assign LED1_net_1             = LED1_net_0;
assign LED1                   = LED1_net_1;
assign RX_CLK_G_0_net_1       = RX_CLK_G_0_net_0;
assign RX_CLK_G_0             = RX_CLK_G_0_net_1;
assign RX_CLK_G_net_1         = RX_CLK_G_net_0;
assign RX_CLK_G               = RX_CLK_G_net_1;
assign c1_frame_valid_o_net_1 = c1_frame_valid_o_net_0;
assign c1_frame_valid_o       = c1_frame_valid_o_net_1;
assign pps_stretch_o_net_1    = pps_stretch_o_net_0;
assign pps_stretch_o          = pps_stretch_o_net_1;
assign RX_CLK_G_1_net_1       = RX_CLK_G_1_net_0;
assign RX_CLK_G_1             = RX_CLK_G_1_net_1;
assign RX_CLK_G_2_net_1       = RX_CLK_G_2_net_0;
assign RX_CLK_G_2             = RX_CLK_G_2_net_1;
assign CAM3_CLK_net_3         = CAM3_CLK_net_0;
assign CAM3_CLK               = CAM3_CLK_net_3;
assign CAM3_CLK_net_4         = CAM3_CLK_net_0;
assign CAM4_CLK               = CAM3_CLK_net_4;
assign CAM1_EN_0_net_1        = CAM1_EN_0;
assign CAM3_EN                = CAM1_EN_0_net_1;
assign CAM1_EN_0_net_2        = CAM1_EN_0;
assign CAM4_EN                = CAM1_EN_0_net_2;
//--------------------------------------------------------------------
// Bus Interface Nets Assignments - Unequal Pin Widths
//--------------------------------------------------------------------
assign IMX477_IF_TOP_0_BIF_1_TUSER_0 = { IMX477_IF_TOP_0_BIF_1_TUSER_0_1to0 };
assign IMX477_IF_TOP_0_BIF_1_TUSER_0_1to0 = IMX477_IF_TOP_0_BIF_1_TUSER[1:0];

assign IMX477_IF_TOP_1_BIF_1_TUSER_0 = { IMX477_IF_TOP_1_BIF_1_TUSER_0_1to0 };
assign IMX477_IF_TOP_1_BIF_1_TUSER_0_1to0 = IMX477_IF_TOP_1_BIF_1_TUSER[1:0];

assign IMX477_IF_TOP_2_BIF_1_TUSER_0 = { IMX477_IF_TOP_2_BIF_1_TUSER_0_1to0 };
assign IMX477_IF_TOP_2_BIF_1_TUSER_0_1to0 = IMX477_IF_TOP_2_BIF_1_TUSER[1:0];

assign IMX477_IF_TOP_3_BIF_1_TUSER_0 = { IMX477_IF_TOP_3_BIF_1_TUSER_0_1to0 };
assign IMX477_IF_TOP_3_BIF_1_TUSER_0_1to0 = IMX477_IF_TOP_3_BIF_1_TUSER[1:0];

//--------------------------------------------------------------------
// Component instances
//--------------------------------------------------------------------
//--------CORERESET_PF_C1
CORERESET_PF_C1 CORERESET_PF_C1_0(
        // Inputs
        .CLK                ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .EXT_RST_N          ( VCC_net ),
        .BANK_x_VDDI_STATUS ( VCC_net ),
        .BANK_y_VDDI_STATUS ( VCC_net ),
        .PLL_LOCK           ( MAC_Hololink_0_PLL_LOCK_0 ),
        .SS_BUSY            ( GND_net ),
        .INIT_DONE          ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .FF_US_RESTORE      ( GND_net ),
        .FPGA_POR_N         ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        // Outputs
        .PLL_POWERDOWN_B    (  ),
        .FABRIC_RESET_N     ( CORERESET_PF_C1_0_FABRIC_RESET_N_0 ) 
        );

//--------IMX477_IF_TOP
IMX477_IF_TOP IMX477_IF_TOP_0(
        // Inputs
        .ARST_N           ( PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE ),
        .BIF_1_TREADY_I   ( IMX477_IF_TOP_0_BIF_1_TREADY ),
        .CAM1_RX_CLK_N    ( CAM1_RX_CLK_N ),
        .CAM1_RX_CLK_P    ( CAM1_RX_CLK_P ),
        .FPGA_POR_N       ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        .INIT_DONE        ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .RESET_N          ( CORERESET_PF_C1_0_FABRIC_RESET_N_0 ),
        .TRNG_RST_N       ( MAC_Hololink_0_CAM1_TRNG_RSTN ),
        .sif_clk          ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .RXD_N            ( RXD_N ),
        .RXD              ( RXD ),
        // Outputs
        .BIF_1_TLAST_O    ( IMX477_IF_TOP_0_BIF_1_TLAST ),
        .BIF_1_TVALID_O   ( IMX477_IF_TOP_0_BIF_1_TVALID ),
        .RX_CLK_G         ( RX_CLK_G_net_0 ),
        .c1_frame_valid_o (  ),
        .BIF_1_TDATA_O    ( IMX477_IF_TOP_0_BIF_1_TDATA ),
        .BIF_1_TKEEP_O    ( IMX477_IF_TOP_0_BIF_1_TKEEP ),
        .BIF_1_TSTRB_O    ( IMX477_IF_TOP_0_BIF_1_TSTRB ),
        .BIF_1_TUSER_O    ( IMX477_IF_TOP_0_BIF_1_TUSER ) 
        );

//--------IMX477_IF_TOP
IMX477_IF_TOP IMX477_IF_TOP_1(
        // Inputs
        .ARST_N           ( PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE ),
        .BIF_1_TREADY_I   ( IMX477_IF_TOP_1_BIF_1_TREADY ),
        .CAM1_RX_CLK_N    ( CAM1_RX_CLK_N_0 ),
        .CAM1_RX_CLK_P    ( CAM1_RX_CLK_P_0 ),
        .FPGA_POR_N       ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        .INIT_DONE        ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .RESET_N          ( CORERESET_PF_C1_0_FABRIC_RESET_N_0 ),
        .TRNG_RST_N       ( MAC_Hololink_0_CAM2_TRNG_RSTN ),
        .sif_clk          ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .RXD_N            ( RXD_N_0 ),
        .RXD              ( RXD_0 ),
        // Outputs
        .BIF_1_TLAST_O    ( IMX477_IF_TOP_1_BIF_1_TLAST ),
        .BIF_1_TVALID_O   ( IMX477_IF_TOP_1_BIF_1_TVALID ),
        .RX_CLK_G         ( RX_CLK_G_0_net_0 ),
        .c1_frame_valid_o ( c1_frame_valid_o_net_0 ),
        .BIF_1_TDATA_O    ( IMX477_IF_TOP_1_BIF_1_TDATA ),
        .BIF_1_TKEEP_O    ( IMX477_IF_TOP_1_BIF_1_TKEEP ),
        .BIF_1_TSTRB_O    ( IMX477_IF_TOP_1_BIF_1_TSTRB ),
        .BIF_1_TUSER_O    ( IMX477_IF_TOP_1_BIF_1_TUSER ) 
        );

//--------IMX477_IF_TOP
IMX477_IF_TOP IMX477_IF_TOP_2(
        // Inputs
        .ARST_N           ( PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE ),
        .BIF_1_TREADY_I   ( IMX477_IF_TOP_2_BIF_1_TREADY ),
        .CAM1_RX_CLK_N    ( CAM1_RX_CLK_N_1 ),
        .CAM1_RX_CLK_P    ( CAM1_RX_CLK_P_1 ),
        .FPGA_POR_N       ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        .INIT_DONE        ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .RESET_N          ( CORERESET_PF_C1_0_FABRIC_RESET_N_0 ),
        .TRNG_RST_N       ( MAC_Hololink_0_CAM1_TRNG_RSTN ),
        .sif_clk          ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .RXD_N            ( RXD_N_1 ),
        .RXD              ( RXD_1 ),
        // Outputs
        .BIF_1_TLAST_O    ( IMX477_IF_TOP_2_BIF_1_TLAST ),
        .BIF_1_TVALID_O   ( IMX477_IF_TOP_2_BIF_1_TVALID ),
        .RX_CLK_G         ( RX_CLK_G_1_net_0 ),
        .c1_frame_valid_o (  ),
        .BIF_1_TDATA_O    ( IMX477_IF_TOP_2_BIF_1_TDATA ),
        .BIF_1_TKEEP_O    ( IMX477_IF_TOP_2_BIF_1_TKEEP ),
        .BIF_1_TSTRB_O    ( IMX477_IF_TOP_2_BIF_1_TSTRB ),
        .BIF_1_TUSER_O    ( IMX477_IF_TOP_2_BIF_1_TUSER ) 
        );

//--------IMX477_IF_TOP
IMX477_IF_TOP IMX477_IF_TOP_3(
        // Inputs
        .ARST_N           ( PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE ),
        .BIF_1_TREADY_I   ( IMX477_IF_TOP_3_BIF_1_TREADY ),
        .CAM1_RX_CLK_N    ( CAM1_RX_CLK_N_2 ),
        .CAM1_RX_CLK_P    ( CAM1_RX_CLK_P_2 ),
        .FPGA_POR_N       ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        .INIT_DONE        ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .RESET_N          ( CORERESET_PF_C1_0_FABRIC_RESET_N_0 ),
        .TRNG_RST_N       ( MAC_Hololink_0_CAM1_TRNG_RSTN ),
        .sif_clk          ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .RXD_N            ( RXD_N_2 ),
        .RXD              ( RXD_2 ),
        // Outputs
        .BIF_1_TLAST_O    ( IMX477_IF_TOP_3_BIF_1_TLAST ),
        .BIF_1_TVALID_O   ( IMX477_IF_TOP_3_BIF_1_TVALID ),
        .RX_CLK_G         ( RX_CLK_G_2_net_0 ),
        .c1_frame_valid_o (  ),
        .BIF_1_TDATA_O    ( IMX477_IF_TOP_3_BIF_1_TDATA ),
        .BIF_1_TKEEP_O    ( IMX477_IF_TOP_3_BIF_1_TKEEP ),
        .BIF_1_TSTRB_O    ( IMX477_IF_TOP_3_BIF_1_TSTRB ),
        .BIF_1_TUSER_O    ( IMX477_IF_TOP_3_BIF_1_TUSER ) 
        );

//--------MAC_Hololink
MAC_Hololink MAC_Hololink_0(
        // Inputs
        .DI                               ( DI ),
        .Device_Init_Done                 ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .FLASH                            ( FLASH ),
        .IFACE                            ( IFACE ),
        .LANE0_RXD_N_0                    ( LANE0_RXD_N_0 ),
        .LANE0_RXD_N                      ( LANE0_RXD_N ),
        .LANE0_RXD_P_0                    ( LANE0_RXD_P_0 ),
        .LANE0_RXD_P                      ( LANE0_RXD_P ),
        .REF_CLK_0                        ( CLK_IN ),
        .REF_CLK_PAD_N                    ( REF_CLK_PAD_N ),
        .REF_CLK_PAD_P                    ( REF_CLK_PAD_P ),
        .i_sif_clk                        ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .SIF_TARGET_0_i_sif_axis_tvalid_0 ( IMX477_IF_TOP_0_BIF_1_TVALID ),
        .SIF_TARGET_0_i_sif_axis_tlast_0  ( IMX477_IF_TOP_0_BIF_1_TLAST ),
        .SIF_TARGET_1_i_sif_axis_tvalid_1 ( IMX477_IF_TOP_1_BIF_1_TVALID ),
        .SIF_TARGET_1_i_sif_axis_tlast_1  ( IMX477_IF_TOP_1_BIF_1_TLAST ),
        .SIF_TARGET_2_i_sif_axis_tvalid_2 ( IMX477_IF_TOP_2_BIF_1_TVALID ),
        .SIF_TARGET_2_i_sif_axis_tlast_2  ( IMX477_IF_TOP_2_BIF_1_TLAST ),
        .SIF_TARGET_3_i_sif_axis_tvalid_3 ( IMX477_IF_TOP_3_BIF_1_TVALID ),
        .SIF_TARGET_3_i_sif_axis_tlast_3  ( IMX477_IF_TOP_3_BIF_1_TLAST ),
        .SIF_TARGET_0_i_sif_axis_tdata_0  ( IMX477_IF_TOP_0_BIF_1_TDATA ),
        .SIF_TARGET_0_i_sif_axis_tkeep_0  ( IMX477_IF_TOP_0_BIF_1_TKEEP ),
        .SIF_TARGET_0_i_sif_axis_tuser_0  ( IMX477_IF_TOP_0_BIF_1_TUSER_0 ),
        .SIF_TARGET_1_i_sif_axis_tdata_1  ( IMX477_IF_TOP_1_BIF_1_TDATA ),
        .SIF_TARGET_1_i_sif_axis_tkeep_1  ( IMX477_IF_TOP_1_BIF_1_TKEEP ),
        .SIF_TARGET_1_i_sif_axis_tuser_1  ( IMX477_IF_TOP_1_BIF_1_TUSER_0 ),
        .SIF_TARGET_2_i_sif_axis_tdata_2  ( IMX477_IF_TOP_2_BIF_1_TDATA ),
        .SIF_TARGET_2_i_sif_axis_tkeep_2  ( IMX477_IF_TOP_2_BIF_1_TKEEP ),
        .SIF_TARGET_2_i_sif_axis_tuser_2  ( IMX477_IF_TOP_2_BIF_1_TUSER_0 ),
        .SIF_TARGET_3_i_sif_axis_tdata_3  ( IMX477_IF_TOP_3_BIF_1_TDATA ),
        .SIF_TARGET_3_i_sif_axis_tkeep_3  ( IMX477_IF_TOP_3_BIF_1_TKEEP ),
        .SIF_TARGET_3_i_sif_axis_tuser_3  ( IMX477_IF_TOP_3_BIF_1_TUSER_0 ),
        // Outputs
        .CAM1_EN                          ( CAM1_EN_0 ),
        .CAM1_TRNG_RSTN                   ( MAC_Hololink_0_CAM1_TRNG_RSTN ),
        .CAM2_EN                          ( CAM2_EN_net_0 ),
        .CAM2_TRNG_RSTN                   ( MAC_Hololink_0_CAM2_TRNG_RSTN ),
        .DO                               ( DO_net_0 ),
        .LANE0_TXD_N_0                    ( LANE0_TXD_N_0_net_0 ),
        .LANE0_TXD_N                      ( LANE0_TXD_N_net_0 ),
        .LANE0_TXD_P_0                    ( LANE0_TXD_P_0_net_0 ),
        .LANE0_TXD_P                      ( LANE0_TXD_P_net_0 ),
        .LED1                             ( LED1_net_0 ),
        .OUT2_FABCLK_0                    ( MAC_Hololink_0_OUT2_FABCLK_0_0 ),
        .pps_stretch_o                    ( pps_stretch_o_net_0 ),
        .OUT3_FABCLK_0                    ( CAM3_CLK_net_0 ),
        .PLL_LOCK_0                       ( MAC_Hololink_0_PLL_LOCK_0 ),
        .SIF_TARGET_0_o_sif_axis_tready_0 ( IMX477_IF_TOP_0_BIF_1_TREADY ),
        .SIF_TARGET_1_o_sif_axis_tready_1 ( IMX477_IF_TOP_1_BIF_1_TREADY ),
        .SIF_TARGET_2_o_sif_axis_tready_2 ( IMX477_IF_TOP_2_BIF_1_TREADY ),
        .SIF_TARGET_3_o_sif_axis_tready_3 ( IMX477_IF_TOP_3_BIF_1_TREADY ),
        // Inouts
        .CAM1_SCL                         ( CAM1_SCL ),
        .CAM1_SDA                         ( CAM1_SDA ),
        .CAM2_SCL                         ( CAM2_SCL ),
        .CAM2_SDA                         ( CAM2_SDA ),
        .CLK                              ( CLK ),
        .EEPROM_SCL                       ( EEPROM_SCL ),
        .EEPROM_SDA                       ( EEPROM_SDA ),
        .SS                               ( SS ),
        .CAM3_SCL                         ( CAM3_SCL ),
        .CAM3_SDA                         ( CAM3_SDA ),
        .CAM4_SDA                         ( CAM4_SDA ),
        .CAM4_SCL                         ( CAM4_SCL ),
        .GPIO                             ( GPIO ) 
        );

//--------PF_INIT_MONITOR_C0
PF_INIT_MONITOR_C0 PF_INIT_MONITOR_C0_0(
        // Outputs
        .FABRIC_POR_N               ( PF_INIT_MONITOR_C0_0_FABRIC_POR_N_0 ),
        .PCIE_INIT_DONE             (  ),
        .USRAM_INIT_DONE            (  ),
        .SRAM_INIT_DONE             (  ),
        .DEVICE_INIT_DONE           ( PF_INIT_MONITOR_C0_0_DEVICE_INIT_DONE_0 ),
        .XCVR_INIT_DONE             (  ),
        .USRAM_INIT_FROM_SNVM_DONE  (  ),
        .USRAM_INIT_FROM_UPROM_DONE (  ),
        .USRAM_INIT_FROM_SPI_DONE   (  ),
        .SRAM_INIT_FROM_SNVM_DONE   (  ),
        .SRAM_INIT_FROM_UPROM_DONE  (  ),
        .SRAM_INIT_FROM_SPI_DONE    (  ),
        .AUTOCALIB_DONE             ( PF_INIT_MONITOR_C0_0_AUTOCALIB_DONE ) 
        );


endmodule
