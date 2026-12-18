# #################################################################################################################################################
# -- Copyright 2025-2026 Microchip Technology Inc. and its subsidiaries
# --
# -- Subject to your compliance with the terms and conditions of the license agreement accompanying
# -- this RTL, you may use this Microchip RTL and any derivatives exclusively with Microchip
# -- products. You are responsible for complying with third party license terms applicable to your
# -- use of third party RTL (including open source RTL) that may accompany this Microchip RTL.
# --
# -- Redistribution and use in source and binary forms, with or without
# -- modification, are permitted provided that the following conditions
# -- are met:
# -- 1. Redistributions of source code must retain the above copyright
# --    notice, this list of conditions and the following disclaimer.
# -- 2. Redistributions in binary form must reproduce the above copyright
# --    notice, this list of conditions and the following disclaimer in the
# --    documentation and/or other materials provided with the distribution.
# -- 3. Neither the name of Microchip Technology Inc. nor the names of its
# --    contributors may be used to endorse or promote products derived from
# --    this software without specific prior written permission.
# --
# -- THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
# -- AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# -- IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# -- DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# -- FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# -- DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# -- SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# -- CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# -- OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# -- OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# #################################################################################################################################################
# Exporting Component Description of PF_IOD_GENERIC_RX_C1 to TCL
# Family: PolarFire
# Part Number: MPF200T-1FCG784E
# Create and Configure the core component PF_IOD_GENERIC_RX_C1
create_and_configure_core -core_vlnv Actel:SystemBuilder:PF_IOD_GENERIC_RX:$PF_IOD_GENERIC_RXver -component_name {PF_IOD_GENERIC_RX_C1} -params {\
"BCLKSCLK_TRN_DIR:BACKWARD" \
"CLOCK_DELAY_VALUE:0" \
"DATA_RATE:1050" \
"DATA_RATIO:8" \
"DATA_WIDTH:7" \
"DDR_MODE:DDR" \
"DELAY_LINE_SIMULATION_MODE_EN:false" \
"DYN_USE_WIDE_MODE:false" \
"EXPOSE_CLK_TRAIN_PORTS:false" \
"EXPOSE_DYNAMIC_DELAY_CTRL:false" \
"EXPOSE_EXTRA_TRAINING_PORTS:false" \
"EXPOSE_FA_CLK_DATA:false" \
"EXPOSE_RX_RAW_DATA:false" \
"FABRIC_CLK_SOURCE:GLOBAL" \
"FRACTIONAL_CLOCK_RATIO:RATIO" \
"ICB_BCLK_OFFSET:0" \
"ICB_USE_WIDE_MODE:true" \
"IO_NUMBER:4" \
"NEED_LANECTRL:false" \
"NEED_TIP:false" \
"PLL_BCLK_OFFSET:3" \
"RATIO:4" \
"RXCTL_SPLIT_WIDTH:1" \
"RXD_LVDS_FAILSAFE_EN:false" \
"RXD_SPLIT_WIDTH:4" \
"RX_BIT_SLIP_EN:false" \
"RX_CLK_DIFFERENTIAL:true" \
"RX_CLK_LVDS_FAILSAFE_EN:false" \
"RX_CLK_SOURCE:HS_IO_CLK" \
"RX_CLK_TO_DATA:DYNAMIC" \
"RX_DATA_BUS_MODE:RX_DATA_PER_IO" \
"RX_DATA_DIFFERENTIAL:true" \
"RX_ENABLED:true" \
"RX_INTERFACE_NAME:RX_DDRX_B_G_DYN" \
"RX_IOG_ARCHETYPE:RX_DDRX_L_DYN_X4" \
"RX_MIPI_MODE:true" \
"SIMULATION_MODE:FULL" \
"USE_SHARED_PLL:false" \
"X1_ADD_DELAY_LINE_ON_CLOCK:false" }
# Exporting Component Description of PF_IOD_GENERIC_RX_C1 to TCL done
