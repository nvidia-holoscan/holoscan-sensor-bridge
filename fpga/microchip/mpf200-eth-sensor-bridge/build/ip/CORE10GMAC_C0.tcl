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
# Exporting Component Description of CORE10GMAC_C0 to TCL
# Family: PolarFire
# Part Number: MPF200T-1FCG784E
# Create and Configure the core component CORE10GMAC_C0
create_and_configure_core -core_vlnv Actel:DirectCore:CORE10GMAC:$CORE10GMACver -component_name {CORE10GMAC_C0} -params {\
"C36_DISABLE:1"  \
"CFG_CPU_ASYNC_TO_CNT:80"  \
"CFG_CPU_ASYNC_TO_EN:false"  \
"CFG_MAC_RX_CHECK_LT:false"  \
"CFG_MAC_RX_FIFO_DEPTH:256"  \
"CFG_MAC_RX_LPBK_LOCAL_EN:false"  \
"CFG_MAC_RX_PREAMBLE:false"  \
"CFG_MAC_TX_CHECK_LT:false"  \
"CFG_MAC_TX_FIFO_DEPTH:256"  \
"CFG_MAC_TX_IFG_CNT:12"  \
"CFG_MAC_TX_LPBK_LOCAL_EN:false"  \
"CFG_MAC_TX_PREAMBLE:false"  \
"CFG_PAUSE_RX_CHECK_PMC:true"  \
"CFG_PAUSE_RX_CHECK_PUC:false"  \
"CFG_PAUSE_RX_EN:0"  \
"CFG_PAUSE_TX_EN:0"  \
"CFG_PAUSE_TX_TIMER:false"  \
"CFG_PCS73_RX_GRBX_EN:true"  \
"CFG_SYS_MAC_RX_GFC:false"  \
"CWC:2"  \
"PCS73_LPBK_SIM:0"  \
"PTP_DISABLE:1"  \
"RX_MAC_STATS_PKT_BROADCAST_CNT_EN:false"  \
"RX_MAC_STATS_PKT_CONTROL_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_FCS_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_FRM_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_LEN_CHECK_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_LEN_LONG_CNT_EN:false"  \
"RX_MAC_STATS_PKT_ERR_LEN_SHORT_CNT_EN:false"  \
"RX_MAC_STATS_PKT_MULTICASE_CNT_EN:false"  \
"RX_MAC_STATS_PKT_OK_CNT_EN:false"  \
"RX_MAC_STATS_PKT_PAD_CNT_EN:false"  \
"RX_MAC_STATS_PKT_PAUSE_CNT_EN:false"  \
"RX_MAC_STATS_PKT_VLAN_CNT_EN:false"  \
"SWC:2"  \
"TX_MAC_STATS_PKT_BROADCAST_CNT_EN:false"  \
"TX_MAC_STATS_PKT_CONTROL_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_FCS_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_FRM_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_LEN_CHECK_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_LEN_LONG_CNT_EN:false"  \
"TX_MAC_STATS_PKT_ERR_LEN_SHORT_CNT_EN:false"  \
"TX_MAC_STATS_PKT_MULTICASE_CNT_EN:false"  \
"TX_MAC_STATS_PKT_OK_CNT_EN:false"  \
"TX_MAC_STATS_PKT_PAD_CNT_EN:false"  \
"TX_MAC_STATS_PKT_PAUSE_CNT_EN:false"  \
"TX_MAC_STATS_PKT_VLAN_CNT_EN:false"  \
"TYPE_10G:0"   }
# Exporting Component Description of CORE10GMAC_C0 to TCL done
