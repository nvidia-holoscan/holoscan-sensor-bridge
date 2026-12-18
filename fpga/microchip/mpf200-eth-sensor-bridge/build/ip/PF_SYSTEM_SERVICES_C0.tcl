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
# Exporting Component Description of PF_SYSTEM_SERVICES_C0 to TCL
# Family: PolarFire
# Part Number: MPF200T-1FCG784E
# Create and Configure the core component PF_SYSTEM_SERVICES_C0
create_and_configure_core -core_vlnv Actel:SgCore:PF_SYSTEM_SERVICES:$PF_SYSTEM_SERVICESver -component_name {PF_SYSTEM_SERVICES_C0} -params {\
"AUTHBITSTREAM:true"  \
"AUTHIAPIMG:true"  \
"DCSERVICE:true"  \
"DIGESTCHECK:true"  \
"DIGSIGSERVICE:true"  \
"DVSERVICE:true"  \
"FF_MAILBOX_ADDR:0x100"  \
"FF_MAILBOX_ADDR_HEX_RANGE:32"  \
"FF_TIMEOUT_VAL:0x20000000"  \
"FF_TIMEOUT_VAL_HEX_RANGE:32"  \
"FFSERVICE:false"  \
"IAPAUTOUPD:true"  \
"IAPSERVICE:true"  \
"NONCESERVICE:true"  \
"OSC_2MHZ_ON:false"  \
"PUFEMSERVICE:true"  \
"QUERYSECSERVICE:true"  \
"RDDEBUGINFO:true"  \
"RDDIGEST:true"  \
"RDENVMPARAMETERS:false"  \
"SECNVMRD:true"  \
"SECNVMWR:true"  \
"SNSERVICE:true"  \
"UCSERVICE:true"   }
# Exporting Component Description of PF_SYSTEM_SERVICES_C0 to TCL done
