##################################################################################################################################################
#-- Copyright 2025-2026 Microchip Technology Inc. and its subsidiaries
#--
#-- Redistribution and use in source and binary forms, with or without
#-- modification, are permitted provided that the following conditions
#-- are met:
#-- 1. Redistributions of source code must retain the above copyright
#--    notice, this list of conditions and the following disclaimer.
#-- 2. Redistributions in binary form must reproduce the above copyright
#--    notice, this list of conditions and the following disclaimer in the
#--    documentation and/or other materials provided with the distribution.
#-- 3. Neither the name of Microchip Technology Inc. nor the names of its
#--    contributors may be used to endorse or promote products derived from
#--    this software without specific prior written permission.
#--
#-- THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
#-- AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#-- IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#-- DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#-- FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#-- DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#-- SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#-- CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#-- OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#-- OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
##################################################################################################################################################
# Import source files
#
import_files -hdl_source {../rtl/MAC_Hololink/HSB_AXIS.v}
import_files -hdl_source {../rtl/misc/buffer.v}
import_files -hdl_source {../rtl/MAC_Hololink/HOLOLINK_def.svh}
import_files -hdl_source {../rtl/MAC_Hololink/HOLOLINK_top_wrapper.v}
import_files -hdl_source {../rtl/MAC_Hololink/HoloLink_SD.v}
import_files -hdl_source {../rtl/MAC_Hololink/MAC_BaseR.v}
import_files -hdl_source {../rtl/MAC_Hololink/MAC_Hololink.v}
import_files -hdl_source {../rtl/IMX477_IF/IMX477_IF_TOP.v}
import_files -hdl_source {../rtl/IMX477_IF/CAM_IOD_TIP_TOP.v}
import_files -hdl_source {../rtl/MAC_Hololink/MAC_to_AXIS.v}
import_files -hdl_source {../rtl/misc/pps_stretch.v}
import_files -hdl_source {./NV_HSB_IP_flat.sv}

build_design_hierarchy 

source ./ip/CoreAPB3_C1.tcl 
source ./ip/CORE10GMAC_C0.tcl 
source ./ip/COREABC_C0.tcl 
source ./ip/CoreAPB3_C0.tcl 
source ./ip/PF_TX_PLL_C0.tcl 
source ./ip/PF_XCVR_ERM_C0.tcl 
source ./ip/CORERESET_PF_C1.tcl 
source ./ip/PF_IOD_GENERIC_RX_C1.tcl 
source ./ip/MIPI_TRAINING_LITE_C0.tcl 
source ./ip/MIPI_TRAINING_LITE_C1.tcl 
source ./ip/MIPI_TRAINING_LITE_C2.tcl 
source ./ip/MIPI_TRAINING_LITE_C3.tcl 
source ./ip/mipicsi2rxdecoderPF_C0.tcl
source ./ip/PF_CCC_C2.tcl 
source ./ip/PF_CCC_C1.tcl 
source ./ip/PF_XCVR_REF_CLK_C0.tcl 
source ./ip/PF_INIT_MONITOR_C0.tcl 
source ./ip/PF_SYSTEM_SERVICES_C0.tcl 

build_design_hierarchy 

#source ./src/components/top.tcl 
import_files -hdl_source {../rtl/top/PF_ESB_top.v}

# Set top level module
build_design_hierarchy 
set_root -module {PF_ESB_top::work} 

save_project
puts "Design generated successfully\n"
