#-------------------------------------------------------------------------------------------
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
# -------------------------------------------------------------------------------------------
# Link Netlist optimization constraints (FDC/NDC) and associate constraints to Synthesis tool
#   - FDC contains SynplifyPro attribute / constraints
#   - NDC contains Libero netlist optimization attributes / constraints
# Below is an example
##create_links \
#    -net_fdc {./src/constraints/net_fdc_constraints.fdc}
##organize_tool_files -tool {SYNTHESIZE} \
#    -file {./src/constraints/net_fdc_constraints.fdc} \
#    -module {PF_ESB_top::work} \
#    -input_type {constraint}
##create_links \
#    -ndc {./src/constraints/ndc_constraints.ndc}
##organize_tool_files -tool {SYNTHESIZE} \
#    -file ${PrjLocation}/constraints/ndc_constraints.ndc \
#    -module {PF_ESB_top::work} \
#    -input_type {constraint}

# -------------------------------------------------------------------------------------------
# Link I/O constraints (PDC) and associate constraints to Place and route tool
    
import_files -io_pdc {./constraints/io_constraints.pdc}
 
# -------------------------------------------------------------------------------------------
# Link Floorplanning constraints (PDC) and associate constraints to Place and route tool
# Below is an example
import_files -fp_pdc {./constraints/fp_constraints.pdc}

# -------------------------------------------------------------------------------------------
# Derive SDC constraints from the design and the configured cores generated constraints
derive_constraints_sdc

# -------------------------------------------------------------------------------------------
# Link user SDC constraints (not expressed by the derived constraints)
# and optionally associate to Synthesis, Place and Route and Timing Verification as needed
# Below is an example
import_files -sdc {./constraints/timing_user_constraints.sdc}
organize_tool_files -tool {SYNTHESIZE} \
    -file ${PrjLocation}/constraint/PF_ESB_top_derived_constraints.sdc \
    -module {PF_ESB_top::work} \
    -input_type {constraint}
organize_tool_files -tool {PLACEROUTE} \
    -file ${PrjLocation}/constraint/PF_ESB_top_derived_constraints.sdc \
    -file ${PrjLocation}/constraint/timing_user_constraints.sdc \
    -file ${PrjLocation}/constraint/io/io_constraints.pdc \
    -file ${PrjLocation}/constraint/fp/fp_constraints.pdc \
    -module {PF_ESB_top::work} \
    -input_type {constraint}
organize_tool_files -tool {VERIFYTIMING} \
    -file ${PrjLocation}/constraint/PF_ESB_top_derived_constraints.sdc \
    -file ${PrjLocation}/constraint/timing_user_constraints.sdc \
    -module {PF_ESB_top::work} \
    -input_type {constraint}

## run_tool -name {CONSTRAINT_MANAGEMENT}
run_tool_wrapper "run_tool -name {CONSTRAINT_MANAGEMENT}"

save_project
puts "Imported and derived constraints successfully\n"
