##################################################################################################################################################
#-- Copyright 2025-2026 Microchip Technology Inc. and its subsidiaries
#--
#-- Subject to your compliance with the terms and conditions of the license agreement accompanying
#-- this RTL, you may use this Microchip RTL and any derivatives exclusively with Microchip
#-- products. You are responsible for complying with third party license terms applicable to your
#-- use of third party RTL (including open source RTL) that may accompany this Microchip RTL.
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
# Generate FPGA Array Data
## run_tool -name GENERATEPROGRAMMINGDATA
# Generate FPGA Array Data
## run_tool -name GENERATEPROGRAMMINGDATA
run_tool_wrapper "run_tool -name GENERATEPROGRAMMINGDATA"

                  
# Configure and generate Design Initialization Data and Memories
# The following can be configured:
#   - Design initialization source - sNVM/uPROM/SPI-Flash
#   - sNVM user clients
#   - uPROM user clients
#   - Fabric RAM initialization content
#   - SPI-Flash user clients
# Examples TBD
#
# Example for configuring user snvm clients 
# Note that if using relative path, the path to the mem file specified in the SNVM.cfg file is relative to the libero *.prjx file. So please adjust the path according to the project location and where the SNVM.cfg and mem files are located. 
#configure_snvm -cfg_file {../snvm/SNVM.cfg} 

#configure_ram -cfg_file {./src/cfg/UPROM.cfg}


generate_design_initialization_data
    
# Configure and generate programming file data
# Examples for configuring the programming files TBD

configure_tool \
         -name {GENERATEPROGRAMMINGFILE} \
         -params {program_fabric:true} \
         -params {program_security:false} \
         -params {program_snvm:true} \
         -params {sanitize_snvm:false} 

## run_tool -name GENERATEPROGRAMMINGFILE		 
run_tool_wrapper "run_tool -name GENERATEPROGRAMMINGFILE"

puts "Programmingfile generated successfully\n"
    
# Export STAPL file
export_bitstream_file \
         -file_name ${Prjname} \
         -export_dir ${PrjLocation}/designer/PF_ESB_top/export \
         -format {SPI PPD} \
         -for_ihp 0 \
         -limit_SVF_file_size 0 \
         -limit_SVF_file_by_max_filesize_or_vectors {} \
         -svf_max_filesize {} \
         -svf_max_vectors {} \
         -master_file 0 \
         -master_file_components {} \
         -encrypted_uek1_file 0 \
         -encrypted_uek1_file_components {} \
         -encrypted_uek2_file 0 \
         -encrypted_uek2_file_components {} \
         -trusted_facility_file 1 \
         -trusted_facility_file_components {FABRIC SNVM} \
         -zeroization_likenew_action 0 \
         -zeroization_unrecoverable_action 0 \
         -master_backlevel_bypass 0 \
         -uek1_backlevel_bypass 0 \
         -uek2_backlevel_bypass 0 \
         -master_include_plaintext_passkey 0 \
         -uek1_include_plaintext_passkey 0 \
         -uek2_include_plaintext_passkey 0 \
         -sanitize_snvm 0 

puts "Exported bit stream successfully\n"

# Export Programming Job
# Programming job files can be imported in FlasPro Express standalone for programming the device
export_prog_job \
    -job_file_name ${Prjname} \
    -export_dir ${PrjLocation}/designer/PF_ESB_top/export \
    -bitstream_file_type {TRUSTED_FACILITY} \
    -bitstream_file_components {FABRIC SNVM} \
    -program_design 1 \
    -program_spi_flash 0 \
	-zeroization_likenew_action 0 \
    -zeroization_unrecoverable_action 0 \
    -include_plaintext_passkey 0 \
	-design_bitstream_format {PPD} \
    -prog_optional_procedures {} \
    -skip_recommended_procedures {} \
    -sanitize_snvm 0 

puts "Exported job file successfully\n"


set BitfileDir [file normalize [file join [pwd] .. bitfile]]
set ExportDir  ${PrjLocation}/designer/PF_ESB_top/export
file mkdir $BitfileDir
foreach ext {ppd spi job} {
    set src ${ExportDir}/${Prjname}.${ext}
    if {![file exists $src]} {
        puts "ERROR: expected export file not found: $src"
        return -code error "missing export file: $src"
    }
    file copy -force -- $src [file join $BitfileDir ${Prjname}.${ext}]
}
puts "Bit files copied to $BitfileDir\n"
puts "Full design flow passed execution\n"	

