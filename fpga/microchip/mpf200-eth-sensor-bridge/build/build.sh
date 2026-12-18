#=================================================================================================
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
#=================================================================================================

#PATH TO LIBERO TOOL
LIBERO_PATH=/c/Microchip/Libero_SoC_2026.1

#LICENSE FILE PATH
#Libero License file must be exported to the variable LM_LICENSE_FILE via "export LM_LICENSE_FILE=<PATH>"

#FLATTEN NV HSB IP into 1 FILE
echo "Step 1: merging NV HSB IP into NV_HSB_IP_flat.sv"
if ! perl merge_files.pl; then
    echo "BUILD FAILED: merge_files.pl did not complete successfully. Libero was NOT started."
    exit 1
fi
echo "Step 1 passed: merge_files.pl completed"

#RUN script.tcl BUILD
echo "Step 2: running Libero script.tcl"
if ! "${LIBERO_PATH}/Libero_SoC/Designer/bin/libero" SCRIPT:script.tcl; then
    echo "BUILD FAILED: Libero script.tcl returned an error."
    exit 1
fi
echo "Step 2 passed: build finished"