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
//-- File Name                           : pps_stretch.v
//-- Targeted device                     : PolarFire
//-- Description                         : Extends a single pulse to generate a longer-duration pulse.
//--                                       
//=================================================================================================

//`timescale <time_units> / <precision>

module pps_stretch( 
  input      hif_clk_i,
  input      rstn_i,
  input      pps_i,
  output     pps_stretch_o
  );

reg [15 :0] cnt;
reg         pps_stretch;

assign pps_stretch_o =  pps_i | pps_stretch ;

always@(posedge hif_clk_i, negedge rstn_i)
begin
  if(!rstn_i) begin
    cnt            <= 0;
    pps_stretch    <= 0;  
  end
  else begin
    if(pps_i) begin
      cnt         <= 1;
      pps_stretch <= 1;
    end  
    else if (cnt != 0) begin
      cnt         <= cnt + 1;
      pps_stretch <= 1;
    end  
    else begin
      cnt         <= 0;
      pps_stretch <= 0;
    end
  end      
end  
  
  
endmodule

