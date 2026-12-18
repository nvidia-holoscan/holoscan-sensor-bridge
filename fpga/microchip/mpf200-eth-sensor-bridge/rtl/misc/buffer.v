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
//-- File Name                           : buffer_lp.v
//-- Targeted device                     : PolarFire
//-- Description                         : Buffer Module  
//--                                       
//--
//=================================================================================================

module buffer_lp  
#( 
    parameter G_LATENCY_CYCLES = 10  // Range 1 to n 
 )
 (
    // Inputs
    input  SYS_CLK_I,
    input  RESETN_I,
    input  DATA_A_I,
    input  DATA_B_I,
    input  DATA_C_I,
    input  DATA_D_I,
    input  DATA_E_I,
    input  DATA_F_I,
    input  DATA_G_I,
    input  DATA_H_I,
    
    // Outputs
    output DATA_A_O,
    output DATA_B_O,
    output DATA_C_O,
    output DATA_D_O,
    output DATA_E_O,
    output DATA_F_O,
    output DATA_G_O,
    output DATA_H_O   // output 
 );

 reg [G_LATENCY_CYCLES : 1] data_A;
 reg [G_LATENCY_CYCLES : 1] data_B;
 reg [G_LATENCY_CYCLES : 1] data_C;
 reg [G_LATENCY_CYCLES : 1] data_D;
 reg [G_LATENCY_CYCLES : 1] data_E;
 reg [G_LATENCY_CYCLES : 1] data_F;
 reg [G_LATENCY_CYCLES : 1] data_G;
 reg [G_LATENCY_CYCLES : 1] data_H;

// Output logic
 assign DATA_A_O = data_A[G_LATENCY_CYCLES];
 assign DATA_B_O = data_B[G_LATENCY_CYCLES];
 assign DATA_C_O = data_C[G_LATENCY_CYCLES];
 assign DATA_D_O = data_D[G_LATENCY_CYCLES];
 assign DATA_E_O = data_E[G_LATENCY_CYCLES];
 assign DATA_F_O = data_F[G_LATENCY_CYCLES];
 assign DATA_G_O = data_G[G_LATENCY_CYCLES];
 assign DATA_H_O = data_H[G_LATENCY_CYCLES];

// Pipeline Logic
 always@(posedge SYS_CLK_I or negedge RESETN_I)
 begin
   if(~RESETN_I)
   begin
     data_A <= {G_LATENCY_CYCLES{1'b1}}; 
     data_B <= {G_LATENCY_CYCLES{1'b1}};
     data_C <= {G_LATENCY_CYCLES{1'b1}};
     data_D <= {G_LATENCY_CYCLES{1'b1}};
     data_E <= {G_LATENCY_CYCLES{1'b1}};
     data_F <= {G_LATENCY_CYCLES{1'b1}};
     data_G <= {G_LATENCY_CYCLES{1'b1}};
     data_H <= {G_LATENCY_CYCLES{1'b1}};
   end
   else
   begin
     data_A <= {data_A[G_LATENCY_CYCLES - 1 : 1] , DATA_A_I};
     data_B <= {data_B[G_LATENCY_CYCLES - 1 : 1] , DATA_B_I};
     data_C <= {data_C[G_LATENCY_CYCLES - 1 : 1] , DATA_C_I};
     data_D <= {data_D[G_LATENCY_CYCLES - 1 : 1] , DATA_D_I};
     data_E <= {data_E[G_LATENCY_CYCLES - 1 : 1] , DATA_E_I};
     data_F <= {data_F[G_LATENCY_CYCLES - 1 : 1] , DATA_F_I};
     data_G <= {data_G[G_LATENCY_CYCLES - 1 : 1] , DATA_G_I};
     data_H <= {data_H[G_LATENCY_CYCLES - 1 : 1] , DATA_H_I};
   end
 end

endmodule