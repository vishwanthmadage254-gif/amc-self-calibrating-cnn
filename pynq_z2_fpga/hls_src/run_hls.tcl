# ==============================================================================
# Vivado HLS 2018.3 / Vitis HLS Synthesis Script for PYNQ-Z2 (xc7z020clg400-1)
# Usage (in Vivado HLS Command Prompt):
#   cd E:\PBL DCS\pynq_z2_fpga\hls_src
#   vivado_hls -f run_hls.tcl
# ==============================================================================

open_project -reset amc_hls_proj
set_top amc_cnn_accel

add_files amc_cnn_accel.cpp
add_files amc_cnn_accel.h
add_files amc_weights_int8.h
add_files -tb tb_amc_cnn.cpp
add_files -tb golden_vectors.h

open_solution -reset "sol_pynq_z2"
set_part {xc7z020clg400-1}
create_clock -period 10 -name default

# 1. C-Simulation (verifies 100% agreement with Python & MATLAB INT8 golden vectors)
csim_design

# 2. C-to-RTL Synthesis (generates LUT/FF/DSP/BRAM & latency reports)
csynth_design

# 3. Export IP Core for Vivado Block Design (IP Catalog)
export_design -rtl verilog -format ip_catalog -description "Self-Calibrating INT8 AMC CNN Accelerator" -vendor "rvce.dcs" -library "amc" -version "1.0"

exit
