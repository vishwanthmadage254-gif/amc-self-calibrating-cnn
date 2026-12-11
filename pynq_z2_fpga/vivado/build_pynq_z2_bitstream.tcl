# ==============================================================================
# Vivado 2018.3+ Automated Block Design & Bitstream Generator for PYNQ-Z2
# Target FPGA: Zynq-7020 (xc7z020clg400-1)
#
# Prerequisites:
#   Run `vivado_hls -f run_hls.tcl` inside `hls_src/` first!
#
# Usage (in Vivado Tcl Shell / Command Prompt):
#   cd E:\PBL DCS\pynq_z2_fpga\vivado
#   vivado -mode batch -source build_pynq_z2_bitstream.tcl
# ==============================================================================

set proj_name "amc_pynq_z2_proj"
set proj_dir  "./$proj_name"
set ip_repo   "../hls_src/amc_hls_proj/sol_pynq_z2/impl/ip"
set out_dir   "../pynq_notebook_bundle"

create_project $proj_name $proj_dir -part xc7z020clg400-1 -force

# Add exported Vivado HLS IP core
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

# Create Block Design
create_bd_design "amc_system"

# 1. Instantiate Zynq-7000 Processing System (configured for PYNQ-Z2)
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} [get_bd_cells ps7]

# Enable 100 MHz FCLK0, GP0 Master (for AXI-Lite control), and HP0 Slave (for DDR burst)
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
] [get_bd_cells ps7]

# 2. Instantiate our Self-Calibrating INT8 AMC CNN Accelerator IP
create_bd_cell -type ip -vlnv rvce.dcs:amc:amc_cnn_accel:1.0 amc_cnn_accel_0

# 3. Auto-connect AXI-Lite Control (PS GP0 -> Accelerator CTRL)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config { Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps7/M_AXI_GP0} Slave {/amc_cnn_accel_0/s_axi_CTRL} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins amc_cnn_accel_0/s_axi_CTRL]

# 4. Auto-connect AXI-Master Data (Accelerator gmem -> PS HP0 DDR)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config { Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/amc_cnn_accel_0/m_axi_gmem} Slave {/ps7/S_AXI_HP0} intc_ip {Auto} master_apm {0}} \
    [get_bd_intf_pins ps7/S_AXI_HP0]

validate_bd_design
save_bd_design

# Create HDL wrapper
make_wrapper -files [get_files $proj_dir/$proj_name.srcs/sources_1/bd/amc_system/amc_system.bd] -top
add_files -norecurse $proj_dir/$proj_name.srcs/sources_1/bd/amc_system/hdl/amc_system_wrapper.v

# Run Synthesis, Implementation, and Bitstream Generation
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

# Export Utilization & Timing Reports (for Phase 7 Evaluation!)
open_run impl_1
report_utilization -file "$out_dir/fpga_utilization_report.txt"
report_timing_summary -file "$out_dir/fpga_timing_report.txt"

# Copy .bit and .hwh files into pynq_notebook_bundle for PYNQ-Z2 Overlay!
file copy -force "$proj_dir/$proj_name.runs/impl_1/amc_system_wrapper.bit" "$out_dir/amc_pynq_z2.bit"
file copy -force "$proj_dir/$proj_name.srcs/sources_1/bd/amc_system/hw_handoff/amc_system.hwh" "$out_dir/amc_pynq_z2.hwh"

puts "================================================================"
puts " SUCCESS! Generated PYNQ-Z2 Bitstream & Hardware Handoff:"
puts "   $out_dir/amc_pynq_z2.bit"
puts "   $out_dir/amc_pynq_z2.hwh"
puts "   $out_dir/fpga_utilization_report.txt"
puts "   $out_dir/fpga_timing_report.txt"
puts "================================================================"
exit
