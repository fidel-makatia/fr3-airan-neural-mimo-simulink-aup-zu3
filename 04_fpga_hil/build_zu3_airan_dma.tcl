# ==============================================================================
# Vivado 2026.1 Synthesis, Place & Route, Bitstream, and XSA Hardware Export
# Target: Real Digital AUP-ZU3 (xczu3eg-sfvc784-2-e)
# System: 6G FR3 (12.80 GHz) AI-RAN 240-DSP Deep-Unfolded 8x4 MU-MIMO Equalizer
#         over 128-bit AXI4-Stream Hardware DMA (`axi_dma` <-> `S_AXI_LPD` OCM)
# ==============================================================================

set_param general.maxThreads 8

set script_dir [file normalize [file dirname [info script]]]
set proj_root  [file normalize "$script_dir/.."]
set hdl_dir    [file normalize "$proj_root/03_simulink_rtl/hdlsrc/airan_du_mimo_200dsp"]
set export_dir [file normalize "$script_dir/export"]
file mkdir $export_dir

set build_dir  [file normalize "$::env(TEMP)/vivado_airan_zu3_build"]
if {[file exists $build_dir]} {
    file delete -force $build_dir
}
file mkdir $build_dir

set part_name "xczu3eg-sfvc784-2-e"
create_project airan_zu3_proj $build_dir -part $part_name -force
set_property target_language Verilog [current_project]

set rtl_files [glob -nocomplain "$hdl_dir/*.v"]
if {[llength $rtl_files] == 0} {
    error "No Simulink HDL Coder Verilog files found in $hdl_dir"
}
add_files -norecurse $rtl_files
add_files -norecurse "$script_dir/rtl/airan_axis_dma_top.v"
add_files -fileset constrs_1 -norecurse "$script_dir/constraints/aup_zu3_airan.xdc"
update_compile_order -fileset sources_1

create_bd_design "sys"

# 1. Zynq UltraScale+ MPSoC Processing System (LPD Control Master + 128-bit LPD OCM DMA Slave)
set psu [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 psu]
set_property -dict [list \
    CONFIG.PSU__DDRC__ENABLE {0} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {125} \
    CONFIG.PSU__NUM_FABRIC_RESETS {1} \
    CONFIG.PSU__UART1__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__UART1__PERIPHERAL__IO {MIO 32 .. 33} \
    CONFIG.PSU__UART1__BAUD_RATE {115200} \
    CONFIG.PSU__USE__M_AXI_GP0 {0} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP6 {1} \
    CONFIG.PSU__SAXIGP6__DATA_WIDTH {128} \
] $psu

set act_fclk_mhz [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $psu]
puts "\[VIVADO-AIRAN\] Actual ZynqMP PL0 Clock Frequency = $act_fclk_mhz MHz"
set fp_clk [open "$export_dir/pl_clock_mhz.txt" "w"]
puts $fp_clk $act_fclk_mhz
close $fp_clk

# 2. Reset, AXI4-Lite Control SmartConnect, 128-bit AXI4 Data DMA SmartConnect, & Hardware AXI_DMA
set rst0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst0]

set smc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] $smc_ctrl

set smc_dma [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_dma]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $smc_dma

set dma0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 dma0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_length_width {20} \
    CONFIG.c_addr_width {32} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_m_axi_mm2s_data_width {128} \
    CONFIG.c_m_axis_mm2s_tdata_width {128} \
    CONFIG.c_mm2s_burst_size {64} \
    CONFIG.c_include_s2mm {1} \
    CONFIG.c_m_axi_s2mm_data_width {128} \
    CONFIG.c_s_axis_s2mm_tdata_width {128} \
    CONFIG.c_s2mm_burst_size {64} \
] $dma0

# 3. 240-DSP48E2 AI-RAN Deep-Unfolded Equalizer (`airan_axis_dma_top`)
set airan_top [create_bd_cell -type module -reference airan_axis_dma_top airan_top]
set led_port  [create_bd_port -dir O -from 3 -to 0 pl_led]

# 4. Clock & Reset Nets
connect_bd_net [get_bd_pins psu/pl_clk0] \
    [get_bd_pins psu/maxihpm0_lpd_aclk] \
    [get_bd_pins psu/saxi_lpd_aclk] \
    [get_bd_pins rst0/slowest_sync_clk] \
    [get_bd_pins smc_ctrl/aclk] \
    [get_bd_pins smc_dma/aclk] \
    [get_bd_pins dma0/s_axi_lite_aclk] \
    [get_bd_pins dma0/m_axi_mm2s_aclk] \
    [get_bd_pins dma0/m_axi_s2mm_aclk] \
    [get_bd_pins airan_top/aclk]

connect_bd_net [get_bd_pins psu/pl_resetn0] [get_bd_pins rst0/ext_reset_in]
connect_bd_net [get_bd_pins rst0/peripheral_aresetn] \
    [get_bd_pins smc_ctrl/aresetn] \
    [get_bd_pins smc_dma/aresetn] \
    [get_bd_pins dma0/axi_resetn] \
    [get_bd_pins airan_top/aresetn]

# 5. Control Plane (PS -> airan_top @ 0x8000_0000 & axi_dma @ 0x8001_0000)
connect_bd_intf_net [get_bd_intf_pins psu/M_AXI_HPM0_LPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI]   [get_bd_intf_pins airan_top/S_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M01_AXI]   [get_bd_intf_pins dma0/S_AXI_LITE]

# 6. High-Throughput 128-bit AXI4-Stream Data Plane (OCM <-> axi_dma <-> 240-DSP airan_top)
connect_bd_intf_net [get_bd_intf_pins dma0/M_AXI_MM2S]    [get_bd_intf_pins smc_dma/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma0/M_AXI_S2MM]    [get_bd_intf_pins smc_dma/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_dma/M00_AXI]    [get_bd_intf_pins psu/S_AXI_LPD]

connect_bd_intf_net [get_bd_intf_pins dma0/M_AXIS_MM2S]   [get_bd_intf_pins airan_top/s_axis]
connect_bd_intf_net [get_bd_intf_pins airan_top/m_axis]   [get_bd_intf_pins dma0/S_AXIS_S2MM]

connect_bd_net [get_bd_pins airan_top/pl_led] $led_port

# 7. Address Assignments
assign_bd_address -offset 0x80000000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces psu/Data] \
    [get_bd_addr_segs airan_top/S_AXI/reg0] -force

assign_bd_address -offset 0x80010000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces psu/Data] \
    [get_bd_addr_segs dma0/S_AXI_LITE/Reg] -force

# Map ZynqMP S_AXI_LPD LPD_LPS_OCM (0xFF00_0000 [16M], covering 256 KB OCM @ 0xFFFC_0000) into AXI_DMA MM2S & S2MM,
# explicitly overriding Vivado's default register-vs-memory precaution via `include_bd_addr_seg`!
assign_bd_address
foreach ex_seg [get_bd_addr_segs -excluded dma0/Data_MM2S/*] {
    include_bd_addr_seg $ex_seg
}
foreach ex_seg [get_bd_addr_segs -excluded dma0/Data_S2MM/*] {
    include_bd_addr_seg $ex_seg
}
set mm2s_segs [get_bd_addr_segs -of_objects [get_bd_addr_spaces dma0/Data_MM2S]]
set s2mm_segs [get_bd_addr_segs -of_objects [get_bd_addr_spaces dma0/Data_S2MM]]
puts "\[VIVADO-AIRAN\] Included MM2S Segments: $mm2s_segs"
puts "\[VIVADO-AIRAN\] Included S2MM Segments: $s2mm_segs"
if {[llength $mm2s_segs] == 0 || [llength $s2mm_segs] == 0} {
    error "Failed to include LPD_LPS_OCM segment in AXI_DMA address spaces!"
}

validate_bd_design
save_bd_design

make_wrapper -files [get_files "$build_dir/airan_zu3_proj.srcs/sources_1/bd/sys/sys.bd"] -top
add_files -norecurse "$build_dir/airan_zu3_proj.gen/sources_1/bd/sys/hdl/sys_wrapper.v"
set_property top sys_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs synth_1 -jobs 6
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "Synthesis failed!"
}

launch_runs impl_1 -to_step write_bitstream -jobs 6
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "Implementation / Bitstream failed!"
}

open_run impl_1
report_utilization -file "$export_dir/utilization_post_impl.rpt"
report_utilization -hierarchical -file "$export_dir/utilization_hier_post_impl.rpt"
report_timing_summary -file "$export_dir/timing_post_impl.rpt"
report_power -file "$export_dir/power_post_impl.rpt"

set bit_src "$build_dir/airan_zu3_proj.runs/impl_1/sys_wrapper.bit"
file copy -force $bit_src "$export_dir/airan_zu3.bit"
write_hw_platform -fixed -include_bit -force -file "$export_dir/airan_zu3.xsa"

close_project
file delete -force $build_dir
puts "\[VIVADO-AIRAN\] Build complete & temp build folder purged! Exports at $export_dir"
