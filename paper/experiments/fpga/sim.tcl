# Cycle-exact MicroBlaze-V (RISC-V) system for behavioural simulation, built in batch mode (no board, no bitstream):
#   vivado -mode batch -source sim.tcl -tclargs <workdir> <C_USE_MULDIV> <C_USE_FPU> <program.elf>
# The CPU counters are disabled: with them the simulation runs ~50x slower; cycles are counted by the testbench.
# Block design: CPU + 128 KB local memory (LMB BRAM) + reset; the peripheral AXI port is external and served by tb.v.
# The ELF is associated with the CPU for simulation, so the BRAM is initialised with it. The design is compiled and
# elaborated; the simulation itself is run by exp_fpga.py (xsim tb_behav -R in <workdir>/mbv.sim/sim_1/behav/xsim).
lassign $argv work muldiv fpu elf
set here [file dirname [file normalize [info script]]]
create_project -force mbv $work -part xc7a35tcpg236-1
create_bd_design d
create_bd_cell -type ip -vlnv xilinx.com:ip:microblaze_riscv:1.0 cpu
apply_bd_automation -rule xilinx.com:bd_rule:microblaze_riscv -config { axi_intc {0} axi_periph {Disabled} cache {None} \
  clk {New External Port} cores {1} debug_module {None} ecc {None} local_mem {128KB} preset {None}} [get_bd_cells cpu]
set_property -dict [list CONFIG.C_D_AXI 1 CONFIG.C_USE_COUNTERS 0 CONFIG.C_USE_SSTC 0 CONFIG.C_USE_MULDIV $muldiv CONFIG.C_USE_FPU $fpu] [get_bd_cells cpu]
make_bd_intf_pins_external [get_bd_intf_pins cpu/M_AXI_DP]
make_bd_pins_external [get_bd_pins rst_Clk_100M/ext_reset_in]
assign_bd_address
set_property offset 0x44A00000 [get_bd_addr_segs cpu/Data/SEG_M_AXI_DP_0_Reg]
validate_bd_design
save_bd_design
generate_target simulation [get_files d.bd]
make_wrapper -files [get_files d.bd] -top
add_files -norecurse [glob $work/mbv.gen/sources_1/bd/d/hdl/d_wrapper.v]
add_files -fileset sim_1 -norecurse $here/tb.v
set_property top tb [get_filesets sim_1]
add_files -fileset sim_1 -norecurse $elf
set_property SCOPED_TO_REF d [get_files -all -of_objects [get_filesets sim_1] [file tail $elf]]
set_property SCOPED_TO_CELLS {cpu} [get_files -all -of_objects [get_filesets sim_1] [file tail $elf]]
set_property -name {xsim.elaborate.debug_level} -value {off} -objects [get_filesets sim_1]
launch_simulation -simset sim_1 -mode behavioral -step compile
launch_simulation -simset sim_1 -mode behavioral -step elaborate
