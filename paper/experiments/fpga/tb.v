// Testbench of the cycle-exact MicroBlaze-V experiment (behavioural simulation, no board).
// The block design "d" (sim.tcl) holds the CPU and its 128 KB local memory; its peripheral AXI port is served
// here: a write to 0x44A00000 prints "RESULT <value>", to 0x44A00008 "MARK <clock cycle>" (the cycle in which the
// write reaches the bus; differences of marks are exact cycle counts), to 0x44A00004 ends the simulation.
`timescale 1ns/1ps
module tb;
  reg clk = 0, rstn = 0;
  always #5 clk = ~clk;                      // 100 MHz
  reg [63:0] cyc = 0;
  wire [31:0] awaddr, wdata, araddr;
  wire awvalid, wvalid, bready, arvalid, rready;
  reg bvalid = 0, rvalid = 0;
  wire [2:0] awprot, arprot;
  wire [3:0] wstrb;
  d_wrapper dut (.Clk(clk), .ext_reset_in_0(rstn),
    .M_AXI_DP_0_awaddr(awaddr), .M_AXI_DP_0_awprot(awprot), .M_AXI_DP_0_awvalid(awvalid), .M_AXI_DP_0_awready(awvalid && wvalid && !bvalid),
    .M_AXI_DP_0_wdata(wdata), .M_AXI_DP_0_wstrb(wstrb), .M_AXI_DP_0_wvalid(wvalid), .M_AXI_DP_0_wready(awvalid && wvalid && !bvalid),
    .M_AXI_DP_0_bresp(2'b00), .M_AXI_DP_0_bvalid(bvalid), .M_AXI_DP_0_bready(bready),
    .M_AXI_DP_0_araddr(araddr), .M_AXI_DP_0_arprot(arprot), .M_AXI_DP_0_arvalid(arvalid), .M_AXI_DP_0_arready(arvalid && !rvalid),
    .M_AXI_DP_0_rdata(32'b0), .M_AXI_DP_0_rresp(2'b00), .M_AXI_DP_0_rvalid(rvalid), .M_AXI_DP_0_rready(rready));
  initial begin
    repeat (20) @(posedge clk);
    rstn <= 1;
  end
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (awvalid && wvalid && !bvalid) begin
      bvalid <= 1;
      if (awaddr[3:0] == 0) $display("RESULT %0d", wdata);
      else if (awaddr[3:0] == 8) $display("MARK %0d", cyc);
      else begin $display("DONE %0d", cyc); $finish; end
    end else if (bvalid && bready) bvalid <= 0;
    if (arvalid && !rvalid) rvalid <= 1; else if (rvalid && rready) rvalid <= 0;
  end
endmodule
