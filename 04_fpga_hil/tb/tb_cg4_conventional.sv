`timescale 1ns / 1ps
module tb_cg4_conventional;
    reg          aclk = 1'b0;
    reg          aresetn = 1'b0;
    always #4.0 aclk = ~aclk;

    reg  [127:0] s_tdata  = 128'd0;
    reg          s_tvalid = 1'b0;
    wire         s_tready;
    reg          s_tlast  = 1'b0;

    wire [127:0] m_tdata;
    wire [15:0]  m_tkeep;
    wire         m_tvalid;
    reg          m_tready = 1'b1;
    wire         m_tlast;
    wire [3:0]   pl_led;

    reg  [7:0]   araddr  = 8'd0;
    reg          arvalid = 1'b0;
    wire         arready;
    wire [31:0]  rdata;
    wire [1:0]   rresp;
    wire         rvalid;

    cg4_conventional_axis_dma_top dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axis_tdata(s_tdata), .s_axis_tkeep(16'hFFFF),
        .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(s_tlast),
        .m_axis_tdata(m_tdata), .m_axis_tkeep(m_tkeep),
        .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready), .m_axis_tlast(m_tlast),
        .S_AXI_AWADDR(8'd0), .S_AXI_AWVALID(1'b0), .S_AXI_AWREADY(),
        .S_AXI_WDATA(32'd0), .S_AXI_WSTRB(4'hF), .S_AXI_WVALID(1'b0), .S_AXI_WREADY(),
        .S_AXI_BRESP(), .S_AXI_BVALID(), .S_AXI_BREADY(1'b1),
        .S_AXI_ARADDR(araddr), .S_AXI_ARVALID(arvalid), .S_AXI_ARREADY(arready),
        .S_AXI_RDATA(rdata), .S_AXI_RRESP(rresp), .S_AXI_RVALID(rvalid), .S_AXI_RREADY(1'b1),
        .pl_led(pl_led)
    );

    integer fd_tx, fd_rx, rc, b, out_idx, mismatches;
    integer t0, t1, t2, t3, t4, t5, t6, t7;
    reg signed [15:0] tx_mem [0:4367][0:7];
    reg signed [15:0] rx_exp [0:3275][0:7];
    reg signed [15:0] got_w  [0:7];

    initial begin
        fd_tx = $fopen("../02_sionna_airan/export/axis_dma_tx_4368x8_s16.csv", "r");
        fd_rx = $fopen("../02_sionna_airan/export/golden_cg4_conventional_rx_3276x8_s16.csv", "r");
        if (fd_tx == 0 || fd_rx == 0) begin
            $display("FATAL: could not open CSV vectors");
            $finish;
        end
        for (b = 0; b < 4368; b = b + 1) begin
            rc = $fscanf(fd_tx, "%d,%d,%d,%d,%d,%d,%d,%d\n", t0,t1,t2,t3,t4,t5,t6,t7);
            tx_mem[b][0]=t0; tx_mem[b][1]=t1; tx_mem[b][2]=t2; tx_mem[b][3]=t3;
            tx_mem[b][4]=t4; tx_mem[b][5]=t5; tx_mem[b][6]=t6; tx_mem[b][7]=t7;
        end
        for (b = 0; b < 3276; b = b + 1) begin
            rc = $fscanf(fd_rx, "%d,%d,%d,%d,%d,%d,%d,%d\n", t0,t1,t2,t3,t4,t5,t6,t7);
            rx_exp[b][0]=t0; rx_exp[b][1]=t1; rx_exp[b][2]=t2; rx_exp[b][3]=t3;
            rx_exp[b][4]=t4; rx_exp[b][5]=t5; rx_exp[b][6]=t6; rx_exp[b][7]=t7;
        end
        $fclose(fd_tx);
        $fclose(fd_rx);

        repeat (8) @(posedge aclk);
        aresetn <= 1'b1;
        repeat (4) @(posedge aclk);

        for (b = 0; b < 4368; b = b + 1) begin
            s_tvalid <= 1'b1;
            s_tlast  <= (b == 4367);
            s_tdata  <= {
                tx_mem[b][7], tx_mem[b][6], tx_mem[b][5], tx_mem[b][4],
                tx_mem[b][3], tx_mem[b][2], tx_mem[b][1], tx_mem[b][0]
            };
            @(posedge aclk);
            while (!s_tready) @(posedge aclk);
        end
        s_tvalid <= 1'b0;
        s_tlast  <= 1'b0;
    end

    initial begin
        out_idx    = 0;
        mismatches = 0;
        wait (aresetn == 1'b1);
        while (out_idx < 3276) begin
            @(posedge aclk);
            if (m_tvalid && m_tready) begin
                got_w[0] = $signed(m_tdata[ 15:  0]);
                got_w[1] = $signed(m_tdata[ 31: 16]);
                got_w[2] = $signed(m_tdata[ 47: 32]);
                got_w[3] = $signed(m_tdata[ 63: 48]);
                got_w[4] = $signed(m_tdata[ 79: 64]);
                got_w[5] = $signed(m_tdata[ 95: 80]);
                got_w[6] = $signed(m_tdata[111: 96]);
                got_w[7] = $signed(m_tdata[127:112]);
                for (rc = 0; rc < 8; rc = rc + 1) begin
                    if (got_w[rc] !== rx_exp[out_idx][rc]) begin
                        if (mismatches < 10)
                            $display("MISMATCH sc=%0d w=%0d got=%0d exp=%0d", out_idx, rc, got_w[rc], rx_exp[out_idx][rc]);
                        mismatches = mismatches + 1;
                    end
                end
                out_idx = out_idx + 1;
            end
        end
        repeat (10) @(posedge aclk);
        araddr  <= 8'h0C; arvalid <= 1'b1;
        @(posedge aclk); while (!rvalid) @(posedge aclk);
        $display("[XSIM-CG4] ActiveCycles=%0d", rdata);
        arvalid <= 1'b0; @(posedge aclk);
        araddr  <= 8'h1C; arvalid <= 1'b1;
        @(posedge aclk); while (!rvalid) @(posedge aclk);
        $display("[XSIM-CG4] StreamCRC32=0x%08X | Mismatches=%0d / 26208", rdata, mismatches);
        $finish;
    end
endmodule
