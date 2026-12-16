`timescale 1ns / 1ps
// =============================================================================
// SystemVerilog Cycle-Accurate 128-bit AXI4-Stream + Backpressure Testbench
// Verifies `airan_axis_dma_top` + Simulink HDL Coder `AIRAN_DU_MIMO_4L_DUT`
// across all 273 PRBs (4,368 x 128-bit input beats -> 3,276 x 128-bit output
// beats = 26,208 int16 words) under aggressive `m_axis_tready` DMA stalls!
// =============================================================================

module tb_airan_axis_dma;

    localparam int N_IN_BEATS  = 4368;
    localparam int N_OUT_BEATS = 3276;

    logic         aclk = 1'b0;
    always #2.5 aclk = ~aclk; // 200 MHz simulation clock

    logic         aresetn;
    logic [127:0] s_axis_tdata;
    logic [15:0]  s_axis_tkeep;
    logic         s_axis_tvalid;
    wire          s_axis_tready;
    logic         s_axis_tlast;

    wire  [127:0] m_axis_tdata;
    wire  [15:0]  m_axis_tkeep;
    wire          m_axis_tvalid;
    logic         m_axis_tready;
    wire          m_axis_tlast;

    logic [7:0]   awaddr;
    logic         awvalid;
    wire          awready;
    logic [31:0]  wdata;
    logic [3:0]   wstrb;
    logic         wvalid;
    wire          wready;
    wire  [1:0]   bresp;
    wire          bvalid;
    logic         bready;
    logic [7:0]   araddr;
    logic         arvalid;
    wire          arready;
    wire  [31:0]  rdata;
    wire  [1:0]   rresp;
    wire          rvalid;
    logic         rready;
    wire  [3:0]   pl_led;

    airan_axis_dma_top dut (
        .aclk          (aclk),
        .aresetn       (aresetn),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tkeep  (s_axis_tkeep),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tlast  (s_axis_tlast),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tkeep  (m_axis_tkeep),
        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tlast  (m_axis_tlast),
        .S_AXI_AWADDR  (awaddr),
        .S_AXI_AWVALID (awvalid),
        .S_AXI_AWREADY (awready),
        .S_AXI_WDATA   (wdata),
        .S_AXI_WSTRB   (wstrb),
        .S_AXI_WVALID  (wvalid),
        .S_AXI_WREADY  (wready),
        .S_AXI_BRESP   (bresp),
        .S_AXI_BVALID  (bvalid),
        .S_AXI_BREADY  (bready),
        .S_AXI_ARADDR  (araddr),
        .S_AXI_ARVALID (arvalid),
        .S_AXI_ARREADY (arready),
        .S_AXI_RDATA   (rdata),
        .S_AXI_RRESP   (rresp),
        .S_AXI_RVALID  (rvalid),
        .S_AXI_RREADY  (rready),
        .pl_led        (pl_led)
    );

    logic [127:0] tx_vec   [0:N_IN_BEATS-1];
    logic [127:0] gold_vec [0:N_OUT_BEATS-1];

    task automatic axi_write(input [7:0] addr, input [31:0] val);
        begin
            @(posedge aclk);
            awaddr  <= addr;
            awvalid <= 1'b1;
            wdata   <= val;
            wstrb   <= 4'hF;
            wvalid  <= 1'b1;
            bready  <= 1'b1;
            fork
                begin
                    do @(posedge aclk); while (!awready);
                    awvalid <= 1'b0;
                end
                begin
                    do @(posedge aclk); while (!wready);
                    wvalid <= 1'b0;
                end
            join
            do @(posedge aclk); while (!bvalid);
            @(posedge aclk);
            bready <= 1'b0;
        end
    endtask

    task automatic axi_read(input [7:0] addr, output [31:0] val);
        begin
            @(posedge aclk);
            araddr  <= addr;
            arvalid <= 1'b1;
            rready  <= 1'b1;
            do @(posedge aclk); while (!arready);
            arvalid <= 1'b0;
            while (!rvalid) @(posedge aclk);
            val = rdata;
            @(posedge aclk);
            rready <= 1'b0;
        end
    endtask

    int fd_tx, fd_rx;
    int v0, v1, v2, v3, v4, v5, v6, v7;
    int rc;
    int rx_idx = 0;
    int word_mismatches = 0;
    int tlast_seen = 0;
    logic [31:0] lfsr_bp = 32'hCAFE_2026;
    logic [31:0] sig_v, cyc_v, inb_v, outb_v, crc_v;

    // Randomized + Periodic 56-cycle Stall Backpressure Generator on `m_axis_tready`
    // (Forces elastic FIFO to exceed 48 entries and tests `s_axis_tready` throttling!)
    int cyc_n = 0;
    always @(posedge aclk) begin
        if (!aresetn) begin
            m_axis_tready <= 1'b0;
            cyc_n <= 0;
        end else begin
            cyc_n <= cyc_n + 1;
            lfsr_bp <= {lfsr_bp[30:0], lfsr_bp[31] ^ lfsr_bp[21] ^ lfsr_bp[1] ^ lfsr_bp[0]};
            if ((cyc_n % 400) >= 340)
                m_axis_tready <= 1'b0; // 60-cycle sustained DMA burst stall!
            else
                m_axis_tready <= (lfsr_bp[2:0] != 3'b000);
        end
    end

    // Monitor & Verify Outgoing 128-bit M_AXIS Stream Word-for-Word
    always @(posedge aclk) begin
        if (aresetn && m_axis_tvalid && m_axis_tready) begin
            if (rx_idx >= N_OUT_BEATS) begin
                $display("[TB-ERROR] Extra unexpected output beat at rx_idx=%0d", rx_idx);
                $fatal(1);
            end
            for (int w = 0; w < 8; w++) begin
                automatic shortint got_w = $signed(m_axis_tdata[w*16 +: 16]);
                automatic shortint exp_w = $signed(gold_vec[rx_idx][w*16 +: 16]);
                if (got_w !== exp_w) begin
                    if (word_mismatches < 10)
                        $display("[TB-MISMATCH] sc=%0d word=%0d got=%0d exp=%0d", rx_idx, w, got_w, exp_w);
                    word_mismatches++;
                end
            end
            if (rx_idx == (N_OUT_BEATS - 1)) begin
                if (!m_axis_tlast) begin
                    $display("[TB-ERROR] Missing m_axis_tlast on final beat %0d!", rx_idx);
                    $fatal(1);
                end
                tlast_seen++;
            end else if (m_axis_tlast) begin
                $display("[TB-ERROR] Premature m_axis_tlast on beat %0d!", rx_idx);
                $fatal(1);
            end
            rx_idx++;
        end
    end

    initial begin
        automatic string tx_csv = "C:/Users/fidel/.gemini/antigravity/scratch/fr3-airan-neural-mimo-simulink-aup-zu3/02_sionna_airan/export/axis_dma_tx_4368x8_s16.csv";
        automatic string rx_csv = "C:/Users/fidel/.gemini/antigravity/scratch/fr3-airan-neural-mimo-simulink-aup-zu3/02_sionna_airan/export/golden_du_rx_3276x8_s16.csv";

        fd_tx = $fopen(tx_csv, "r");
        if (fd_tx == 0) $fatal(1, "Could not open %s", tx_csv);
        for (int i = 0; i < N_IN_BEATS; i++) begin
            rc = $fscanf(fd_tx, "%d,%d,%d,%d,%d,%d,%d,%d", v0, v1, v2, v3, v4, v5, v6, v7);
            if (rc != 8) $fatal(1, "Short read on tx_csv row %0d (rc=%0d)", i, rc);
            tx_vec[i] = {
                shortint'(v7), shortint'(v6), shortint'(v5), shortint'(v4),
                shortint'(v3), shortint'(v2), shortint'(v1), shortint'(v0)
            };
        end
        $fclose(fd_tx);

        fd_rx = $fopen(rx_csv, "r");
        if (fd_rx == 0) $fatal(1, "Could not open %s", rx_csv);
        for (int i = 0; i < N_OUT_BEATS; i++) begin
            rc = $fscanf(fd_rx, "%d,%d,%d,%d,%d,%d,%d,%d", v0, v1, v2, v3, v4, v5, v6, v7);
            if (rc != 8) $fatal(1, "Short read on rx_csv row %0d (rc=%0d)", i, rc);
            gold_vec[i] = {
                shortint'(v7), shortint'(v6), shortint'(v5), shortint'(v4),
                shortint'(v3), shortint'(v2), shortint'(v1), shortint'(v0)
            };
        end
        $fclose(fd_rx);

        aresetn       = 1'b0;
        s_axis_tdata  = 128'd0;
        s_axis_tkeep  = 16'hFFFF;
        s_axis_tvalid = 1'b0;
        s_axis_tlast  = 1'b0;
        awaddr = 8'd0; awvalid = 1'b0; wdata = 32'd0; wstrb = 4'd0; wvalid = 1'b0; bready = 1'b0;
        araddr = 8'd0; arvalid = 1'b0; rready = 1'b0;

        repeat (10) @(posedge aclk);
        aresetn = 1'b1;
        repeat (5) @(posedge aclk);

        axi_read(8'h10, sig_v);
        $display("[XSIM-AIRAN] Hardware Signature = 0x%08X", sig_v);
        if (sig_v !== 32'hA16A_1280) $fatal(1, "Signature mismatch!");

        // Program Stage 2 learned Q2.13 parameters via AXI4-Lite
        axi_write(8'h08, 32'd3276);
        axi_write(8'h20, {16'(10658), 16'(6315)});
        axi_write(8'h24, {16'(2274),  16'(8585)});
        axi_write(8'h28, {16'(1693),  16'(10915)});
        axi_write(8'h2C, {16'(8765),  16'(9920)});
        axi_write(8'h30, {16'(8802),  16'(8876)});
        axi_write(8'h00, 32'h1); // Clear counters & CRC32

        repeat (4) @(posedge aclk);

        // Stream all 4,368 128-bit beats while honoring `s_axis_tready` backpressure!
        for (int b = 0; b < N_IN_BEATS; b++) begin
            s_axis_tvalid <= 1'b1;
            s_axis_tdata  <= tx_vec[b];
            s_axis_tlast  <= (b == (N_IN_BEATS - 1));
            do @(posedge aclk); while (!s_axis_tready);
        end
        s_axis_tvalid <= 1'b0;
        s_axis_tlast  <= 1'b0;

        // Wait for all 3,276 output beats to drain
        wait (rx_idx == N_OUT_BEATS);
        repeat (20) @(posedge aclk);

        axi_read(8'h0C, cyc_v);
        axi_read(8'h14, inb_v);
        axi_read(8'h18, outb_v);
        axi_read(8'h1C, crc_v);

        $display("[XSIM-AIRAN] DONE! InBeats=%0d | OutBeats=%0d | ActiveCycles=%0d | TLAST_Cnt=%0d | WordMismatches=%0d/26208 | StreamCRC32=0x%08X",
                 inb_v, outb_v, cyc_v, tlast_seen, word_mismatches, crc_v);

        if (word_mismatches != 0 || inb_v != N_IN_BEATS || outb_v != N_OUT_BEATS || tlast_seen != 1)
            $fatal(1, "XSIM verification failed!");

        $display("[XSIM-AIRAN] PASS: 0 / 26,208 BIT-EXACT MISMATCHES UNDER 128-BIT AXI-STREAM BACKPRESSURE!");
        $finish;
    end

endmodule
