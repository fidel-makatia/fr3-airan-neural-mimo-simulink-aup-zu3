`timescale 1ns / 1ps
// =============================================================================
// Module : airan_axis_dma_top
// Project: 6G FR3 (12.80 GHz) AI-RAN 240-DSP Deep-Unfolded 8x4 MU-MIMO Equalizer
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
//
// Description:
//   High-throughput 128-bit AXI4-Stream (`s_axis` / `m_axis`) + AXI4-Lite (`S_AXI`)
//   hardware wrapper around the Simulink HDL Coder generated 7-stage pipelined
//   240-DSP48E2 equalizer `AIRAN_DU_MIMO_4L_DUT`.
//
//   In-Band 16-Beat PRB Packet Format on `s_axis` (128 bits = 8 x int16 Q2.13/beat):
//     - Beats 0..3  : Row r = 0..3 of PRB 4x4 Hermitian Gram matrix G_prb[p]
//                     {G_im[r,3], G_re[r,3], ..., G_im[r,0], G_re[r,0]}
//     - Beats 4..15 : Subcarriers s = 0..11 matched-filter vector y_mf[12*p + s]
//                     {y_im[3], y_re[3], y_im[2], y_re[2], y_im[1], y_re[1], y_im[0], y_re[0]}
//
//   Output Packet Format on `m_axis` (128 bits = 8 x int16 Q2.13/beat):
//     - 12 equalized 4-user 64-QAM symbol vectors per PRB (3,276 beats / OFDM symbol),
//       with 64-deep x 129-bit elastic FIFO handling `m_axis_tready` DMA backpressure,
//       `m_axis_tlast` asserted on beat `cfg_pkt_subcarriers - 1`, and on-chip IEEE 802.3
//       streaming CRC-32 (`REG_STREAM_CRC32`) + exact PL active cycle telemetry.
// =============================================================================

module airan_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 8,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    // 128-bit AXI4-Stream Slave (from Xilinx AXI_DMA MM2S)
    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    // 128-bit AXI4-Stream Master (to Xilinx AXI_DMA S2MM)
    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    // AXI4-Lite Slave Control, Runtime O-RAN RIC Weight Hot-Swap, & Telemetry
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    // Physical AUP-ZU3 Bank 65 Status LEDs
    output wire [3:0]                    pl_led
);

    assign S_AXI_BRESP = 2'b00;
    assign S_AXI_RRESP = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    // -------------------------------------------------------------------------
    // 1. Runtime-Programmable Q2.13 Unfolded Weights & Packet Configuration
    // -------------------------------------------------------------------------
    reg signed [15:0] reg_p0_a1, reg_p1_a2, reg_p2_a3, reg_p3_b3;
    reg signed [15:0] reg_p4_a4, reg_p5_b4;
    reg signed [15:0] reg_p6_t1, reg_p7_t2, reg_p8_t3, reg_p9_t4;
    reg [15:0]        cfg_pkt_subcarriers;
    reg               soft_clear_pulse;

    // Elastic output FIFO signals (64 entries x 128-bit data)
    reg  [127:0] fifo_mem [0:63];
    reg  [5:0]   fifo_wptr;
    reg  [5:0]   fifo_rptr;
    reg  [6:0]   fifo_count;

    // Assert s_axis_tready whenever FIFO has >= 28 free slots (absorbs 22 in-flight systolic pipeline stages!)
    wire fifo_almost_full = (fifo_count >= 7'd36);
    assign s_axis_tready  = aresetn && (!fifo_almost_full);

    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    // -------------------------------------------------------------------------
    // 2. 16-Beat PRB Frame Unpacker & Input Pipeline Register into 240-DSP DUT
    // -------------------------------------------------------------------------
    reg [3:0]         beat_sub;
    reg signed [15:0] G_lat_re [0:15];
    reg signed [15:0] G_lat_im [0:15];

    reg               dut_valid_in_r;
    reg signed [15:0] dut_Gr_r [0:15];
    reg signed [15:0] dut_Gi_r [0:15];
    reg signed [15:0] dut_yr_r [0:3];
    reg signed [15:0] dut_yi_r [0:3];

    integer idx;
    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            beat_sub       <= 4'd0;
            dut_valid_in_r <= 1'b0;
            for (idx = 0; idx < 16; idx = idx + 1) begin
                G_lat_re[idx] <= 16'sd0;
                G_lat_im[idx] <= 16'sd0;
                dut_Gr_r[idx] <= 16'sd0;
                dut_Gi_r[idx] <= 16'sd0;
            end
            for (idx = 0; idx < 4; idx = idx + 1) begin
                dut_yr_r[idx] <= 16'sd0;
                dut_yi_r[idx] <= 16'sd0;
            end
        end else begin
            dut_valid_in_r <= 1'b0;
            if (s_fire) begin
                if (beat_sub < 4'd4) begin
                    // Latch Row `beat_sub` (0..3) of 4x4 Hermitian Gram Matrix G_prb[p]
                    G_lat_re[{beat_sub[1:0], 2'd0}] <= $signed(s_axis_tdata[ 15:  0]);
                    G_lat_im[{beat_sub[1:0], 2'd0}] <= $signed(s_axis_tdata[ 31: 16]);
                    G_lat_re[{beat_sub[1:0], 2'd1}] <= $signed(s_axis_tdata[ 47: 32]);
                    G_lat_im[{beat_sub[1:0], 2'd1}] <= $signed(s_axis_tdata[ 63: 48]);
                    G_lat_re[{beat_sub[1:0], 2'd2}] <= $signed(s_axis_tdata[ 79: 64]);
                    G_lat_im[{beat_sub[1:0], 2'd2}] <= $signed(s_axis_tdata[ 95: 80]);
                    G_lat_re[{beat_sub[1:0], 2'd3}] <= $signed(s_axis_tdata[111: 96]);
                    G_lat_im[{beat_sub[1:0], 2'd3}] <= $signed(s_axis_tdata[127:112]);
                end else begin
                    // Launch Subcarrier s = (beat_sub - 4) into 240-DSP II=1 Pipeline
                    dut_valid_in_r <= 1'b1;
                    for (idx = 0; idx < 16; idx = idx + 1) begin
                        dut_Gr_r[idx] <= G_lat_re[idx];
                        dut_Gi_r[idx] <= G_lat_im[idx];
                    end
                    dut_yr_r[0] <= $signed(s_axis_tdata[ 15:  0]);
                    dut_yi_r[0] <= $signed(s_axis_tdata[ 31: 16]);
                    dut_yr_r[1] <= $signed(s_axis_tdata[ 47: 32]);
                    dut_yi_r[1] <= $signed(s_axis_tdata[ 63: 48]);
                    dut_yr_r[2] <= $signed(s_axis_tdata[ 79: 64]);
                    dut_yi_r[2] <= $signed(s_axis_tdata[ 95: 80]);
                    dut_yr_r[3] <= $signed(s_axis_tdata[111: 96]);
                    dut_yi_r[3] <= $signed(s_axis_tdata[127:112]);
                end

                if (s_axis_tlast || (beat_sub == 4'd15))
                    beat_sub <= 4'd0;
                else
                    beat_sub <= beat_sub + 4'd1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3. Simulink HDL Coder Generated 7-Stage 240-DSP48E2 Equalizer Core
    // -------------------------------------------------------------------------
    wire               dut_ce_out;
    wire               dut_valid_out;
    wire signed [15:0] dut_xr0, dut_xr1, dut_xr2, dut_xr3;
    wire signed [15:0] dut_xi0, dut_xi1, dut_xi2, dut_xi3;

    AIRAN_DU_MIMO_4L_DUT u_airan_240dsp_core (
        .clk              (aclk),
        .reset            ((!aresetn) || soft_clear_pulse),
        .clk_enable       (1'b1),
        .valid_in         (dut_valid_in_r),
        .G_re_s16_0       (dut_Gr_r[0]),
        .G_re_s16_1       (dut_Gr_r[1]),
        .G_re_s16_2       (dut_Gr_r[2]),
        .G_re_s16_3       (dut_Gr_r[3]),
        .G_re_s16_4       (dut_Gr_r[4]),
        .G_re_s16_5       (dut_Gr_r[5]),
        .G_re_s16_6       (dut_Gr_r[6]),
        .G_re_s16_7       (dut_Gr_r[7]),
        .G_re_s16_8       (dut_Gr_r[8]),
        .G_re_s16_9       (dut_Gr_r[9]),
        .G_re_s16_10      (dut_Gr_r[10]),
        .G_re_s16_11      (dut_Gr_r[11]),
        .G_re_s16_12      (dut_Gr_r[12]),
        .G_re_s16_13      (dut_Gr_r[13]),
        .G_re_s16_14      (dut_Gr_r[14]),
        .G_re_s16_15      (dut_Gr_r[15]),
        .G_im_s16_0       (dut_Gi_r[0]),
        .G_im_s16_1       (dut_Gi_r[1]),
        .G_im_s16_2       (dut_Gi_r[2]),
        .G_im_s16_3       (dut_Gi_r[3]),
        .G_im_s16_4       (dut_Gi_r[4]),
        .G_im_s16_5       (dut_Gi_r[5]),
        .G_im_s16_6       (dut_Gi_r[6]),
        .G_im_s16_7       (dut_Gi_r[7]),
        .G_im_s16_8       (dut_Gi_r[8]),
        .G_im_s16_9       (dut_Gi_r[9]),
        .G_im_s16_10      (dut_Gi_r[10]),
        .G_im_s16_11      (dut_Gi_r[11]),
        .G_im_s16_12      (dut_Gi_r[12]),
        .G_im_s16_13      (dut_Gi_r[13]),
        .G_im_s16_14      (dut_Gi_r[14]),
        .G_im_s16_15      (dut_Gi_r[15]),
        .y_re_s16_0       (dut_yr_r[0]),
        .y_re_s16_1       (dut_yr_r[1]),
        .y_re_s16_2       (dut_yr_r[2]),
        .y_re_s16_3       (dut_yr_r[3]),
        .y_im_s16_0       (dut_yi_r[0]),
        .y_im_s16_1       (dut_yi_r[1]),
        .y_im_s16_2       (dut_yi_r[2]),
        .y_im_s16_3       (dut_yi_r[3]),
        .params_q13_s16_0 (reg_p0_a1),
        .params_q13_s16_1 (reg_p1_a2),
        .params_q13_s16_2 (reg_p2_a3),
        .params_q13_s16_3 (reg_p3_b3),
        .params_q13_s16_4 (reg_p4_a4),
        .params_q13_s16_5 (reg_p5_b4),
        .params_q13_s16_6 (reg_p6_t1),
        .params_q13_s16_7 (reg_p7_t2),
        .params_q13_s16_8 (reg_p8_t3),
        .params_q13_s16_9 (reg_p9_t4),
        .ce_out           (dut_ce_out),
        .valid_out        (dut_valid_out),
        .x_re_s16_0       (dut_xr0),
        .x_re_s16_1       (dut_xr1),
        .x_re_s16_2       (dut_xr2),
        .x_re_s16_3       (dut_xr3),
        .x_im_s16_0       (dut_xi0),
        .x_im_s16_1       (dut_xi1),
        .x_im_s16_2       (dut_xi2),
        .x_im_s16_3       (dut_xi3)
    );

    wire [127:0] dut_packed_128 = {
        dut_xi3, dut_xr3,
        dut_xi2, dut_xr2,
        dut_xi1, dut_xr1,
        dut_xi0, dut_xr0
    };

    // -------------------------------------------------------------------------
    // 4. 64-Deep x 128-Bit Elastic Output FIFO & `m_axis_tlast` Framing
    // -------------------------------------------------------------------------
    reg [15:0] pkt_out_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_pkt_subcarriers - 16'd1));

    wire fifo_push = dut_valid_out && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr   <= 6'd0;
            fifo_rptr   <= 6'd0;
            fifo_count  <= 7'd0;
            pkt_out_cnt <= 16'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= dut_packed_128;
                fifo_wptr <= fifo_wptr + 6'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 6'd1;
                if (pkt_out_cnt == (cfg_pkt_subcarriers - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 5. Hardware Slot Cycle Counter, Beat Telemetry, & 128-bit IEEE 802.3 CRC-32
    // -------------------------------------------------------------------------
    function [31:0] next_crc32_128b;
        input [31:0]  crc_in;
        input [127:0] data_128;
        reg   [31:0]  c;
        reg   [7:0]   b_val;
        integer       bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 16; bi = bi + 1) begin
                b_val = data_128[bi*8 +: 8];
                c = c ^ {24'd0, b_val};
                for (ki = 0; ki < 8; ki = ki + 1) begin
                    if (c[0])
                        c = (c >> 1) ^ 32'hEDB88320;
                    else
                        c = (c >> 1);
                end
            end
            next_crc32_128b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt;
    reg [31:0] out_beats_cnt;
    reg [31:0] active_cycles_cnt;
    reg        slot_timer_running;
    reg        slot_done_sticky;
    reg [31:0] crc32_state;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt       <= 32'd0;
            out_beats_cnt      <= 32'd0;
            active_cycles_cnt  <= 32'd0;
            slot_timer_running <= 1'b0;
            slot_done_sticky   <= 1'b0;
            crc32_state        <= 32'hFFFF_FFFF;
        end else begin
            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!slot_timer_running && !slot_done_sticky) begin
                    slot_timer_running <= 1'b1;
                    active_cycles_cnt  <= 32'd1;
                end
            end

            if (slot_timer_running) begin
                if (m_fire && m_axis_tlast) begin
                    slot_timer_running <= 1'b0;
                    slot_done_sticky   <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt  <= active_cycles_cnt + 32'd1;
                end
            end

            if (m_fire) begin
                out_beats_cnt <= out_beats_cnt + 32'd1;
                crc32_state   <= next_crc32_128b(crc32_state, m_axis_tdata);
            end
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    // -------------------------------------------------------------------------
    // 6. AXI4-Lite Slave Register Map (@ 0x8000_0000)
    // -------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;
    reg                          w_got;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY       <= 1'b0;
            S_AXI_WREADY        <= 1'b0;
            S_AXI_BVALID        <= 1'b0;
            S_AXI_ARREADY       <= 1'b0;
            S_AXI_RVALID        <= 1'b0;
            S_AXI_RDATA         <= 32'd0;
            aw_got              <= 1'b0;
            w_got               <= 1'b0;
            awaddr_lat          <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            wdata_lat           <= 32'd0;
            soft_clear_pulse    <= 1'b0;
            cfg_pkt_subcarriers <= 16'd3276;
            // Default to Stage 2 learned Q2.13 parameters
            reg_p0_a1 <= 16'sd6315;
            reg_p1_a2 <= 16'sd10658;
            reg_p2_a3 <= 16'sd8585;
            reg_p3_b3 <= 16'sd2274;
            reg_p4_a4 <= 16'sd10915;
            reg_p5_b4 <= 16'sd1693;
            reg_p6_t1 <= 16'sd9920;
            reg_p7_t2 <= 16'sd8765;
            reg_p8_t3 <= 16'sd8876;
            reg_p9_t4 <= 16'sd8802;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;

            if (S_AXI_AWVALID && !aw_got && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1;
                awaddr_lat    <= S_AXI_AWADDR;
                aw_got        <= 1'b1;
            end
            if (S_AXI_WVALID && !w_got && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1;
                wdata_lat    <= S_AXI_WDATA;
                w_got        <= 1'b1;
            end

            if (aw_got && w_got && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: soft_clear_pulse    <= wdata_lat[0];
                    6'h02: cfg_pkt_subcarriers <= wdata_lat[15:0];
                    6'h08: begin reg_p0_a1 <= $signed(wdata_lat[15:0]); reg_p1_a2 <= $signed(wdata_lat[31:16]); end
                    6'h09: begin reg_p2_a3 <= $signed(wdata_lat[15:0]); reg_p3_b3 <= $signed(wdata_lat[31:16]); end
                    6'h0A: begin reg_p4_a4 <= $signed(wdata_lat[15:0]); reg_p5_b4 <= $signed(wdata_lat[31:16]); end
                    6'h0B: begin reg_p6_t1 <= $signed(wdata_lat[15:0]); reg_p7_t2 <= $signed(wdata_lat[31:16]); end
                    6'h0C: begin reg_p8_t3 <= $signed(wdata_lat[15:0]); reg_p9_t4 <= $signed(wdata_lat[31:16]); end
                    default: ;
                endcase
                aw_got       <= 1'b0;
                w_got        <= 1'b0;
                S_AXI_BVALID <= 1'b1;
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[7:2])
                    6'h00: S_AXI_RDATA <= 32'd0;
                    6'h01: S_AXI_RDATA <= {17'd0, fifo_count, 5'd0, slot_done_sticky, s_axis_tready, slot_timer_running};
                    6'h02: S_AXI_RDATA <= {16'd0, cfg_pkt_subcarriers};
                    6'h03: S_AXI_RDATA <= active_cycles_cnt;
                    6'h04: S_AXI_RDATA <= 32'hA16A_1280;
                    6'h05: S_AXI_RDATA <= in_beats_cnt;
                    6'h06: S_AXI_RDATA <= out_beats_cnt;
                    6'h07: S_AXI_RDATA <= stream_crc32_final;
                    6'h08: S_AXI_RDATA <= {reg_p1_a2, reg_p0_a1};
                    6'h09: S_AXI_RDATA <= {reg_p3_b3, reg_p2_a3};
                    6'h0A: S_AXI_RDATA <= {reg_p5_b4, reg_p4_a4};
                    6'h0B: S_AXI_RDATA <= {reg_p7_t2, reg_p6_t1};
                    6'h0C: S_AXI_RDATA <= {reg_p9_t4, reg_p8_t3};
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    // Live Human-Visible Status LEDs on AUP-ZU3
    reg [23:0] hb_cnt;
    always @(posedge aclk) begin
        if (!aresetn) hb_cnt <= 24'd0;
        else          hb_cnt <= hb_cnt + 24'd1;
    end
    assign pl_led = {hb_cnt[23], slot_done_sticky, slot_timer_running, (stream_crc32_final != 32'd0)};

endmodule
