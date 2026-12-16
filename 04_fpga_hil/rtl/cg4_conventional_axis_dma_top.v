`timescale 1ns / 1ps
// =============================================================================
// Module : cg4_subcarrier_core & cg4_conventional_axis_dma_top
// Project: IEEE Publication Experiment 5 — Same-FPGA Conventional Iterative
//          Detector Baseline (Dual-Core 208-DSP48E2 Fixed-Point 4-Iteration
//          Complex Conjugate Gradient `CG-4` with Hardware Radix-2 Dividers)
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
//
// Architectural Purpose:
//   Implements a conventional non-learned Q2.13 fixed-point 4-iteration Complex
//   Conjugate Gradient (`CG-4`) MIMO detector over the EXACT SAME 128-bit
//   AXI4-Stream (`axi_dma` <-> `S_AXI_LPD` OCM) PRB packet interface and clock
//   frequency (118.517 MHz) as `airan_axis_dma_top` (`DU-MIMO-4L`).
//
//   Why Conventional CG-4 Cannot Unroll to II=1 on XCZU3EG:
//     - Unrolling 4 CG iterations requires 4 x 64 = 256 CMV DSPs + 64 inner-
//       product DSPs + 88 dynamic step-update DSPs = 408 DSP48E2 slices
//       (113.3% of XCZU3EG's 360 DSPs -> exceeds device capacity!) plus 7
//       unrolled 34-bit hardware dividers.
//     - Therefore, the maximum parallel conventional CG-4 configuration that
//       fits on XCZU3EG is TWO parallel 104-DSP48E2 folded CG-4 engines
//       (2 x 104 = 208 DSP48E2 slices = 57.8% DSPs) processing even/odd
//       subcarriers in lockstep with exact 34-bit radix-2 restoring dividers!
// =============================================================================

module cg4_subcarrier_core (
    input  wire               clk,
    input  wire               rst,
    input  wire               start,
    output reg                busy,
    output reg                done_pulse,

    input  wire [255:0]       Gr_flat,
    input  wire [255:0]       Gi_flat,
    input  wire signed [15:0] yr0, yr1, yr2, yr3,
    input  wire signed [15:0] yi0, yi1, yi2, yi3,

    output reg  signed [15:0] xr0, xr1, xr2, xr3,
    output reg  signed [15:0] xi0, xi1, xi2, xi3
);

    // Unpack 4x4 Hermitian Gram matrix
    wire signed [15:0] Gr [0:15];
    wire signed [15:0] Gi [0:15];
    genvar gi;
    generate
        for (gi = 0; gi < 16; gi = gi + 1) begin : GEN_UNPACK_G
            assign Gr[gi] = $signed(Gr_flat[gi*16 +: 16]);
            assign Gi[gi] = $signed(Gi_flat[gi*16 +: 16]);
        end
    endgenerate

    // Saturation helper [-32767, +32767] matching Python `cg4_fixedpoint_q13_detector`
    function signed [15:0] sat16;
        input signed [39:0] val;
        begin
            if (val > 40'sd32767)       sat16 = 16'sd32767;
            else if (val < -40'sd32767) sat16 = -16'sd32767;
            else                        sat16 = val[15:0];
        end
    endfunction

    localparam [3:0]
        ST_IDLE       = 4'd0,
        ST_INIT_RHO   = 4'd1,
        ST_CMV_MUL    = 4'd2,
        ST_CMV_SUM    = 4'd3,
        ST_DOT_MUL    = 4'd4,
        ST_DOT_SUM    = 4'd5,
        ST_DIV_ALPHA  = 4'd6,
        ST_UPDX_MUL   = 4'd7,
        ST_UPDX_ADD   = 4'd8,
        ST_RHO_MUL    = 4'd9,
        ST_RHO_SUM    = 4'd10,
        ST_DIV_BETA   = 4'd11,
        ST_UPDP_MUL   = 4'd12,
        ST_UPDP_ADD   = 4'd13;

    reg [3:0]          state;
    reg [1:0]          iter_k;

    reg signed [15:0]  x_re [0:3], x_im [0:3];
    reg signed [15:0]  r_re [0:3], r_im [0:3];
    reg signed [15:0]  p_re [0:3], p_im [0:3];
    reg signed [15:0]  v_re [0:3], v_im [0:3];

    reg signed [23:0]  rho_q13;
    reg signed [23:0]  rho_new_q13;
    reg signed [16:0]  alpha_q13;
    reg signed [16:0]  beta_q13;

    // Dedicated DSP48E2 PREG register banks (104 DSP48E2s per CG-4 core!)
    (* use_dsp = "yes" *) reg signed [31:0] cmv_rr [0:15];
    (* use_dsp = "yes" *) reg signed [31:0] cmv_ii [0:15];
    (* use_dsp = "yes" *) reg signed [31:0] cmv_ri [0:15];
    (* use_dsp = "yes" *) reg signed [31:0] cmv_ir [0:15];

    (* use_dsp = "yes" *) reg signed [31:0] dot_rr [0:3], dot_ii [0:3];
    (* use_dsp = "yes" *) reg signed [31:0] rho_rr [0:3], rho_ii [0:3];
    (* use_dsp = "yes" *) reg signed [33:0] updx_pr [0:3], updx_pi [0:3];
    (* use_dsp = "yes" *) reg signed [33:0] updx_vr [0:3], updx_vi [0:3];
    (* use_dsp = "yes" *) reg signed [33:0] updp_pr [0:3], updp_pi [0:3];

    // 34-Cycle Unsigned Radix-2 Restoring Hardware Divider Registers
    reg [34:0] div_rem;
    reg [33:0] div_dvd;
    reg [33:0] div_dvs;
    reg [33:0] div_quo;
    reg [5:0]  div_cnt;
    reg        div_zero_force;

    wire [34:0] div_rem_shift = {div_rem[33:0], div_dvd[33]};
    wire        div_sub_ge    = (div_rem_shift >= {1'b0, div_dvs});

    integer u, c, r_i;
    reg signed [35:0] acc_r, acc_i;
    reg signed [35:0] dot_sum_tmp;
    reg signed [35:0] rho_sum_tmp;
    reg signed [23:0] den_tmp;

    always @(posedge clk) begin
        if (rst) begin
            state          <= ST_IDLE;
            busy           <= 1'b0;
            done_pulse     <= 1'b0;
            iter_k         <= 2'd0;
            rho_q13        <= 24'sd0;
            rho_new_q13    <= 24'sd0;
            alpha_q13      <= 17'sd0;
            beta_q13       <= 17'sd0;
            div_cnt        <= 6'd0;
            div_rem        <= 35'd0;
            div_dvd        <= 34'd0;
            div_dvs        <= 34'd1;
            div_quo        <= 34'd0;
            div_zero_force <= 1'b0;
            xr0 <= 16'sd0; xr1 <= 16'sd0; xr2 <= 16'sd0; xr3 <= 16'sd0;
            xi0 <= 16'sd0; xi1 <= 16'sd0; xi2 <= 16'sd0; xi3 <= 16'sd0;
            for (u = 0; u < 4; u = u + 1) begin
                x_re[u] <= 16'sd0; x_im[u] <= 16'sd0;
                r_re[u] <= 16'sd0; r_im[u] <= 16'sd0;
                p_re[u] <= 16'sd0; p_im[u] <= 16'sd0;
                v_re[u] <= 16'sd0; v_im[u] <= 16'sd0;
                dot_rr[u] <= 32'sd0; dot_ii[u] <= 32'sd0;
                rho_rr[u] <= 32'sd0; rho_ii[u] <= 32'sd0;
                updx_pr[u] <= 34'sd0; updx_pi[u] <= 34'sd0;
                updx_vr[u] <= 34'sd0; updx_vi[u] <= 34'sd0;
                updp_pr[u] <= 34'sd0; updp_pi[u] <= 34'sd0;
            end
            for (u = 0; u < 16; u = u + 1) begin
                cmv_rr[u] <= 32'sd0; cmv_ii[u] <= 32'sd0;
                cmv_ri[u] <= 32'sd0; cmv_ir[u] <= 32'sd0;
            end
        end else begin
            done_pulse <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        busy   <= 1'b1;
                        iter_k <= 2'd0;
                        x_re[0] <= 16'sd0; x_re[1] <= 16'sd0; x_re[2] <= 16'sd0; x_re[3] <= 16'sd0;
                        x_im[0] <= 16'sd0; x_im[1] <= 16'sd0; x_im[2] <= 16'sd0; x_im[3] <= 16'sd0;
                        r_re[0] <= yr0; r_re[1] <= yr1; r_re[2] <= yr2; r_re[3] <= yr3;
                        r_im[0] <= yi0; r_im[1] <= yi1; r_im[2] <= yi2; r_im[3] <= yi3;
                        p_re[0] <= yr0; p_re[1] <= yr1; p_re[2] <= yr2; p_re[3] <= yr3;
                        p_im[0] <= yi0; p_im[1] <= yi1; p_im[2] <= yi2; p_im[3] <= yi3;

                        rho_rr[0] <= yr0 * yr0; rho_ii[0] <= yi0 * yi0;
                        rho_rr[1] <= yr1 * yr1; rho_ii[1] <= yi1 * yi1;
                        rho_rr[2] <= yr2 * yr2; rho_ii[2] <= yi2 * yi2;
                        rho_rr[3] <= yr3 * yr3; rho_ii[3] <= yi3 * yi3;
                        state <= ST_INIT_RHO;
                    end
                end

                ST_INIT_RHO: begin
                    rho_sum_tmp = ($signed({{4{rho_rr[0][31]}}, rho_rr[0]}) + $signed({{4{rho_ii[0][31]}}, rho_ii[0]}))
                                + ($signed({{4{rho_rr[1][31]}}, rho_rr[1]}) + $signed({{4{rho_ii[1][31]}}, rho_ii[1]}))
                                + ($signed({{4{rho_rr[2][31]}}, rho_rr[2]}) + $signed({{4{rho_ii[2][31]}}, rho_ii[2]}))
                                + ($signed({{4{rho_rr[3][31]}}, rho_rr[3]}) + $signed({{4{rho_ii[3][31]}}, rho_ii[3]}));
                    rho_q13 <= ((rho_sum_tmp >>> 13) > 36'sd0) ? (rho_sum_tmp >>> 13) : 24'sd0;
                    state   <= ST_CMV_MUL;
                end

                // 1. 64-DSP48E2 4x4 Complex Matrix-Vector Product v = G * p
                ST_CMV_MUL: begin
                    for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
                        for (c = 0; c < 4; c = c + 1) begin
                            cmv_rr[r_i*4 + c] <= Gr[r_i*4 + c] * p_re[c];
                            cmv_ii[r_i*4 + c] <= Gi[r_i*4 + c] * p_im[c];
                            cmv_ri[r_i*4 + c] <= Gr[r_i*4 + c] * p_im[c];
                            cmv_ir[r_i*4 + c] <= Gi[r_i*4 + c] * p_re[c];
                        end
                    end
                    state <= ST_CMV_SUM;
                end

                ST_CMV_SUM: begin
                    for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
                        acc_r = ($signed({{4{cmv_rr[r_i*4+0][31]}}, cmv_rr[r_i*4+0]}) - $signed({{4{cmv_ii[r_i*4+0][31]}}, cmv_ii[r_i*4+0]}))
                              + ($signed({{4{cmv_rr[r_i*4+1][31]}}, cmv_rr[r_i*4+1]}) - $signed({{4{cmv_ii[r_i*4+1][31]}}, cmv_ii[r_i*4+1]}))
                              + ($signed({{4{cmv_rr[r_i*4+2][31]}}, cmv_rr[r_i*4+2]}) - $signed({{4{cmv_ii[r_i*4+2][31]}}, cmv_ii[r_i*4+2]}))
                              + ($signed({{4{cmv_rr[r_i*4+3][31]}}, cmv_rr[r_i*4+3]}) - $signed({{4{cmv_ii[r_i*4+3][31]}}, cmv_ii[r_i*4+3]}));
                        acc_i = ($signed({{4{cmv_ri[r_i*4+0][31]}}, cmv_ri[r_i*4+0]}) + $signed({{4{cmv_ir[r_i*4+0][31]}}, cmv_ir[r_i*4+0]}))
                              + ($signed({{4{cmv_ri[r_i*4+1][31]}}, cmv_ri[r_i*4+1]}) + $signed({{4{cmv_ir[r_i*4+1][31]}}, cmv_ir[r_i*4+1]}))
                              + ($signed({{4{cmv_ri[r_i*4+2][31]}}, cmv_ri[r_i*4+2]}) + $signed({{4{cmv_ir[r_i*4+2][31]}}, cmv_ir[r_i*4+2]}))
                              + ($signed({{4{cmv_ri[r_i*4+3][31]}}, cmv_ri[r_i*4+3]}) + $signed({{4{cmv_ir[r_i*4+3][31]}}, cmv_ir[r_i*4+3]}));
                        v_re[r_i] <= sat16(acc_r >>> 13);
                        v_im[r_i] <= sat16(acc_i >>> 13);
                    end
                    state <= ST_DOT_MUL;
                end

                // 2. 8-DSP48E2 Inner Product den = Re(p^H v) >> 13
                ST_DOT_MUL: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        dot_rr[u] <= p_re[u] * v_re[u];
                        dot_ii[u] <= p_im[u] * v_im[u];
                    end
                    state <= ST_DOT_SUM;
                end

                ST_DOT_SUM: begin
                    dot_sum_tmp = ($signed({{4{dot_rr[0][31]}}, dot_rr[0]}) + $signed({{4{dot_ii[0][31]}}, dot_ii[0]}))
                                + ($signed({{4{dot_rr[1][31]}}, dot_rr[1]}) + $signed({{4{dot_ii[1][31]}}, dot_ii[1]}))
                                + ($signed({{4{dot_rr[2][31]}}, dot_rr[2]}) + $signed({{4{dot_ii[2][31]}}, dot_ii[2]}))
                                + ($signed({{4{dot_rr[3][31]}}, dot_rr[3]}) + $signed({{4{dot_ii[3][31]}}, dot_ii[3]}));
                    den_tmp = dot_sum_tmp >>> 13;
                    div_rem <= 35'd0;
                    div_quo <= 34'd0;
                    if ((rho_q13 > 24'sd0) && (den_tmp > 24'sd8)) begin
                        div_zero_force <= 1'b0;
                        div_dvd        <= {rho_q13[20:0], 13'd0};
                        div_dvs        <= {10'd0, den_tmp[23:0]};
                    end else begin
                        div_zero_force <= 1'b1;
                        div_dvd        <= 34'd0;
                        div_dvs        <= 34'd1;
                    end
                    div_cnt <= 6'd34;
                    state   <= ST_DIV_ALPHA;
                end

                // 3. 34-Cycle Hardware Radix-2 Restoring Divider for alpha_k = (rho << 13) / den
                ST_DIV_ALPHA: begin
                    if (div_cnt != 6'd0) begin
                        if (div_sub_ge) begin
                            div_rem <= div_rem_shift - {1'b0, div_dvs};
                            div_quo <= {div_quo[32:0], 1'b1};
                        end else begin
                            div_rem <= div_rem_shift;
                            div_quo <= {div_quo[32:0], 1'b0};
                        end
                        div_dvd <= {div_dvd[32:0], 1'b0};
                        div_cnt <= div_cnt - 6'd1;
                    end else begin
                        if (div_zero_force)
                            alpha_q13 <= 17'sd0;
                        else if (div_quo > 34'd32767)
                            alpha_q13 <= 17'sd32767;
                        else
                            alpha_q13 <= $signed({1'b0, div_quo[15:0]});
                        state <= ST_UPDX_MUL;
                    end
                end

                // 4. 16-DSP48E2 Update x_{k+1} = x_k + alpha_k * p_k, r_{k+1} = r_k - alpha_k * v_k
                ST_UPDX_MUL: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        updx_pr[u] <= alpha_q13 * p_re[u];
                        updx_pi[u] <= alpha_q13 * p_im[u];
                        updx_vr[u] <= alpha_q13 * v_re[u];
                        updx_vi[u] <= alpha_q13 * v_im[u];
                    end
                    state <= ST_UPDX_ADD;
                end

                ST_UPDX_ADD: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        x_re[u] <= sat16($signed({{24{x_re[u][15]}}, x_re[u]}) + ($signed({{6{updx_pr[u][33]}}, updx_pr[u]}) >>> 13));
                        x_im[u] <= sat16($signed({{24{x_im[u][15]}}, x_im[u]}) + ($signed({{6{updx_pi[u][33]}}, updx_pi[u]}) >>> 13));
                        r_re[u] <= sat16($signed({{24{r_re[u][15]}}, r_re[u]}) - ($signed({{6{updx_vr[u][33]}}, updx_vr[u]}) >>> 13));
                        r_im[u] <= sat16($signed({{24{r_im[u][15]}}, r_im[u]}) - ($signed({{6{updx_vi[u][33]}}, updx_vi[u]}) >>> 13));
                    end
                    if (iter_k == 2'd3) begin
                        xr0 <= sat16($signed({{24{x_re[0][15]}}, x_re[0]}) + ($signed({{6{updx_pr[0][33]}}, updx_pr[0]}) >>> 13));
                        xr1 <= sat16($signed({{24{x_re[1][15]}}, x_re[1]}) + ($signed({{6{updx_pr[1][33]}}, updx_pr[1]}) >>> 13));
                        xr2 <= sat16($signed({{24{x_re[2][15]}}, x_re[2]}) + ($signed({{6{updx_pr[2][33]}}, updx_pr[2]}) >>> 13));
                        xr3 <= sat16($signed({{24{x_re[3][15]}}, x_re[3]}) + ($signed({{6{updx_pr[3][33]}}, updx_pr[3]}) >>> 13));
                        xi0 <= sat16($signed({{24{x_im[0][15]}}, x_im[0]}) + ($signed({{6{updx_pi[0][33]}}, updx_pi[0]}) >>> 13));
                        xi1 <= sat16($signed({{24{x_im[1][15]}}, x_im[1]}) + ($signed({{6{updx_pi[1][33]}}, updx_pi[1]}) >>> 13));
                        xi2 <= sat16($signed({{24{x_im[2][15]}}, x_im[2]}) + ($signed({{6{updx_pi[2][33]}}, updx_pi[2]}) >>> 13));
                        xi3 <= sat16($signed({{24{x_im[3][15]}}, x_im[3]}) + ($signed({{6{updx_pi[3][33]}}, updx_pi[3]}) >>> 13));
                        busy       <= 1'b0;
                        done_pulse <= 1'b1;
                        state      <= ST_IDLE;
                    end else begin
                        state <= ST_RHO_MUL;
                    end
                end

                // 5. 8-DSP48E2 Residual Norm rho_{k+1} = (r_{k+1}^H r_{k+1}) >> 13
                ST_RHO_MUL: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        rho_rr[u] <= r_re[u] * r_re[u];
                        rho_ii[u] <= r_im[u] * r_im[u];
                    end
                    state <= ST_RHO_SUM;
                end

                ST_RHO_SUM: begin
                    rho_sum_tmp = ($signed({{4{rho_rr[0][31]}}, rho_rr[0]}) + $signed({{4{rho_ii[0][31]}}, rho_ii[0]}))
                                + ($signed({{4{rho_rr[1][31]}}, rho_rr[1]}) + $signed({{4{rho_ii[1][31]}}, rho_ii[1]}))
                                + ($signed({{4{rho_rr[2][31]}}, rho_rr[2]}) + $signed({{4{rho_ii[2][31]}}, rho_ii[2]}))
                                + ($signed({{4{rho_rr[3][31]}}, rho_rr[3]}) + $signed({{4{rho_ii[3][31]}}, rho_ii[3]}));
                    rho_new_q13 <= ((rho_sum_tmp >>> 13) > 36'sd0) ? (rho_sum_tmp >>> 13) : 24'sd0;
                    div_rem     <= 35'd0;
                    div_quo     <= 34'd0;
                    if (rho_q13 > 24'sd8) begin
                        div_zero_force <= 1'b0;
                        div_dvd        <= {(((rho_sum_tmp >>> 13) > 36'sd0) ? rho_sum_tmp[33:13] : 21'd0), 13'd0};
                        div_dvs        <= {10'd0, rho_q13[23:0]};
                    end else begin
                        div_zero_force <= 1'b1;
                        div_dvd        <= 34'd0;
                        div_dvs        <= 34'd1;
                    end
                    div_cnt <= 6'd34;
                    state   <= ST_DIV_BETA;
                end

                // 6. 34-Cycle Hardware Radix-2 Restoring Divider for beta_k = (rho_{k+1} << 13) / rho_k
                ST_DIV_BETA: begin
                    if (div_cnt != 6'd0) begin
                        if (div_sub_ge) begin
                            div_rem <= div_rem_shift - {1'b0, div_dvs};
                            div_quo <= {div_quo[32:0], 1'b1};
                        end else begin
                            div_rem <= div_rem_shift;
                            div_quo <= {div_quo[32:0], 1'b0};
                        end
                        div_dvd <= {div_dvd[32:0], 1'b0};
                        div_cnt <= div_cnt - 6'd1;
                    end else begin
                        if (div_zero_force)
                            beta_q13 <= 17'sd0;
                        else if (div_quo > 34'd32767)
                            beta_q13 <= 17'sd32767;
                        else
                            beta_q13 <= $signed({1'b0, div_quo[15:0]});
                        state <= ST_UPDP_MUL;
                    end
                end

                // 7. 8-DSP48E2 Conjugate Search Direction Update p_{k+1} = r_{k+1} + beta_k * p_k
                ST_UPDP_MUL: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        updp_pr[u] <= beta_q13 * p_re[u];
                        updp_pi[u] <= beta_q13 * p_im[u];
                    end
                    state <= ST_UPDP_ADD;
                end

                ST_UPDP_ADD: begin
                    for (u = 0; u < 4; u = u + 1) begin
                        p_re[u] <= sat16($signed({{24{r_re[u][15]}}, r_re[u]}) + ($signed({{6{updp_pr[u][33]}}, updp_pr[u]}) >>> 13));
                        p_im[u] <= sat16($signed({{24{r_im[u][15]}}, r_im[u]}) + ($signed({{6{updp_pi[u][33]}}, updp_pi[u]}) >>> 13));
                    end
                    rho_q13 <= rho_new_q13;
                    iter_k  <= iter_k + 2'd1;
                    state   <= ST_CMV_MUL;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule


module cg4_conventional_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 8,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    // 128-bit AXI4-Stream Slave (identical 16-beat PRB format as airan_axis_dma_top!)
    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    // 128-bit AXI4-Stream Master
    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    // AXI4-Lite Slave Telemetry (@ 0x8000_0000)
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

    output wire [3:0]                    pl_led
);

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    reg [15:0] cfg_pkt_subcarriers;
    reg        soft_clear_pulse;

    // 64-deep x 128-bit output FIFO
    reg [127:0] fifo_mem [0:63];
    reg [5:0]   fifo_wptr, fifo_rptr;
    reg [6:0]   fifo_count;

    // Dual-Core Lockstep Pair Dispatcher: accepts 4 Gram beats, then pairs of subcarriers (Even -> Core0, Odd -> Core1)
    reg [3:0]   beat_sub;
    reg [255:0] G_lat_re_flat, G_lat_im_flat;
    reg [127:0] even_y_lat;
    reg         have_even_y;

    wire c0_busy, c0_done, c1_busy, c1_done;
    reg  pair_start;
    reg  [255:0] pair_Gr, pair_Gi;
    reg  [127:0] pair_y0, pair_y1;

    wire cores_idle = (!c0_busy) && (!c1_busy) && (!pair_start);
    // Accept s_axis when reading Gram header (beat_sub < 4), OR latching even subcarrier, OR cores_idle for odd subcarrier!
    wire can_accept_sub = (!have_even_y) || (cores_idle && (fifo_count < 7'd56));
    assign s_axis_tready = aresetn && ((beat_sub < 4'd4) ? 1'b1 : can_accept_sub);

    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            beat_sub      <= 4'd0;
            G_lat_re_flat <= 256'd0;
            G_lat_im_flat <= 256'd0;
            even_y_lat    <= 128'd0;
            have_even_y   <= 1'b0;
            pair_start    <= 1'b0;
            pair_Gr       <= 256'd0;
            pair_Gi       <= 256'd0;
            pair_y0       <= 128'd0;
            pair_y1       <= 128'd0;
        end else begin
            pair_start <= 1'b0;
            if (s_fire) begin
                if (beat_sub < 4'd4) begin
                    G_lat_re_flat[(beat_sub[1:0]*64) +  0 +: 16] <= s_axis_tdata[ 15:  0];
                    G_lat_im_flat[(beat_sub[1:0]*64) +  0 +: 16] <= s_axis_tdata[ 31: 16];
                    G_lat_re_flat[(beat_sub[1:0]*64) + 16 +: 16] <= s_axis_tdata[ 47: 32];
                    G_lat_im_flat[(beat_sub[1:0]*64) + 16 +: 16] <= s_axis_tdata[ 63: 48];
                    G_lat_re_flat[(beat_sub[1:0]*64) + 32 +: 16] <= s_axis_tdata[ 79: 64];
                    G_lat_im_flat[(beat_sub[1:0]*64) + 32 +: 16] <= s_axis_tdata[ 95: 80];
                    G_lat_re_flat[(beat_sub[1:0]*64) + 48 +: 16] <= s_axis_tdata[111: 96];
                    G_lat_im_flat[(beat_sub[1:0]*64) + 48 +: 16] <= s_axis_tdata[127:112];
                end else if (!have_even_y) begin
                    even_y_lat  <= s_axis_tdata;
                    have_even_y <= 1'b1;
                end else begin
                    // Both Even (even_y_lat) and Odd (s_axis_tdata) subcarriers ready -> launch Dual-Core CG-4 in lockstep!
                    pair_Gr     <= G_lat_re_flat;
                    pair_Gi     <= G_lat_im_flat;
                    pair_y0     <= even_y_lat;
                    pair_y1     <= s_axis_tdata;
                    pair_start  <= 1'b1;
                    have_even_y <= 1'b0;
                end

                if (s_axis_tlast || (beat_sub == 4'd15))
                    beat_sub <= 4'd0;
                else
                    beat_sub <= beat_sub + 4'd1;
            end
        end
    end

    wire signed [15:0] c0_xr0, c0_xr1, c0_xr2, c0_xr3, c0_xi0, c0_xi1, c0_xi2, c0_xi3;
    wire signed [15:0] c1_xr0, c1_xr1, c1_xr2, c1_xr3, c1_xi0, c1_xi1, c1_xi2, c1_xi3;

    cg4_subcarrier_core u_cg4_core_even (
        .clk(aclk), .rst((!aresetn) || soft_clear_pulse),
        .start(pair_start), .busy(c0_busy), .done_pulse(c0_done),
        .Gr_flat(pair_Gr), .Gi_flat(pair_Gi),
        .yr0($signed(pair_y0[ 15: 0])), .yi0($signed(pair_y0[ 31:16])),
        .yr1($signed(pair_y0[ 47:32])), .yi1($signed(pair_y0[ 63:48])),
        .yr2($signed(pair_y0[ 79:64])), .yi2($signed(pair_y0[ 95:80])),
        .yr3($signed(pair_y0[111:96])), .yi3($signed(pair_y0[127:112])),
        .xr0(c0_xr0), .xr1(c0_xr1), .xr2(c0_xr2), .xr3(c0_xr3),
        .xi0(c0_xi0), .xi1(c0_xi1), .xi2(c0_xi2), .xi3(c0_xi3)
    );

    cg4_subcarrier_core u_cg4_core_odd (
        .clk(aclk), .rst((!aresetn) || soft_clear_pulse),
        .start(pair_start), .busy(c1_busy), .done_pulse(c1_done),
        .Gr_flat(pair_Gr), .Gi_flat(pair_Gi),
        .yr0($signed(pair_y1[ 15: 0])), .yi0($signed(pair_y1[ 31:16])),
        .yr1($signed(pair_y1[ 47:32])), .yi1($signed(pair_y1[ 63:48])),
        .yr2($signed(pair_y1[ 79:64])), .yi2($signed(pair_y1[ 95:80])),
        .yr3($signed(pair_y1[111:96])), .yi3($signed(pair_y1[127:112])),
        .xr0(c1_xr0), .xr1(c1_xr1), .xr2(c1_xr2), .xr3(c1_xr3),
        .xi0(c1_xi0), .xi1(c1_xi1), .xi2(c1_xi2), .xi3(c1_xi3)
    );

    // Since both cores run identical deterministic state counts in lockstep, `c0_done` & `c1_done` assert together!
    wire [127:0] c0_packed = {c0_xi3, c0_xr3, c0_xi2, c0_xr2, c0_xi1, c0_xr1, c0_xi0, c0_xr0};
    wire [127:0] c1_packed = {c1_xi3, c1_xr3, c1_xi2, c1_xr2, c1_xi1, c1_xr1, c1_xi0, c1_xr0};

    reg         push_odd_pending;
    reg [127:0] odd_lat_128;

    wire fifo_push0 = c0_done;
    wire fifo_push1 = push_odd_pending;
    wire fifo_push  = fifo_push0 || fifo_push1;
    wire [127:0] fifo_din = fifo_push0 ? c0_packed : odd_lat_128;
    wire fifo_pop   = m_fire;

    reg [15:0] pkt_out_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_pkt_subcarriers - 16'd1));

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            push_odd_pending <= 1'b0;
            odd_lat_128      <= 128'd0;
            fifo_wptr        <= 6'd0;
            fifo_rptr        <= 6'd0;
            fifo_count       <= 7'd0;
            pkt_out_cnt      <= 16'd0;
        end else begin
            if (c1_done) begin
                push_odd_pending <= 1'b1;
                odd_lat_128      <= c1_packed;
            end else if (push_odd_pending) begin
                push_odd_pending <= 1'b0;
            end

            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= fifo_din;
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

    // Hardware IEEE 802.3 Streaming CRC-32 & Cycle Counter (identical to airan_axis_dma_top)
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
                    if (c[0]) c = (c >> 1) ^ 32'hEDB88320;
                    else      c = (c >> 1);
                end
            end
            next_crc32_128b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt, out_beats_cnt, active_cycles_cnt;
    reg        slot_timer_running, slot_done_sticky;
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

    // AXI4-Lite Slave (@ 0x8000_0000, Signature = 0xC640_1280 for Conventional CG-4!)
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got, w_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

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
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;
            if (S_AXI_AWVALID && !aw_got && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1; awaddr_lat <= S_AXI_AWADDR; aw_got <= 1'b1;
            end
            if (S_AXI_WVALID && !w_got && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1; wdata_lat <= S_AXI_WDATA; w_got <= 1'b1;
            end
            if (aw_got && w_got && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: soft_clear_pulse    <= wdata_lat[0];
                    6'h02: cfg_pkt_subcarriers <= wdata_lat[15:0];
                    default: ;
                endcase
                aw_got <= 1'b0; w_got <= 1'b0; S_AXI_BVALID <= 1'b1;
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
                    6'h04: S_AXI_RDATA <= 32'hC640_1280;
                    6'h05: S_AXI_RDATA <= in_beats_cnt;
                    6'h06: S_AXI_RDATA <= out_beats_cnt;
                    6'h07: S_AXI_RDATA <= stream_crc32_final;
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    reg [23:0] hb_cnt;
    always @(posedge aclk) begin
        if (!aresetn) hb_cnt <= 24'd0;
        else          hb_cnt <= hb_cnt + 24'd1;
    end
    assign pl_led = {hb_cnt[23], slot_done_sticky, slot_timer_running, (stream_crc32_final != 32'd0)};

endmodule
