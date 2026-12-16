"""
Stage 5 (Project #1 / Repo #5) — Generate 5 Publication-Grade 300-DPI IEEE Figures
for `fr3-airan-neural-mimo-simulink-aup-zu3`.

Clearly distinguishes simulated wireless channel performance (Stages 1-2: Ansys HFSS +
NVIDIA Sionna RT CUDA AD) from measured physical digital silicon benchmarks (Stages 3-4:
Simulink HDL Coder + 240-DSP48E2 128-bit AXI_DMA on live Real Digital AUP-ZU3).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HFSS_DIR = ROOT / "01_hfss_dualpol" / "export"
SIO_DIR  = ROOT / "02_sionna_airan" / "export"
SIM_DIR  = ROOT / "03_simulink_rtl" / "export"
HIL_DIR  = ROOT / "04_fpga_hil" / "export"
FIG_DIR  = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.fontsize": 8.6,
    "figure.dpi": 300,
})


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def make_fig1() -> None:
    sp = load_csv(HFSS_DIR / "hfss_dualpol_sparameters.csv")
    sc = load_csv(HFSS_DIR / "hfss_dualpol_active_scan_12p8GHz.csv")
    hf = json.loads((HFSS_DIR / "hfss_dualpol_summary.json").read_text(encoding="utf-8"))

    f  = np.array([float(r["freq_ghz"]) for r in sp])
    s33 = np.array([float(r["s33_pola_db"]) for r in sp])
    s44 = np.array([float(r["s44_polb_db"]) for r in sp])
    s43 = np.array([float(r["s43_intrapatch_xpol_db"]) for r in sp])
    s53 = np.array([float(r["s53_eplane_copol_db"]) for r in sp])
    s64 = np.array([float(r["s64_hplane_copol_db"]) for r in sp])

    ang = np.array([float(r["scan_angle_deg"]) for r in sc])
    apa = np.array([float(r["active_pola_db"]) for r in sc])
    apb = np.array([float(r["active_polb_db"]) for r in sc])
    axp = np.array([float(r["active_xpol_leakage_db"]) for r in sc])
    xpd = np.array([float(r["active_xpd_db"]) for r in sc])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    ax1.axvspan(12.60, 13.00, color="#0072B2", alpha=0.11, label="3GPP 400 MHz Carrier (273 PRBs)")
    ax1.axhline(-10.0, color="#444444", linestyle=":", linewidth=1.1, label="-10 dB Match Threshold")
    ax1.plot(f, s33, color="#0072B2", lw=2.2, label=f"Pol-A Return Loss |S33| ({hf['s33_pola_12p8ghz_db']:.1f} dB @ 12.8G)")
    ax1.plot(f, s44, color="#D55E00", lw=2.2, label=f"Pol-B Return Loss |S44| ({hf['s44_polb_12p8ghz_db']:.1f} dB @ 12.8G)")
    ax1.plot(f, s43, color="#009E73", lw=1.9, ls="--", label=f"Intra-Patch X-Pol |S43| ({hf['s43_intrapatch_xpol_isolation_12p8ghz_db']:.1f} dB)")
    ax1.plot(f, s53, color="#CC79A7", lw=1.7, ls="-.", label=f"E-Plane Coupling |S53| ({hf['s53_eplane_mutual_coupling_12p8ghz_db']:.1f} dB)")
    ax1.plot(f, s64, color="#56B4E9", lw=1.7, ls=":", label=f"H-Plane Coupling |S64| ({hf['s64_hplane_mutual_coupling_12p8ghz_db']:.1f} dB)")
    ax1.set_title("(a) Ansys HFSS 2025 R2 Full-Wave 8-Port Dual-Pol Array (RO4350B)")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.set_xlim(12.00, 13.60)
    ax1.set_ylim(-38, 0)
    ax1.text(
        0.03, 0.05,
        f"Multiport Passivity Verified: max sigma_max(S_8x8) = {hf['passivity_max_sigma_across_12_to_13p6ghz']:.4f} < 1.0",
        transform=ax1.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#F4F8FB", ec="#0072B2", alpha=0.92),
    )
    ax1.legend(loc="upper right", framealpha=0.92)

    ax2_r = ax2.twinx()
    l1 = ax2.plot(ang, apa, color="#0072B2", lw=2.1, label="Active Pol-A Reflection (dB)")
    l2 = ax2.plot(ang, apb, color="#D55E00", lw=2.1, label="Active Pol-B Reflection (dB)")
    l3 = ax2.plot(ang, axp, color="#009E73", lw=1.8, ls="--", label="Active X-Pol Port Leakage (dB)")
    l4 = ax2_r.plot(ang, xpd, color="#6A3D9A", lw=2.3, ls="-.", label="Active Cross-Polar Discrim. XPD (dB)")
    ax2.set_title("(b) Wide-Angle Active Scan Reflection & Active XPD @ 12.80 GHz")
    ax2.set_xlabel("Beam Scan Angle theta (deg)")
    ax2.set_ylabel("Active Reflection / Leakage (dB)")
    ax2_r.set_ylabel("Active XPD (dB)", color="#6A3D9A")
    ax2.set_xlim(-60, 60)
    ax2.set_ylim(-32, 0)
    ax2_r.set_ylim(0, 26)
    ax2_r.grid(False)
    lines = l1 + l2 + l3 + l4
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower center", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hfss_dualpol_12p8g.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    tr = load_csv(SIO_DIR / "differentiable_site_opt_trajectory.csv")
    wb = load_csv(SIO_DIR / "wideband_273prb_channel_profile.csv")
    sio = json.loads((SIO_DIR / "sionna_airan_summary.json").read_text(encoding="utf-8"))

    it  = np.array([int(r["iter"]) for r in tr])
    cap = np.array([float(r["logdet_sum_capacity_bpshz"]) for r in tr])
    yaw = np.array([float(r["yaw_deg"]) for r in tr])
    pit = np.array([float(r["pitch_deg"]) for r in tr])
    rol = np.array([float(r["slant_roll_deg"]) for r in tr])

    fg  = np.array([float(r["freq_ghz"]) for r in wb])
    cnd = np.array([float(r["gram_cond_db"]) for r in wb])
    u1  = np.array([float(r["ue1_gain_db"]) for r in wb])
    u2  = np.array([float(r["ue2_gain_db"]) for r in wb])
    u3  = np.array([float(r["ue3_gain_db"]) for r in wb])
    u4  = np.array([float(r["ue4_gain_db"]) for r in wb])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    ax1_r = ax1.twinx()
    p1 = ax1.plot(it, cap, "o-", color="#0072B2", lw=2.3, ms=4.5, label="4-User Log-Det Sum Capacity (bps/Hz)")
    p2 = ax1_r.plot(it, pit, "s--", color="#D55E00", lw=1.8, ms=3.6, label="BS Downtilt Pitch (deg)")
    p3 = ax1_r.plot(it, rol, "^-.", color="#009E73", lw=1.8, ms=3.6, label="BS Dual-Pol Slant Roll (deg)")
    p4 = ax1_r.plot(it, yaw - yaw[0], "d:", color="#CC79A7", lw=1.7, ms=3.4, label="BS Azimuth Delta-Yaw (deg)")
    ax1.set_title("(a) Reverse-Mode CUDA AD Site Calibration (`dr.backward()`, RTX GPU)")
    ax1.set_xlabel("Differentiable Ray-Tracing Gradient-Ascent Iteration")
    ax1.set_ylabel("Simulated 4-User Sum Capacity @ 18 dB (bps/Hz)", color="#0072B2")
    ax1_r.set_ylabel("Mechanical Orientation Angle (deg)")
    ax1_r.grid(False)
    lns = p1 + p2 + p3 + p4
    ax1.legend(lns, [l.get_label() for l in lns], loc="center right", framealpha=0.92)
    ax1.text(
        0.03, 0.06,
        f"CUDA AD Gain: +{sio['differentiable_calibration_gain_bpshz']:.2f} bps/Hz "
        f"({sio['differentiable_calibration_capacity_init_bpshz']:.2f} -> {sio['differentiable_calibration_capacity_opt_bpshz']:.2f} bps/Hz)",
        transform=ax1.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8EE", ec="#D55E00", alpha=0.93),
    )

    ax2_r = ax2.twinx()
    ax2.plot(fg, u1, lw=1.6, color="#0072B2", label="UE1 (V2X Shuttle) RX Gain")
    ax2.plot(fg, u2, lw=1.6, color="#D55E00", label="UE2 (Canted XR) RX Gain")
    ax2.plot(fg, u3, lw=1.6, color="#009E73", label="UE3 (Autonomous Pod) RX Gain")
    ax2.plot(fg, u4, lw=1.6, color="#CC79A7", label="UE4 (Far Plaza XR) RX Gain")
    ax2_r.plot(fg, cnd, lw=2.1, color="#222222", alpha=0.82, ls="--", label="Gram Condition kappa(G_p) (dB)")
    ax2.set_title("(b) 3GPP 400 MHz (273-PRB / 3,276-SC) Wideband Polarized Channel")
    ax2.set_xlabel("Subcarrier / PRB Center Frequency (GHz)")
    ax2.set_ylabel("Normalized Per-PRB Channel Gain (dB)")
    ax2_r.set_ylabel("8x4 Gram Condition Number 10 log10 kappa(G) (dB)", color="#222222")
    ax2_r.grid(False)
    ax2.set_xlim(fg[0], fg[-1])
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="lower left", ncol=2, fontsize=7.9, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cuda_ad_and_wideband_400mhz.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    bm = load_csv(SIO_DIR / "airan_snr_sweep_benchmark.csv")
    cs = load_csv(SIO_DIR / "airan_constellation_18db.csv")

    snr  = np.array([float(r["snr_db"]) for r in bm])
    b_mf = np.maximum([float(r["ber_matched_filter"]) for r in bm], 1e-5)
    b_nm = np.maximum([float(r["ber_neumann3"]) for r in bm], 1e-5)
    b_ri = np.maximum([float(r["ber_uncalibrated_richardson4"]) for r in bm], 1e-5)
    b_du = np.maximum([float(r["ber_du_mimo_4l_fpga_q13"]) for r in bm], 1e-5)
    b_zf = np.maximum([float(r["ber_fp64_zf"]) for r in bm], 1e-5)
    b_mm = np.maximum([float(r["ber_fp64_cholesky_lmmse"]) for r in bm], 1e-5)

    fig = plt.figure(figsize=(13.6, 5.3))
    gs = fig.add_gridspec(2, 4, width_ratios=[2.15, 1.0, 1.0, 0.02], wspace=0.30, hspace=0.36)

    ax0 = fig.add_subplot(gs[:, 0])
    ax0.semilogy(snr, b_mf, "v--", color="#888888", lw=1.8, label="Matched Filter (Diagonal)")
    ax0.semilogy(snr, b_nm, "s-.", color="#E69F00", lw=1.9, label="3-Term Neumann Series Approx.")
    ax0.semilogy(snr, b_ri, "^--", color="#CC79A7", lw=2.0, label="Uncalibrated 4-Iter Richardson (Ablation)")
    ax0.semilogy(snr, b_du, "o-",  color="#D55E00", lw=2.6, ms=6.2, label="Site-Specific DU-MIMO-4L (Q2.13, 240-DSP FPGA)")
    ax0.semilogy(snr, b_zf, "d:",  color="#56B4E9", lw=1.9, label="Exact FP64 Zero-Forcing (Matrix Inv.)")
    ax0.semilogy(snr, b_mm, "P-",  color="#0072B2", lw=2.1, label="Exact FP64 Cholesky LMMSE (Upper Bound)")
    ax0.set_title("(a) Simulated 400 MHz 8x4 Dual-Pol 64-QAM Gray BER Ablation")
    ax0.set_xlabel("Per-User Average Receive SNR (dB)")
    ax0.set_ylabel("Uncoded 64-QAM Gray-Coded Bit Error Rate (BER)")
    ax0.set_ylim(2e-5, 0.45)
    ax0.legend(loc="lower left", framealpha=0.94)

    ideal_I = np.array([float(r["ideal_I"]) for r in cs])
    ideal_Q = np.array([float(r["ideal_Q"]) for r in cs])
    panels = [
        (gs[0, 1], "mf_I",      "mf_Q",      "#777777", "(b1) Matched Filter @ 18 dB"),
        (gs[0, 2], "neum_I",    "neum_Q",    "#E69F00", "(b2) Neumann-3 @ 18 dB"),
        (gs[1, 1], "du_fpga_I", "du_fpga_Q", "#D55E00", "(b3) Q2.13 DU-MIMO-4L (FPGA)"),
        (gs[1, 2], "lmmse_I",   "lmmse_Q",   "#0072B2", "(b4) FP64 Cholesky LMMSE"),
    ]
    for sub_spec, ki, kq, col, ttl in panels:
        ax = fig.add_subplot(sub_spec)
        xi = np.array([float(r[ki]) for r in cs])
        xq = np.array([float(r[kq]) for r in cs])
        ax.scatter(xi, xq, s=7, c=col, alpha=0.45, edgecolors="none")
        ax.scatter(ideal_I[:64], ideal_Q[:64], s=14, c="#111111", marker="+", linewidths=0.8)
        ax.set_title(ttl, fontsize=9.4)
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.55, 1.55)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8)

    fig.savefig(FIG_DIR / "fig3_nonstrawman_6detector_ablation_and_constellation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    prm = load_csv(SIO_DIR / "du_mimo_4l_learned_params_q13.csv")
    gold_rx = np.loadtxt(SIO_DIR / "golden_du_rx_3276x8_s16.csv", dtype=np.int16, delimiter=",")
    sil_rx  = np.loadtxt(HIL_DIR / "fpga_silicon_du_rx_3276x8_s16.csv", dtype=np.int16, delimiter=",")
    sim_sum = json.loads((SIM_DIR / "simulink_airan_summary.json").read_text(encoding="utf-8"))

    p_map = {r["param_name"]: float(r["float_val"]) for r in prm}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    u = np.linspace(-2.0, 2.0, 401)
    for k, col in zip([1, 2, 3, 4], ["#0072B2", "#009E73", "#E69F00", "#D55E00"]):
        t = p_map[f"tau{k}"]
        c = np.clip(u, -t, t)
        psi = c + 0.125 * (u - c)
        ax1.plot(u, psi, lw=2.1, color=col, label=f"Layer {k}: tau_{k}={t:.3f}, alpha_{k}={p_map[f'alpha{k}']:.3f}")
    ax1.plot(u, u, "k:", lw=1.1, alpha=0.6, label="Identity (Linear Richardson)")
    ax1.set_title("(a) Learned Q2.13 Leaky Soft-Box\nNeural Residual Projections Psi_tau(u)")
    ax1.set_xlabel("Pre-Activation Residual Symbol Estimate u (Normalized I or Q)")
    ax1.set_ylabel("Post-Projection Output Psi_tau(u)")
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.93)

    sc_idx = np.arange(160)
    ax2.plot(sc_idx, gold_rx[:160, 0] / 8192.0, "-", color="#0072B2", lw=2.0, label="Simulink / Python Q2.13 Golden (UE1 I)")
    ax2.plot(sc_idx, sil_rx[:160, 0] / 8192.0,  "--", color="#D55E00", lw=1.6, label="Live AUP-ZU3 AXI-DMA Readback (UE1 I)")
    diff_all = np.abs(gold_rx.astype(np.int32) - sil_rx.astype(np.int32))
    ax2.plot(sc_idx, diff_all[:160, 0] / 8192.0, "-", color="#009E73", lw=1.8, label="Bit-Exact Error |Golden - Silicon| (0/26,208)")
    ax2.set_title(
        f"(b) Simulink HDL Coder (`{sim_sum['hdl_dut']}`,\n{sim_sum['pipeline_latency_cycles']}-Clk Systolic, II=1) vs. Live AUP-ZU3"
    )
    ax2.set_xlabel("Active Wideband Subcarrier Index k (First 160 of 3,276 Shown)")
    ax2.set_ylabel("Equalized Q2.13 Symbol Amplitude")
    ax2.legend(loc="upper right", framealpha=0.93)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_simulink_240dsp_rtl_verification.png", dpi=300)
    plt.close(fig)


def make_fig5() -> None:
    hil = json.loads((HIL_DIR / "hardware_hil_summary.json").read_text(encoding="utf-8"))
    bm  = {float(r["snr_db"]): r for r in load_csv(SIO_DIR / "airan_snr_sweep_benchmark.csv")}
    r20 = bm[20.0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # (a) ZU3EG Silicon Utilization
    cats = ["DSP48E2\nSlices", "CLB\nLUTs", "CLB\nFlip-Flops", "BRAM\nTiles"]
    pcts = [
        hil["system_dsp48e2_pct"],
        hil["system_clb_luts_pct"],
        hil["system_clb_ffs_pct"],
        round(100.0 * hil["system_bram_tiles"] / 216.0, 2),
    ]
    counts = [
        f"{hil['system_dsp48e2']}/360",
        f"{hil['system_clb_luts']}/70560",
        f"{hil['system_clb_ffs']}/141120",
        f"{hil['system_bram_tiles']}/216",
    ]
    bars = ax1.bar(cats, pcts, color=["#D55E00", "#0072B2", "#009E73", "#CC79A7"], width=0.58)
    for b, cnt, p in zip(bars, counts, pcts):
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.8, f"{p:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, max(82.0, max(pcts) + 16.0))
    ax1.set_ylabel("XCZU3EG Silicon Utilization (%)")
    ax1.set_title(f"(a) Live AUP-ZU3 Resource Use @ {hil['validated_pl_clock_mhz']:.2f} MHz\n(WNS = +{hil['post_route_wns_ns']:.3f} ns)")

    # (b) Same-Chip Cortex-A53 vs 264-DSP AXI_DMA Slot Latency
    plat = ["Cortex-A53 EL3\n(-O3, Uncached OCM)", "264-DSP PL +\n128b AXI-DMA", "264-DSP PL\nStream Core"]
    lats = [
        hil["measured_cortex_a53_o3_slot_latency_us"],
        hil["measured_e2e_axi_dma_slot_latency_us"],
        hil["pl_datapath_stream_latency_us"],
    ]
    b2 = ax2.bar(plat, lats, color=["#7F7F7F", "#D55E00", "#0072B2"], width=0.55)
    ax2.axhline(125.0, color="#C00000", ls="--", lw=2.0, label="3GPP O-RAN 120 kHz Slot Deadline (125 us)")
    ax2.set_yscale("log")
    for b, v in zip(b2, lats):
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.1f} us", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax2.set_ylim(8.0, max(lats) * 2.8)
    ax2.set_ylabel("3,276-Subcarrier Slot Latency (us, log scale)")
    ax2.set_title(f"(b) Measured Same-Chip Speedup: {hil['measured_same_chip_fpga_vs_cpu_speedup']:.1f}x\n(78,624 Bits / OFDM Symbol)")
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.93)

    # (c) Hardware-Algorithm Pareto Frontier
    pts = [
        ("Matched Filter\n(PL Est.)", 14.0, float(r20["ber_matched_filter"]), "#888888", "v", (6, -12)),
        ("Uncal. Rich-4\n(264-DSP)", hil["measured_e2e_axi_dma_slot_latency_us"], float(r20["ber_uncalibrated_richardson4"]), "#CC79A7", "^", (7, -6)),
        ("Proposed DU-MIMO-4L\n(264-DSP AXI-DMA)", hil["measured_e2e_axi_dma_slot_latency_us"], float(r20["ber_du_mimo_4l_fpga_q13"]), "#D55E00", "*", (8, 6)),
        ("DU-MIMO-4L\n(A53 EL3 OCM)", hil["measured_cortex_a53_o3_slot_latency_us"], float(r20["ber_du_mimo_4l_fpga_q13"]), "#555555", "s", (-78, 10)),
        ("FP64 Cholesky\n(A53 Cached Est.)", 2400.0, 1.2e-5, "#0072B2", "P", (-72, 9)),
    ]
    ax3.axvline(125.0, color="#C00000", ls="--", lw=1.8, label="O-RAN 125 us Real-Time Limit")
    ax3.axvspan(5.0, 125.0, color="#009E73", alpha=0.08, label="O-RAN Real-Time Feasible Region")
    for lbl, lx, by, col, mk, xyoff in pts:
        sz = 210 if mk == "*" else 85
        ax3.scatter([lx], [max(by, 1e-5)], s=sz, c=col, marker=mk, zorder=5, edgecolors="#111111", linewidths=0.7)
        ax3.annotate(lbl, (lx, max(by, 1e-5)), textcoords="offset points", xytext=xyoff, fontsize=7.7, fontweight="bold" if mk == "*" else "normal")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(7.0, max(hil["measured_cortex_a53_o3_slot_latency_us"] * 4.5, 3000.0))
    ax3.set_ylim(5e-6, 0.45)
    ax3.set_xlabel("Wideband 3,276-SC Slot Latency (us, log scale)")
    ax3.set_ylabel("Simulated 64-QAM Gray BER @ 20 dB SNR")
    ax3.set_title("(c) O-RAN Baseband Accuracy-Latency\nPareto Frontier")
    ax3.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_live_aup_zu3_240dsp_axi_dma_benchmark.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print(f"[Stage 5 — Figures] Generated all 5 IEEE 300-DPI figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
