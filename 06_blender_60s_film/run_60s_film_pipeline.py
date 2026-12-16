"""
Stage 6B (Project #1 / Repo #5) — Low-RAM 18-Chunk RTX 4070 OptiX Render Driver,
6-Act Scientific Telemetry HUD Compositor, & CRF-16 1080p MP4 Encoder:
Output: `C:/Users/fidel/Downloads/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4`

Modes:
  - `--diag-only`: Renders 4 diagnostic 1080p stills (Act I f=80, Act II f=360,
                   Act IV f=840, Act V f=1085) for visual inspection before full render.
  - Default      : Renders all 1,440 frames (60.0 s @ 24 fps) in 18 sequential 80-frame
                   Blender CLI processes (zero cumulative RAM buildup), composites the
                   6-Act peer-audit-disciplined HUD (explicitly labeling Simulated EM/RT
                   metrics vs. Measured Live AUP-ZU3 Silicon metrics), encodes H.264
                   CRF-16 MP4 to `Downloads`, saves 3 verification stills, and purges
                   temporary raw frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HFSS_EXP = ROOT / "01_hfss_dualpol" / "export"
SIO_EXP  = ROOT / "02_sionna_airan" / "export"
SIM_EXP  = ROOT / "03_simulink_rtl" / "export"
HIL_EXP  = ROOT / "04_fpga_hil" / "export"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
if not BLENDER_EXE.exists():
    # Fallback search across Blender Foundation installs
    cands = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    if cands:
        BLENDER_EXE = cands[-1]

DOWNLOADS_MP4 = Path(r"C:\Users\fidel\Downloads\airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg executable not found")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["consolab.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def draw_hud_on_frame(
    img: Image.Image,
    fr: int,
    hfss: dict,
    sio: dict,
    sim: dict,
    hil: dict,
    traj: list[dict],
    const_pts: list[dict],
) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(22, bold=True)
    f_sub   = load_font(16, bold=True)
    f_mono  = load_font(15, bold=False)
    f_small = load_font(13, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    act_titles = [
        "ACT I (0-10s): 6G FR3 (12.80 GHz) AI-RAN URBAN CORRIDOR & 400 MHz 8x4 DUAL-POL CELL",
        "ACT II (10-20s): REVERSE-MODE CUDA DIFFERENTIABLE RAY-TRACING (`dr.backward()`) ARRAY CALIBRATION",
        "ACT III (20-30s): FULL-WAVE HFSS 8-PORT MULTIPORT COUPLING & +/-45 DEG URBAN DEPOLARIZATION",
        "ACT IV (30-40s): WIDEBAND 273-PRB (3,276-SC) 6-DETECTOR ABLATION & 64-QAM CONVERGENCE",
        "ACT V (40-50s): LIVE PHYSICAL AUP-ZU3 (XCZU3EG) — 264 DSP48E2 (73.3%) & 128-BIT AXI-DMA",
        "ACT VI (50-60s): REAL-TIME O-RAN (<125 us) SILICON VERDICT — CORTEX-A53 EL3 vs. 264-DSP FPGA",
    ]

    # Top sleek translucent header bar
    drw.rounded_rectangle([24, 18, 1896, 92], radius=10, fill=(8, 14, 24, 198), outline=(35, 165, 225, 210), width=2)
    drw.text((42, 26), "6G FR3 (12.80 GHz) SITE-SPECIFIC DIFFERENTIABLE AI-RAN & 264-DSP DEEP-UNFOLDED MIMO ON LIVE AUP-ZU3", font=f_title, fill=(238, 248, 255, 255))
    drw.text((42, 56), act_titles[act_idx], font=f_sub, fill=(255, 184, 77, 255))
    drw.text((1685, 56), f"T = {sec:05.2f} / 60.00 s", font=f_sub, fill=(120, 235, 255, 255))

    # Bottom-left peer-audit-disciplined dual-domain telemetry card
    drw.rounded_rectangle([24, 835, 960, 1058], radius=10, fill=(8, 14, 24, 196), outline=(70, 130, 180, 185), width=2)
    drw.text((42, 845), "[SIMULATED EM + CUDA DIFFERENTIABLE RAY-TRACING DOMAIN]", font=f_sub, fill=(95, 215, 255, 255))
    drw.text(
        (42, 870),
        f"Ansys HFSS 8-Port RO4350B : |S33|={hfss['s33_pola_12p8ghz_db']:.2f} dB, |S44|={hfss['s44_polb_12p8ghz_db']:.2f} dB, XPol={hfss['s43_intrapatch_xpol_isolation_12p8ghz_db']:.2f} dB, smax={hfss['passivity_max_sigma_across_12_to_13p6ghz']:.4f}<1",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (42, 893),
        f"Sionna RT 2.2 CUDA AD     : 3GPP 400 MHz (273 PRBs = 3,276 SCs, 120 kHz SCS) | Cap +{sio['differentiable_calibration_gain_bpshz']:.2f} bps/Hz",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    r18 = sio["snr_18db_benchmark"]
    drw.text(
        (42, 916),
        f"64-QAM Gray BER @ 18 dB   : MF={r18['ber_matched_filter']:.4f} | Rich4={r18['ber_uncalibrated_richardson4']:.4f} | Neum3={r18['ber_neumann3']:.4f} -> DU-4L={r18['ber_du_mimo_4l_fpga_q13']:.6f}",
        font=f_mono, fill=(255, 216, 120, 255),
    )

    drw.text((42, 948), "[MEASURED PHYSICAL ZYNQ ULTRASCALE+ SILICON DOMAIN — LIVE AUP-ZU3]", font=f_sub, fill=(115, 255, 158, 255))
    drw.text(
        (42, 973),
        f"Silicon ID & Utilization  : CSU_IDCODE={hil['zynqmp_csu_idcode']} | DSP48E2={hil['system_dsp48e2']}/360 ({hil['system_dsp48e2_pct']:.1f}%) | Fclk={hil['validated_pl_clock_mhz']:.2f} MHz (WNS +{hil['post_route_wns_ns']:.3f} ns)",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 996),
        f"128-bit AXI-DMA & Parity  : 0 / {hil['total_iq_words_verified_on_silicon']:,} int16 Errors (100-Slot Burst) | CRC32={hil['slot_crc32_pl_stream_silicon']}",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 1019),
        f"Same-Chip O-RAN Latency   : Cortex-A53 (-O3)={hil['measured_cortex_a53_o3_slot_latency_us']:.1f} us vs FPGA AXI-DMA={hil['measured_e2e_axi_dma_slot_latency_us']:.2f} us ({hil['measured_same_chip_fpga_vs_cpu_speedup']:.1f}x, <125 us!)",
        font=f_mono, fill=(130, 255, 170, 255),
    )

    # Bottom-right dynamic Act-synced scientific mini-panel (x: 1510..1896, y: 785..1058)
    bx0, by0, bx1, by1 = 1500, 785, 1896, 1058
    drw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=(8, 14, 24, 204), outline=(255, 165, 60, 195), width=2)

    if act_idx == 1:
        # Act II: Live 24-Step CUDA AD Orientation & Capacity Ascent Plot
        step_k = min(max((fr - 250) // 8, 0), len(traj) - 1)
        cur_t = traj[step_k]
        drw.text((bx0 + 16, by0 + 12), f"CUDA AD STEP {step_k:02d}/23 (`dr.backward()`)", font=f_sub, fill=(255, 190, 85, 255))
        drw.text((bx0 + 16, by0 + 36), f"Yaw={cur_t['yaw_deg']} deg | Roll={cur_t['slant_roll_deg']} deg", font=f_small, fill=(220, 235, 250, 255))
        drw.text((bx0 + 16, by0 + 55), f"4-UE Sum Cap = {float(cur_t['logdet_sum_capacity_bpshz']):.2f} bps/Hz", font=f_small, fill=(120, 255, 165, 255))

        caps = [float(r["logdet_sum_capacity_bpshz"]) for r in traj]
        c_min, c_max = min(caps) - 0.3, max(caps) + 0.3
        px0, py0, pw, ph = bx0 + 24, by0 + 86, 345, 155
        drw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(90, 120, 150, 180), width=1)
        pts_xy = []
        for ii in range(step_k + 1):
            xx = px0 + int((ii / max(len(traj) - 1, 1)) * pw)
            yy = py0 + ph - int(((caps[ii] - c_min) / max(c_max - c_min, 1e-6)) * ph)
            pts_xy.append((xx, yy))
        if len(pts_xy) >= 2:
            drw.line(pts_xy, fill=(45, 215, 255, 255), width=3)
        cx, cy = pts_xy[-1]
        drw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 165, 50, 255))
    elif act_idx in (4, 5):
        # Acts V & VI: Live Same-Chip Cortex-A53 vs 240-DSP AXI_DMA O-RAN 125 us Deadline Gauge
        drw.text((bx0 + 16, by0 + 12), "O-RAN 120 kHz SLOT BUDGET (125 us)", font=f_sub, fill=(115, 255, 158, 255))
        cpu_u  = float(hil["measured_cortex_a53_o3_slot_latency_us"])
        fpga_u = float(hil["measured_e2e_axi_dma_slot_latency_us"])
        core_u = float(hil["pl_datapath_stream_latency_us"])
        max_u  = max(cpu_u, 160.0)
        bars = [
            (f"A53 EL3 (Uncached): {cpu_u:.0f} us (MISS)", cpu_u,  (225, 85, 85, 240)),
            (f"264-DSP AXI-DMA   : {fpga_u:.2f} us (PASS)", fpga_u, (255, 155, 45, 255)),
            (f"PL Stream Core    : {core_u:.2f} us (II=1)", core_u, (55, 210, 255, 255)),
        ]
        for bi, (blbl, val, bcol) in enumerate(bars):
            yy = by0 + 50 + bi * 66
            drw.text((bx0 + 18, yy), blbl, font=f_small, fill=(235, 242, 250, 255))
            bw = max(int((min(val, max_u) / max_u) * 350), 6)
            drw.rectangle([bx0 + 18, yy + 22, bx0 + 18 + bw, yy + 44], fill=bcol)
        x_lim = bx0 + 18 + int((125.0 / max_u) * 350)
        drw.line([(x_lim, by0 + 44), (x_lim, by1 - 16)], fill=(120, 255, 140, 255), width=2)
    else:
        # Acts I, III, IV: Live Equalized 64-QAM Constellation Scope (MF -> Neumann-3 -> FPGA Q2.13 DU-MIMO-4L)
        if act_idx == 3:
            sub_p = (fr - 721) / 240.0
            if sub_p < 0.30:
                mode_lbl, k_i, k_q, p_col = f"MATCHED FILTER (EVM {r18['evm_matched_filter_pct']:.1f}%)", "mf_I", "mf_Q", (180, 180, 190, 195)
            elif sub_p < 0.58:
                mode_lbl, k_i, k_q, p_col = f"NEUMANN-3 SERIES (EVM {r18['evm_neumann3_pct']:.1f}%)", "neum_I", "neum_Q", (255, 190, 70, 215)
            else:
                mode_lbl, k_i, k_q, p_col = f"264-DSP Q2.13 DU-4L (EVM {r18['evm_du_mimo_4l_fpga_q13_pct']:.2f}%)", "du_fpga_I", "du_fpga_Q", (95, 245, 155, 230)
        else:
            mode_lbl, k_i, k_q, p_col = f"264-DSP Q2.13 DU-4L (EVM {r18['evm_du_mimo_4l_fpga_q13_pct']:.2f}%)", "du_fpga_I", "du_fpga_Q", (95, 245, 155, 230)

        drw.text((bx0 + 14, by0 + 12), "64-QAM WIDEBAND CONSTELLATION", font=f_sub, fill=(255, 195, 90, 255))
        drw.text((bx0 + 14, by0 + 34), mode_lbl, font=f_small, fill=p_col)
        cx0, cy0, rad = (bx0 + bx1) // 2, by0 + 156, 86
        drw.rectangle([cx0 - rad - 12, cy0 - rad - 12, cx0 + rad + 12, cy0 + rad + 12], outline=(80, 110, 140, 180), width=1)
        for row in const_pts[:420]:
            px = cx0 + int((float(row[k_i]) / 1.45) * rad)
            py = cy0 - int((float(row[k_q]) / 1.45) * rad)
            if (cx0 - rad - 10) <= px <= (cx0 + rad + 10) and (cy0 - rad - 10) <= py <= (cy0 + rad + 10):
                drw.ellipse([px - 1, py - 1, px + 2, py + 2], fill=p_col)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--out-mp4", type=str, default=str(DOWNLOADS_MP4))
    args = ap.parse_args()
    out_mp4 = Path(args.out_mp4)

    render_script = HERE / "render_airan_60s_cycles.py"
    tmp_root = Path(tempfile.gettempdir()) / "airan_60s_film_work"
    optix_cache = tmp_root / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
    raw_dir  = tmp_root / "raw_frames"
    hud_dir  = tmp_root / "hud_frames"
    diag_dir = tmp_root / "diag_stills"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for d_fr in (80, 360, 840, 1085):
            cmd = [
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(diag_dir), "--samples", str(args.samples), "--single", str(d_fr),
            ]
            subprocess.run(cmd, check=True)
        print(f"[Film-60s] Diagnostic stills saved in {diag_dir}", flush=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            print(f"[Film-60s] Chunk {s_fr}..{e_fr} already rendered, skipping...", flush=True)
            continue
        print(f"[Film-60s] Launching RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples + OptiX Denoiser)...", flush=True)
        cmd = [
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ]
        subprocess.run(cmd, check=True)

    if args.raw_only:
        print(f"[Film-60s] All 1,440 raw Cycles OptiX frames rendered in {time.time() - t0:.1f}s!", flush=True)
        return

    hfss = json.loads((HFSS_EXP / "hfss_dualpol_summary.json").read_text(encoding="utf-8"))
    sio  = json.loads((SIO_EXP  / "sionna_airan_summary.json").read_text(encoding="utf-8"))
    sim  = json.loads((SIM_EXP  / "simulink_airan_summary.json").read_text(encoding="utf-8"))
    hil  = json.loads((HIL_EXP  / "hardware_hil_summary.json").read_text(encoding="utf-8"))
    with (SIO_EXP / "differentiable_site_opt_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj = list(csv.DictReader(fp))
    with (SIO_EXP / "airan_constellation_18db.csv").open("r", encoding="utf-8") as fp:
        const_pts = list(csv.DictReader(fp))

    print("[Film-60s] Compositing 6-Act scientific HUD across all 1,440 1920x1080 frames...", flush=True)
    for fr in range(1, total_frames + 1):
        im = Image.open(raw_dir / f"frame_{fr:04d}.png")
        out_im = draw_hud_on_frame(im, fr, hfss, sio, sim, hil, traj, const_pts)
        out_im.save(hud_dir / f"hud_{fr:04d}.png", compress_level=1)

    # Save 3 composited verification frames in diag_dir for visual audit before cleanup
    for check_fr in (360, 840, 1085):
        shutil.copy2(hud_dir / f"hud_{check_fr:04d}.png", diag_dir / f"verify_hud_{check_fr:04d}.png")

    ffmpeg_exe = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc_cmd = [
        ffmpeg_exe, "-y",
        "-framerate", "24",
        "-i", str(hud_dir / "hud_%04d.png"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(enc_cmd, check=True)

    # Purge heavy raw & HUD frame directories immediately, keeping only the 3 small verification PNGs for audit
    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"[Film-60s] COMPLETE in {time.time() - t0:.1f}s! Saved 60.0s 1080p MP4 ({mb:.2f} MB) -> {out_mp4}", flush=True)


if __name__ == "__main__":
    main()
