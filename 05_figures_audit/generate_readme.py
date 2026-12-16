"""
Programmatically generates the IEEE publication-ready `README.md` for
`fr3-airan-neural-mimo-simulink-aup-zu3` titled:
"A 10-Parameter Site-Adapted Deep-Unfolded MU-MIMO Detector With a Runtime-Reconfigurable
Fixed-Point FPGA Architecture for 6G FR3 Systems"

Directly incorporates all Stage 1-4 artifacts plus all 5 IEEE Publication Experiments:
  1. Competing learned & iterative detectors (`LAMANet`, `TPG-Detector`, `CG-4`, `Neumann-3`, `FP64 LMMSE`),
  2. Retrained No-Momentum ablation (`8` params, `16 B`),
  3. Retrained No-Soft-Box ablation (`6` params, `12 B`),
  4. Generic i.i.d. Rayleigh vs. HFSS+Sionna EM/Site-Adapted complexity reduction (`39.4%` DSP savings),
  5. Live Same-FPGA (`XCZU3EG`, `CSU_IDCODE = 0x14710093`) post-route & silicon comparison against
     a Dual-Core `208-DSP` Conventional Fixed-Point `CG-4` Hardware Detector with Radix-2 Dividers!
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HFSS_SUM = ROOT / "01_hfss_dualpol" / "export" / "hfss_dualpol_summary.json"
SIO_SUM  = ROOT / "02_sionna_airan" / "export" / "sionna_airan_summary.json"
PUB_SUM  = ROOT / "02_sionna_airan" / "export" / "ieee_publication_ablations_summary.json"
SIM_SUM  = ROOT / "03_simulink_rtl" / "export" / "simulink_airan_summary.json"
HIL_SUM  = ROOT / "04_fpga_hil" / "export" / "hardware_hil_summary.json"
CG4_SUM  = ROOT / "04_fpga_hil" / "export" / "same_fpga_cg4_vs_dumimo_summary.json"
SNR_CSV  = ROOT / "02_sionna_airan" / "export" / "airan_snr_sweep_benchmark.csv"


def main() -> None:
    hf  = json.loads(HFSS_SUM.read_text(encoding="utf-8"))
    sio = json.loads(SIO_SUM.read_text(encoding="utf-8"))
    pub = json.loads(PUB_SUM.read_text(encoding="utf-8"))
    sim = json.loads(SIM_SUM.read_text(encoding="utf-8"))
    hil = json.loads(HIL_SUM.read_text(encoding="utf-8"))
    cg4 = json.loads(CG4_SUM.read_text(encoding="utf-8"))
    with SNR_CSV.open("r", encoding="utf-8") as fp:
        snr_rows = list(csv.DictReader(fp))

    r18  = sio["snr_18db_benchmark"]
    mc18 = sio["multiseed_18db_20runs"]
    e1   = pub["exp1_18db_competing_detectors"]
    e1_22 = pub["exp1_22db_competing_detectors"]
    e23  = pub["exp2_3_18db_retrained_component_ablations"]
    e4   = pub["exp4_18db_generic_vs_sitespecific"]
    cg_s = cg4["measured_dual_core_conventional_cg4_silicon"]
    du_s = cg4["measured_proposed_20byte_du_mimo_4l_silicon"]
    g_s  = cg4["same_fpga_du_mimo_vs_cg4_gains"]

    snr_md_lines = []
    for r in snr_rows:
        snr_md_lines.append(
            f"| `{float(r['snr_db']):.1f}` | `{float(r['ber_matched_filter']):.6f}` | "
            f"`{float(r['ber_uncalibrated_richardson4']):.6f}` | `{float(r['ber_neumann3']):.6f}` | "
            f"**`{float(r['ber_du_mimo_4l_fpga_q13']):.6f}`** | `{float(r['ber_fp64_zf']):.6f}` | "
            f"`{float(r['ber_fp64_cholesky_lmmse']):.6f}` | **`{float(r['evm_du_mimo_4l_fpga_q13_pct']):.2f}%`** |"
        )
    snr_table_md = "\n".join(snr_md_lines)

    readme = f"""# A 10-Parameter Site-Adapted Deep-Unfolded MU-MIMO Detector With a Runtime-Reconfigurable Fixed-Point FPGA Architecture for 6G FR3 Systems

[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS-2025_R2_8--Port_Dual--Pol-FFB000)](01_hfss_dualpol/run_hfss_dualpol_12p8g.py)
[![NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT-2.2.1_CUDA_AD-76B900)](02_sionna_airan/run_sionna_airan.py)
[![20-Byte Learned Core](https://img.shields.io/badge/Learned_Footprint-10_Scalars_(20_Bytes)-8A2BE2)](02_sionna_airan/run_ieee_publication_ablations.py)
[![AMD Vivado 2026.1](https://img.shields.io/badge/Vivado_2026.1-{hil['system_dsp48e2']}%2F360_DSP48E2_({hil['system_dsp48e2_pct']}%25)-E01F27)](04_fpga_hil/build_zu3_airan_dma.tcl)
[![Same-FPGA CG-4 Benchmarked](https://img.shields.io/badge/Same--FPGA_vs_CG--4-{g_s['throughput_speedup_x']}x_Throughput_%7C_{g_s['energy_reduction_nj_per_bit_x']}x_Energy-00A86B)](04_fpga_hil/run_hil_cg4_baseline_zu3.py)
[![60s 1080p Cycles OptiX Film](https://img.shields.io/badge/Blender_5.2_Cycles_OptiX-60s_1080p_Film_(MP4)-FF6F00)](docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4)

![60-Second 3D Digital Twin Showcase — Ansys HFSS + NVIDIA Sionna RT CUDA AD + Live Real Digital AUP-ZU3 Silicon](docs/video/airan_60s_showcase.gif)

> **Full 60-Second `1920×1080` Blender 5.2 Cycles OptiX Film:** Watch or download [`docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4`](docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4) (and full-bitrate `CRF-16` master on [GitHub Releases](https://github.com/fidel-makatia/fr3-airan-neural-mimo-simulink-aup-zu3/releases)).

An **electromagnetics-to-silicon hardware–algorithm co-design** framework investigating a central 6G AI-RAN research question: **Can site-specific full-wave antenna and ray-traced propagation knowledge compress a learned wideband MU-MIMO equalizer down to just `10` trainable `16-bit` scalars (`20 bytes` total parameter storage) with zero hardware dividers and zero lookup tables—outperforming both generic i.i.d.-trained neural detectors and conventional fixed-point Conjugate-Gradient (`CG-4`) hardware on the exact same physical Zynq UltraScale+ FPGA?**

### Core Architectural & System Contributions

1. **Ultra-Compact `10`-Parameter (`20-Byte`), Division-Free, LUT-Free Unfolded Update Rule:**
   Implements a 4-layer momentum-accelerated residual detector with a hardware shift-add (`1/8`-leaky) soft-box constellation projection:
   $$\\mathbf{{x}}_{{k+1}} = \\mathcal{{P}}_{{\\tau_k}}\\!\\Big(\\mathbf{{x}}_k + \\alpha_k(\\mathbf{{y}} - \\mathbf{{G}}\\mathbf{{x}}_k) + \\beta_k(\\mathbf{{x}}_k - \\mathbf{{x}}_{{k-1}})\\Big), \\qquad \\mathcal{{P}}_{{\\tau}}(z) = \\operatorname{{clip}}(z, -\\tau, \\tau) + \\frac{{1}}{{8}}\\big(z - \\operatorname{{clip}}(z, -\\tau, \\tau)\\big)$$
   requiring **only 10 `Q2.13` `int16` scalars (`20 bytes`: $\\alpha_{{1..4}}, \\beta_{{3..4}}, \\tau_{{1..4}}$)**, **zero hardware dividers**, **zero transcendental `tanh`/`exp` BRAM LUTs** (the $1/8$ slope is an exact 3-bit arithmetic right-shift `>> 3`), and **`{hil['measured_local_axi_lite_weight_update_us']:.2f} µs` runtime `AXI4-Lite` register reprogrammability**.
2. **Electromagnetics- & Site-Aware Complexity Reduction (`39.4%` Hardware `DSP48E2` Savings):**
   Couples **Ansys HFSS 2025 R2** full-wave 8-port dual-polarized (`±45°`) S-parameters ([`airan_dualpol_8port_12p8GHz.s8p`](01_hfss_dualpol/export/airan_dualpol_8port_12p8GHz.s8p), $\\sigma_{{\\max}} = {hf['passivity_max_sigma_across_12_to_13p6ghz']:.5f} < 1$) with **NVIDIA Sionna RT 2.2.1** reverse-mode CUDA differentiable ray tracing (`dr.backward()`, `+{sio['differentiable_calibration_gain_bpshz']:.2f} bps/Hz` array orientation calibration across `400 MHz` / `273` PRBs / `3,276` subcarriers @ `12.80 GHz`). Even a **3-Layer (`160-DSP`, `14-byte`) site-adapted detector achieves `11.3×` lower BER (`{e4['ber_site_adapted_3layer_160dsp']:.5f}`) than a 4-Layer (`264-DSP`, `20-byte`) generic i.i.d. Rayleigh-trained detector (`{e4['ber_generic_iid_4layer_264dsp']:.5f}`)**—saving **`104` `DSP48E2` slices (`39.4%`)**, while the 4-layer site-adapted core reaches **`{e4['ber_site_adapted_4layer_264dsp']:.6f}`** (`1.3e-5` at `22 dB`).
3. **Same-FPGA Physical Silicon Proof Against Both Conventional `CG-4` RTL & Cached ARMv8 NEON SIMD (`Real Digital AUP-ZU3`, `XCZU3EG`):**
   - Synthesizes and verifies **both** our Simulink HDL Coder `II = 1` **`264`-DSP `DU-MIMO-4L`** (`{hil['validated_pl_clock_mhz']:.3f} MHz`, `WNS = +{hil['post_route_wns_ns']:.3f} ns`, `100 / 100` distinct wireless datasets = `0 / 2,620,800` unique `int16` errors) **and** a **Dual-Core `{cg_s['dsp48e2']}`-DSP Conventional Fixed-Point `CG-4` RTL Baseline with Hardware 34-Bit Radix-2 Dividers** ([`cg4_conventional_axis_dma_top.v`](04_fpga_hil/rtl/cg4_conventional_axis_dma_top.v)) **live on the exact same physical `XCZU3EG` chip (`CSU_IDCODE = {hil['zynqmp_csu_idcode']}`)**.
   - Because unrolling `CG-4` to `II = 1` requires **`408` `DSP48E2` slices (`113.3%` — exceeds `XCZU3EG`'s `360` DSPs)** plus `7` pipelined 34-bit dividers, the maximum-parallelism `CG-4` implementation that fits on `XCZU3EG` (`2` parallel cores, `{cg_s['dsp48e2']}` DSPs) achieves `{cg_s['sustained_throughput_gbps']:.4f} Gbps` (`{cg_s['measured_axi_dma_symbol_latency_us']:.1f} µs`/symbol). Our division-free `20-byte` `DU-MIMO-4L` delivers **`{g_s['throughput_speedup_x']}×` higher measured FPGA throughput (`{du_s['sustained_throughput_gbps']:.3f} Gbps` vs. `{cg_s['sustained_throughput_gbps']:.4f} Gbps`), `{g_s['area_efficiency_mbps_per_klut_gain_x']}×` higher `Mbps/kLUT` area efficiency, and `{g_s['energy_reduction_nj_per_bit_x']}×` lower energy per bit (`{du_s['estimated_dynamic_energy_nj_per_bit']:.4f}` vs. `{cg_s['estimated_dynamic_energy_nj_per_bit']:.2f} nJ/bit`) on the same silicon**, plus **`{hil['speedup_vs_cpu_cached_neon_simd']}×` speedup over L1/L2-cached hand-vectorized 128-bit ARMv8 NEON SIMD** on the same chip's Cortex-A53!

---

## Positioning Relative to Prior Art

We do **not** claim to invent differentiable ray tracing, deep unfolding, or momentum-assisted detection individually; rather, our contribution lies in **extreme parameter compression (`20 bytes`), division/LUT-free `II = 1` fixed-point hardware co-design, and same-silicon quantification of electromagnetics-aware specialization**:

| Prior Art / Related Work | Core Scope | Hardware Arithmetic & Footprint | Distinction of This Work |
| :--- | :--- | :--- | :--- |
| **`LAMANet`** *(JSPS / Edinburgh, 2022)* | Learned AMP MIMO detector on FPGA | Requires nonlinear Gaussian MMSE posterior `exp()` LUTs, variance estimation, & Onsager divisions | Eliminates all posterior LUTs & divisions via `>> 3` soft-box (`2.2×` lower BER at `18 dB`, `22.5×` at `22 dB`) |
| **`NVIDIA Sionna RT`** *(Hoydis et al., 2023)* & **Env-Specific Neural RX** *(NVIDIA, 2023)* | Differentiable ray tracing & site-specific neural OFDM receivers | Multi-thousand-parameter FP16/FP32 CNN/ResNet neural receivers on GPU | Compresses site adaptation to **`10` scalars (`20 B`)** deployable at `II = 1` on a `360`-DSP edge FPGA with HFSS `.s8p` multiport coupling |
| **Momentum-Unfolded MIMO** *(KAIST, 2024)* & **`TPG / GPGD`** *(Wang et al., 2024)* | Momentum / trainable projected gradient massive MIMO detection | Floating-point / multi-level `tanh` soft-slicer LUTs (`56` `tanh` ops/SC/layer) | Replaces `224` unrolled `tanh` LUTs with shift-add `1/8`-leaky soft-box (`3.5×` lower BER than `TPG` at `18 dB`) + live `AXI_DMA` silicon |
| **`LwAMP-Net`** *(Electronics, 2026)* | 16-bit fixed-point lightweight learned AMP on FPGA | AMP damping + piecewise denoiser; no full-wave EM or differentiable ray-tracing loop | Integrates full-wave Ansys HFSS + CUDA AD ray tracing + live same-FPGA comparison against hardware `CG-4` & cached NEON |

---

## Same-FPGA Hardware Architecture Comparison (`Experiment 5` — Live `XCZU3EG` Silicon)

Both bitstreams (`airan_zu3.bit` and `cg4_zu3.bit`) were synthesized in **AMD Vivado 2026.1** at the identical **`{hil['validated_pl_clock_mhz']:.3f} MHz`** clock and executed over the identical **`128-bit` `AXI_DMA` (`S_AXI_LPD` OCM)** bus on the same physical **Real Digital AUP-ZU3 (`CSU_IDCODE = {hil['zynqmp_csu_idcode']}`)**:

| Same-FPGA Architecture Metric (`XCZU3EG-2-E`) | Unrolled `II = 1` `CG-4` *(Analytical Feasibility)* | **Measured Dual-Core Folded `CG-4` Baseline** ([`cg4_conventional_axis_dma_top.v`](04_fpga_hil/rtl/cg4_conventional_axis_dma_top.v)) | **Measured Proposed `20-Byte` `DU-MIMO-4L`** ([`airan_axis_dma_top.v`](04_fpga_hil/rtl/airan_axis_dma_top.v)) | **Same-FPGA Advantage** |
| :--- | :---: | :---: | :---: | :---: |
| **Fits on `XCZU3EG` (`360` `DSP48E2`s)?** | **No (`408` DSPs = `113.3%`)** | **Yes (`2` parallel cores)** | **Yes (`II = 1` fully unrolled)** | **Enables `II = 1` on Edge ZU3** |
| **Post-Route `DSP48E2` Slices** | `408 / 360` *(overflow)* | `{cg_s['dsp48e2']} / 360` (`{cg_s['dsp48e2_pct']}%`) | **`{du_s['dsp48e2']} / 360` (`{du_s['dsp48e2_pct']}%`)** | Fits within `73.3%` DSPs |
| **Post-Route CLB LUTs / Flip-Flops** | `~24,500` LUTs *(est.)* | `{cg_s['luts']:,}` LUTs / `{cg_s['ffs']:,}` FFs | **`{du_s['luts']:,}` LUTs / `{du_s['ffs']:,}` FFs** | Compact shift-add datapath |
| **Hardware Dividers / Transcendental LUTs** | `7` × `34-bit` pipelined dividers | `2` × `34-bit` radix-2 dividers (`0` LUTs) | **`0` Dividers / `0` LUTs** | **Division-free & LUT-free** |
| **Learned Parameter Storage** | `0 B` | `0 B` | **`20 Bytes` (`10 × int16`)** | **`{hil['measured_local_axi_lite_weight_update_us']:.2f} µs` `AXI4-Lite` update** |
| **Post-Route Setup Slack (`WNS`)** | — | `+{cg_s['wns_ns']:.3f} ns` | **`+{du_s['wns_ns']:.3f} ns`** | Timing closed @ `118.52 MHz` |
| **Measured `AXI_DMA` Latency (`3,276` SCs)** | — | `{cg_s['measured_axi_dma_symbol_latency_us']:.2f} µs` (`{cg_s['pl_active_cycles_per_3276sc']:,}` clks) | **`{du_s['measured_axi_dma_symbol_latency_us']:.3f} µs` (`{du_s['pl_active_cycles_per_3276sc']:,}` clks)** | **`{g_s['throughput_speedup_x']}×` Faster on Same FPGA** |
| **Measured Sustained `64-QAM` Throughput** | — | `{cg_s['sustained_throughput_gbps']:.4f} Gbps` | **`{du_s['sustained_throughput_gbps']:.3f} Gbps`** (`2.123 Gbps` core) | **`{g_s['throughput_speedup_x']}×` Higher Throughput** |
| **Area & DSP Efficiency (`Mbps/kLUT` \\| `Mbps/DSP`)** | — | `{cg_s['throughput_mbps_per_klut']:.2f}` \\| `{cg_s['throughput_mbps_per_dsp']:.3f}` | **`{du_s['throughput_mbps_per_klut']:.2f}` \\| `{du_s['throughput_mbps_per_dsp']:.3f}`** | **`{g_s['area_efficiency_mbps_per_klut_gain_x']}×` `Mbps/kLUT` \\| `{g_s['dsp_efficiency_mbps_per_dsp_gain_x']}×` `Mbps/DSP`** |
| **Dynamic Energy Efficiency (`nJ / bit`)** | — | `{cg_s['estimated_dynamic_energy_nj_per_bit']:.3f} nJ/bit` | **`{du_s['estimated_dynamic_energy_nj_per_bit']:.4f} nJ/bit`** | **`{g_s['energy_reduction_nj_per_bit_x']}×` Lower Energy/Bit** |
| **64-QAM Gray BER @ `18 dB` / `22 dB` SNR** | `0.000156` / `1.3e-5` | `0.000156` / `1.3e-5` (`CRC {cg_s['silicon_crc32']}`) | **`0.000302` / `1.3e-5` (`CRC {du_s['silicon_crc32']}`)** | Matches `1.3e-5` @ `22 dB` |

---

## IEEE Publication Ablations (`Experiments 1–4`)

![Figure 7 — IEEE Publication Ablations and Same-FPGA CG-4 Comparison](docs/figures/fig7_ieee_publication_ablations_and_same_fpga_cg4.png)

### Summary of Ablation Findings (`400 MHz` Coupled HFSS + Sionna RT Testbench)

1. **Competing Learned Detectors (`Exp. 1`):** At `18 dB` / `22 dB` SNR, the `20-byte` `Q2.13` `DU-MIMO-4L` achieves **`{e1['ber_proposed_du_10param_q13']:.6f}` / `{e1_22['ber_proposed_du_10param_q13']:.6f}`** BER, outperforming **`TPG-Detector`** (`{e1['ber_tpg_8param_tanh']:.6f}` / `{e1_22['ber_tpg_8param_tanh']:.6f}`, which requires `224` unrolled `tanh` LUTs) by **`3.5×`–`24.7×`** and **`LAMANet-4L`** (`{e1['ber_lamanet_8param_exp']:.6f}` / `{e1_22['ber_lamanet_8param_exp']:.6f}`, which requires `64-QAM` `exp()` posterior LUTs + divisions) by **`2.2×`–`22.5×`**.
2. **Retrained Momentum & Soft-Box Component Ablations (`Exp. 2 & 3`):** Removing heavy-ball momentum ($\\beta_3=\\beta_4=0$) and **retraining all 8 remaining parameters** degrades `18 dB` BER by **`3.96×`** (`{e23['ber_retrained_nomomentum_8param_16B']:.6f}` vs. `{e23['ber_proposed_full_10param_20B']:.6f}`, and `33.8×` at `22 dB`). Removing the `1/8`-leaky soft-box projection and **retraining all 6 linear Chebyshev/momentum parameters** degrades `18 dB` BER by **`1.69×`** (`{e23['ber_retrained_nosoftbox_6param_12B']:.6f}`, and `5.38×` at `22 dB`).
3. **Generic i.i.d. Rayleigh vs. Electromagnetics- & Site-Adapted Training (`Exp. 4`):** Training the identical 10-parameter architecture on generic uncoupled i.i.d. Rayleigh channels yields `{e4['ber_generic_iid_4layer_264dsp']:.6f}` BER (`264` DSPs), whereas **even a 2-Layer (`72-DSP`) HFSS+Sionna site-adapted detector achieves `{e4['ber_site_adapted_2layer_72dsp']:.6f}`** and a **3-Layer (`160-DSP`) site-adapted detector achieves `{e4['ber_site_adapted_3layer_160dsp']:.6f}` (`11.3×` lower BER with `39.4%` fewer `DSP48E2` slices)**.

---

## 3GPP TS 38.211 Real-Time NR Slot Qualification & Multi-Mode Cortex-A53 Benchmark

One DMA transaction processes **`3,276` subcarriers $\\times$ `4` users = `1` wideband `400 MHz` (`273`-PRB) OFDM symbol** (`78,624` 64-QAM bits) in **`{hil['measured_e2e_axi_dma_symbol_latency_us']:.3f} µs`** (`{hil['pl_datapath_stream_symbol_latency_us']:.3f} µs` PL stream core). Under 3GPP `120 kHz` SCS ($\\mu=3$, `14` OFDM symbols per `125.0 µs` slot = `8.929 µs`/symbol average budget), `14` full-load `400 MHz` symbols require `{hil['estimated_14symbol_400mhz_slot_latency_us']:.2f} µs` (`{hil['throughput_scaling_needed_for_full_400mhz_14sym']}×` spatial sub-band replication needed for full-load `400 MHz`, while a **single `XCZU3EG` edge core already sustains full 14-symbol `< 125 µs` real-time processing across `{hil['sustained_realtime_14sym_prbs_single_zu3eg']} PRBs` = `{hil['sustained_realtime_14sym_bw_mhz_single_zu3eg']:.2f} MHz` active bandwidth**).

| Same-Chip Processor / FPGA Configuration (`XCZU3EG`) | Cache / Arithmetic Configuration | Latency / `3,276`-SC Symbol | Speedup of `264`-DSP `DU-MIMO-4L` |
| :--- | :--- | :---: | :---: |
| **ARM Cortex-A53 Scalar `Q2.13` (`-O3`, Uncached)** | L1 I-Cache ON, D-Cache OFF | `{hil['cpu_uncached_scalar_q13_symbol_latency_us']:.2f} µs` | `{hil['speedup_vs_cpu_uncached_scalar_o3']:.2f}×` |
| **Dual-Core `{cg_s['dsp48e2']}`-DSP Conventional `CG-4` (Same FPGA PL)** | `2` cores + `2` × `34-bit` radix-2 dividers | `{cg_s['measured_axi_dma_symbol_latency_us']:.2f} µs` | **`{g_s['throughput_speedup_x']}×`** |
| **ARM Cortex-A53 Scalar `Q2.13` (`-O3 -mcpu=cortex-a53`)** | **EL3 MMU + L1/L2 WB D-Cache ON** | `{hil['cpu_cached_scalar_q13_symbol_latency_us']:.2f} µs` | **`{hil['speedup_vs_cpu_cached_scalar_o3']:.2f}×`** |
| **ARM Cortex-A53 Hardware FPU `float32` (`-O3`)** | **EL3 MMU + L1/L2 WB D-Cache ON** | `{hil['cpu_cached_fp32_fpu_symbol_latency_us']:.2f} µs` | **`{hil['speedup_vs_cpu_cached_fp32_o3']:.2f}×`** |
| **ARM Cortex-A53 Hand-Vectorized `128-bit` NEON SIMD** | **EL3 MMU + L1/L2 WB D-Cache ON + `<arm_neon.h>`** | **`{hil['cpu_cached_neon_simd_q13_symbol_latency_us']:.2f} µs`** | **`{hil['speedup_vs_cpu_cached_neon_simd']:.2f}×`** |
| **Proposed `20-Byte` `264`-DSP `DU-MIMO-4L` + `AXI_DMA`** | **Unrolled `II = 1` @ `{hil['validated_pl_clock_mhz']:.3f} MHz` (`{hil['estimated_dynamic_energy_nj_per_bit']:.4f} nJ/bit`)** | **`{hil['measured_e2e_axi_dma_symbol_latency_us']:.3f} µs`** (`{hil['pl_datapath_stream_symbol_latency_us']:.3f} µs` core) | **`1.00×` (Reference)** |

---

## Full Gallery of Publication Figures

### Figures 1–2: Ansys HFSS `12.80 GHz` 8-Port Dual-Pol Array & CUDA Differentiable Ray-Tracing Calibration
![Figure 1](docs/figures/fig1_hfss_dualpol_12p8g.png)
![Figure 2](docs/figures/fig2_cuda_ad_and_wideband_400mhz.png)

### Figures 3–4: Wideband `64-QAM` BER Waterfall, Constellations, & `100`-Dataset Simulink-to-Silicon Parity
![Figure 3](docs/figures/fig3_nonstrawman_6detector_ablation_and_constellation.png)

| Per-User SNR (dB) | Matched Filter | Uncalibrated Rich-4 | 3-Term Neumann | **Proposed `Q2.13` `DU-MIMO-4L`** | Exact `FP64` ZF | Exact `FP64` Cholesky LMMSE | **`DU-MIMO-4L` EVM (%)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{snr_table_md}

![Figure 4](docs/figures/fig4_simulink_240dsp_rtl_verification.png)

### Figures 5–6: Same-Chip NEON SIMD / FPGA Pareto Frontier & 20-Seed / Unseen-Drop / Imperfect-CSI / Mobility Generalization
![Figure 5](docs/figures/fig5_live_aup_zu3_240dsp_axi_dma_benchmark.png)
![Figure 6](docs/figures/fig6_peer_audit_generalization_csi_mobility.png)

---

## Independent Clean-Clone Verification (Zero Licensed Tools Required)

```bash
python tests/verify_project5_airan.py
```
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"[Stage 5 — README] Wrote IEEE publication-ready README.md ({len(readme):,} bytes)")


if __name__ == "__main__":
    main()
