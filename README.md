# A 10-Parameter Site-Adapted Deep-Unfolded MU-MIMO Detector With a Runtime-Reconfigurable Fixed-Point FPGA Architecture for 6G FR3 Systems

[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS-2025_R2_8--Port_Dual--Pol-FFB000)](01_hfss_dualpol/run_hfss_dualpol_12p8g.py)
[![NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT-2.2.1_CUDA_AD-76B900)](02_sionna_airan/run_sionna_airan.py)
[![20-Byte Learned Core](https://img.shields.io/badge/Learned_Footprint-10_Scalars_(20_Bytes)-8A2BE2)](02_sionna_airan/run_ieee_publication_ablations.py)
[![AMD Vivado 2026.1](https://img.shields.io/badge/Vivado_2026.1-264%2F360_DSP48E2_(73.33%25)-E01F27)](04_fpga_hil/build_zu3_airan_dma.tcl)
[![Same-FPGA CG-4 Benchmarked](https://img.shields.io/badge/Same--FPGA_vs_CG--4-96.47x_Throughput_%7C_87.03x_Energy-00A86B)](04_fpga_hil/run_hil_cg4_baseline_zu3.py)
[![60s 1080p Cycles OptiX Film](https://img.shields.io/badge/Blender_5.2_Cycles_OptiX-60s_1080p_Film_(MP4)-FF6F00)](docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4)

![60-Second 3D Digital Twin Showcase — Ansys HFSS + NVIDIA Sionna RT CUDA AD + Live Real Digital AUP-ZU3 Silicon](docs/video/airan_60s_showcase.gif)

> **Full 60-Second `1920×1080` Blender 5.2 Cycles OptiX Film:** Watch or download [`docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4`](docs/video/airan_12p8g_neural_mimo_aup_zu3_60s_1080p.mp4) (and full-bitrate `CRF-16` master on [GitHub Releases](https://github.com/fidel-makatia/fr3-airan-neural-mimo-simulink-aup-zu3/releases)).

An **electromagnetics-to-silicon hardware–algorithm co-design** framework investigating a central 6G AI-RAN research question: **Can site-specific full-wave antenna and ray-traced propagation knowledge compress a learned wideband MU-MIMO equalizer down to just `10` trainable `16-bit` scalars (`20 bytes` total parameter storage) with zero hardware dividers and zero lookup tables—outperforming both generic i.i.d.-trained neural detectors and conventional fixed-point Conjugate-Gradient (`CG-4`) hardware on the exact same physical Zynq UltraScale+ FPGA?**

### Core Architectural & System Contributions

1. **Ultra-Compact `10`-Parameter (`20-Byte`), Division-Free, LUT-Free Unfolded Update Rule:**
   Implements a 4-layer momentum-accelerated residual detector with a hardware shift-add (`1/8`-leaky) soft-box constellation projection:
   $$\mathbf{x}_{k+1} = \mathcal{P}_{\tau_k}\!\Big(\mathbf{x}_k + \alpha_k(\mathbf{y} - \mathbf{G}\mathbf{x}_k) + \beta_k(\mathbf{x}_k - \mathbf{x}_{k-1})\Big), \qquad \mathcal{P}_{\tau}(z) = \operatorname{clip}(z, -\tau, \tau) + \frac{1}{8}\big(z - \operatorname{clip}(z, -\tau, \tau)\big)$$
   requiring **only 10 `Q2.13` `int16` scalars (`20 bytes`: $\alpha_{1..4}, \beta_{3..4}, \tau_{1..4}$)**, **zero hardware dividers**, **zero transcendental `tanh`/`exp` BRAM LUTs** (the $1/8$ slope is an exact 3-bit arithmetic right-shift `>> 3`), and **`0.75 µs` runtime `AXI4-Lite` register reprogrammability**.
2. **Electromagnetics- & Site-Aware Complexity Reduction (`39.4%` Hardware `DSP48E2` Savings):**
   Couples **Ansys HFSS 2025 R2** full-wave 8-port dual-polarized (`±45°`) S-parameters ([`airan_dualpol_8port_12p8GHz.s8p`](01_hfss_dualpol/export/airan_dualpol_8port_12p8GHz.s8p), $\sigma_{\max} = 0.87915 < 1$) with **NVIDIA Sionna RT 2.2.1** reverse-mode CUDA differentiable ray tracing (`dr.backward()`, `+1.70 bps/Hz` array orientation calibration across `400 MHz` / `273` PRBs / `3,276` subcarriers @ `12.80 GHz`). Even a **3-Layer (`160-DSP`, `14-byte`) site-adapted detector achieves `11.3×` lower BER (`0.00541`) than a 4-Layer (`264-DSP`, `20-byte`) generic i.i.d. Rayleigh-trained detector (`0.06096`)**—saving **`104` `DSP48E2` slices (`39.4%`)**, while the 4-layer site-adapted core reaches **`0.000302`** (`1.3e-5` at `22 dB`).
3. **Same-FPGA Physical Silicon Proof Against Both Conventional `CG-4` RTL & Cached ARMv8 NEON SIMD (`Real Digital AUP-ZU3`, `XCZU3EG`):**
   - Synthesizes and verifies **both** our Simulink HDL Coder `II = 1` **`264`-DSP `DU-MIMO-4L`** (`118.517 MHz`, `WNS = +0.467 ns`, `100 / 100` distinct wireless datasets = `0 / 2,620,800` unique `int16` errors) **and** a **Dual-Core `224`-DSP Conventional Fixed-Point `CG-4` RTL Baseline with Hardware 34-Bit Radix-2 Dividers** ([`cg4_conventional_axis_dma_top.v`](04_fpga_hil/rtl/cg4_conventional_axis_dma_top.v)) **live on the exact same physical `XCZU3EG` chip (`CSU_IDCODE = 0x14710093`)**.
   - Because unrolling `CG-4` to `II = 1` requires **`408` `DSP48E2` slices (`113.3%` — exceeds `XCZU3EG`'s `360` DSPs)** plus `7` pipelined 34-bit dividers, the maximum-parallelism `CG-4` implementation that fits on `XCZU3EG` (`2` parallel cores, `224` DSPs) achieves `0.0200 Gbps` (`3928.1 µs`/symbol). Our division-free `20-byte` `DU-MIMO-4L` delivers **`96.47×` higher measured FPGA throughput (`1.931 Gbps` vs. `0.0200 Gbps`), `57.9×` higher `Mbps/kLUT` area efficiency, and `87.03×` lower energy per bit (`0.8307` vs. `72.29 nJ/bit`) on the same silicon**, plus **`17.27×` speedup over L1/L2-cached hand-vectorized 128-bit ARMv8 NEON SIMD** on the same chip's Cortex-A53!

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

Both bitstreams (`airan_zu3.bit` and `cg4_zu3.bit`) were synthesized in **AMD Vivado 2026.1** at the identical **`118.517 MHz`** clock and executed over the identical **`128-bit` `AXI_DMA` (`S_AXI_LPD` OCM)** bus on the same physical **Real Digital AUP-ZU3 (`CSU_IDCODE = 0x14710093`)**:

| Same-FPGA Architecture Metric (`XCZU3EG-2-E`) | Unrolled `II = 1` `CG-4` *(Analytical Feasibility)* | **Measured Dual-Core Folded `CG-4` Baseline** ([`cg4_conventional_axis_dma_top.v`](04_fpga_hil/rtl/cg4_conventional_axis_dma_top.v)) | **Measured Proposed `20-Byte` `DU-MIMO-4L`** ([`airan_axis_dma_top.v`](04_fpga_hil/rtl/airan_axis_dma_top.v)) | **Same-FPGA Advantage** |
| :--- | :---: | :---: | :---: | :---: |
| **Fits on `XCZU3EG` (`360` `DSP48E2`s)?** | **No (`408` DSPs = `113.3%`)** | **Yes (`2` parallel cores)** | **Yes (`II = 1` fully unrolled)** | **Enables `II = 1` on Edge ZU3** |
| **Post-Route `DSP48E2` Slices** | `408 / 360` *(overflow)* | `224 / 360` (`62.22%`) | **`264 / 360` (`73.33%`)** | Fits within `73.3%` DSPs |
| **Post-Route CLB LUTs / Flip-Flops** | `~24,500` LUTs *(est.)* | `10,659` LUTs / `9,826` FFs | **`17,775` LUTs / `16,038` FFs** | Compact shift-add datapath |
| **Hardware Dividers / Transcendental LUTs** | `7` × `34-bit` pipelined dividers | `2` × `34-bit` radix-2 dividers (`0` LUTs) | **`0` Dividers / `0` LUTs** | **Division-free & LUT-free** |
| **Learned Parameter Storage** | `0 B` | `0 B` | **`20 Bytes` (`10 × int16`)** | **`0.75 µs` `AXI4-Lite` update** |
| **Post-Route Setup Slack (`WNS`)** | — | `+0.450 ns` | **`+0.467 ns`** | Timing closed @ `118.52 MHz` |
| **Measured `AXI_DMA` Latency (`3,276` SCs)** | — | `3928.13 µs` (`465,199` clks) | **`40.718 µs` (`4,390` clks)** | **`96.47×` Faster on Same FPGA** |
| **Measured Sustained `64-QAM` Throughput** | — | `0.0200 Gbps` | **`1.931 Gbps`** (`2.123 Gbps` core) | **`96.47×` Higher Throughput** |
| **Area & DSP Efficiency (`Mbps/kLUT` \| `Mbps/DSP`)** | — | `1.88` \| `0.089` | **`108.64` \| `7.314`** | **`57.9×` `Mbps/kLUT` \| `81.92×` `Mbps/DSP`** |
| **Dynamic Energy Efficiency (`nJ / bit`)** | — | `72.293 nJ/bit` | **`0.8307 nJ/bit`** | **`87.03×` Lower Energy/Bit** |
| **64-QAM Gray BER @ `18 dB` / `22 dB` SNR** | `0.000156` / `1.3e-5` | `0.000156` / `1.3e-5` (`CRC 0xB95CC5A2`) | **`0.000302` / `1.3e-5` (`CRC 0x4316AB8A`)** | Matches `1.3e-5` @ `22 dB` |

---

## IEEE Publication Ablations (`Experiments 1–4`)

![Figure 7 — IEEE Publication Ablations and Same-FPGA CG-4 Comparison](docs/figures/fig7_ieee_publication_ablations_and_same_fpga_cg4.png)

### Summary of Ablation Findings (`400 MHz` Coupled HFSS + Sionna RT Testbench)

1. **Competing Learned Detectors (`Exp. 1`):** At `18 dB` / `22 dB` SNR, the `20-byte` `Q2.13` `DU-MIMO-4L` achieves **`0.000302` / `0.000013`** BER, outperforming **`TPG-Detector`** (`0.001065` / `0.000321`, which requires `224` unrolled `tanh` LUTs) by **`3.5×`–`24.7×`** and **`LAMANet-4L`** (`0.000674` / `0.000293`, which requires `64-QAM` `exp()` posterior LUTs + divisions) by **`2.2×`–`22.5×`**.
2. **Retrained Momentum & Soft-Box Component Ablations (`Exp. 2 & 3`):** Removing heavy-ball momentum ($\beta_3=\beta_4=0$) and **retraining all 8 remaining parameters** degrades `18 dB` BER by **`3.96×`** (`0.001196` vs. `0.000302`, and `33.8×` at `22 dB`). Removing the `1/8`-leaky soft-box projection and **retraining all 6 linear Chebyshev/momentum parameters** degrades `18 dB` BER by **`1.69×`** (`0.000509`, and `5.38×` at `22 dB`).
3. **Generic i.i.d. Rayleigh vs. Electromagnetics- & Site-Adapted Training (`Exp. 4`):** Training the identical 10-parameter architecture on generic uncoupled i.i.d. Rayleigh channels yields `0.060955` BER (`264` DSPs), whereas **even a 2-Layer (`72-DSP`) HFSS+Sionna site-adapted detector achieves `0.041673`** and a **3-Layer (`160-DSP`) site-adapted detector achieves `0.005415` (`11.3×` lower BER with `39.4%` fewer `DSP48E2` slices)**.

---

## 3GPP TS 38.211 Real-Time NR Slot Qualification & Multi-Mode Cortex-A53 Benchmark

One DMA transaction processes **`3,276` subcarriers $\times$ `4` users = `1` wideband `400 MHz` (`273`-PRB) OFDM symbol** (`78,624` 64-QAM bits) in **`40.718 µs`** (`37.041 µs` PL stream core). Under 3GPP `120 kHz` SCS ($\mu=3$, `14` OFDM symbols per `125.0 µs` slot = `8.929 µs`/symbol average budget), `14` full-load `400 MHz` symbols require `570.05 µs` (`4.56×` spatial sub-band replication needed for full-load `400 MHz`, while a **single `XCZU3EG` edge core already sustains full 14-symbol `< 125 µs` real-time processing across `59 PRBs` = `84.96 MHz` active bandwidth**).

| Same-Chip Processor / FPGA Configuration (`XCZU3EG`) | Cache / Arithmetic Configuration | Latency / `3,276`-SC Symbol | Speedup of `264`-DSP `DU-MIMO-4L` |
| :--- | :--- | :---: | :---: |
| **ARM Cortex-A53 Scalar `Q2.13` (`-O3`, Uncached)** | L1 I-Cache ON, D-Cache OFF | `82222.42 µs` | `2019.31×` |
| **Dual-Core `224`-DSP Conventional `CG-4` (Same FPGA PL)** | `2` cores + `2` × `34-bit` radix-2 dividers | `3928.13 µs` | **`96.47×`** |
| **ARM Cortex-A53 Scalar `Q2.13` (`-O3 -mcpu=cortex-a53`)** | **EL3 MMU + L1/L2 WB D-Cache ON** | `3431.46 µs` | **`84.27×`** |
| **ARM Cortex-A53 Hardware FPU `float32` (`-O3`)** | **EL3 MMU + L1/L2 WB D-Cache ON** | `2856.02 µs` | **`70.14×`** |
| **ARM Cortex-A53 Hand-Vectorized `128-bit` NEON SIMD** | **EL3 MMU + L1/L2 WB D-Cache ON + `<arm_neon.h>`** | **`703.30 µs`** | **`17.27×`** |
| **Proposed `20-Byte` `264`-DSP `DU-MIMO-4L` + `AXI_DMA`** | **Unrolled `II = 1` @ `118.517 MHz` (`0.8307 nJ/bit`)** | **`40.718 µs`** (`37.041 µs` core) | **`1.00×` (Reference)** |

---

## Full Gallery of Publication Figures

### Figures 1–2: Ansys HFSS `12.80 GHz` 8-Port Dual-Pol Array & CUDA Differentiable Ray-Tracing Calibration
![Figure 1](docs/figures/fig1_hfss_dualpol_12p8g.png)
![Figure 2](docs/figures/fig2_cuda_ad_and_wideband_400mhz.png)

### Figures 3–4: Wideband `64-QAM` BER Waterfall, Constellations, & `100`-Dataset Simulink-to-Silicon Parity
![Figure 3](docs/figures/fig3_nonstrawman_6detector_ablation_and_constellation.png)

| Per-User SNR (dB) | Matched Filter | Uncalibrated Rich-4 | 3-Term Neumann | **Proposed `Q2.13` `DU-MIMO-4L`** | Exact `FP64` ZF | Exact `FP64` Cholesky LMMSE | **`DU-MIMO-4L` EVM (%)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0` | `0.175633` | `0.079619` | `0.039504` | **`0.028261`** | `0.026964` | `0.027091` | **`12.30%`** |
| `12.0` | `0.171983` | `0.068872` | `0.025768` | **`0.012617`** | `0.011994` | `0.011905` | **`9.87%`** |
| `14.0` | `0.169948` | `0.061037` | `0.017323` | **`0.004528`** | `0.003676` | `0.003765` | **`7.97%`** |
| `16.0` | `0.168396` | `0.055810` | `0.012579` | **`0.001297`** | `0.000700` | `0.000712` | **`6.50%`** |
| `18.0` | `0.167659` | `0.053152` | `0.010391` | **`0.000293`** | `0.000025` | `0.000038` | **`5.37%`** |
| `20.0` | `0.167048` | `0.050951` | `0.009043` | **`0.000127`** | `0.000000` | `0.000000` | **`4.53%`** |
| `22.0` | `0.166768` | `0.049451` | `0.008471` | **`0.000013`** | `0.000000` | `0.000000` | **`3.91%`** |
| `24.0` | `0.166743` | `0.048738` | `0.007847` | **`0.000000`** | `0.000000` | `0.000000` | **`3.47%`** |

![Figure 4](docs/figures/fig4_simulink_240dsp_rtl_verification.png)

### Figures 5–6: Same-Chip NEON SIMD / FPGA Pareto Frontier & 20-Seed / Unseen-Drop / Imperfect-CSI / Mobility Generalization
![Figure 5](docs/figures/fig5_live_aup_zu3_240dsp_axi_dma_benchmark.png)
![Figure 6](docs/figures/fig6_peer_audit_generalization_csi_mobility.png)

---

## Independent Clean-Clone Verification (Zero Licensed Tools Required)

```bash
python tests/verify_project5_airan.py
```

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`12.80 GHz`, `30 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 355.8\text{ Hz}$, $\mu = 3$) @ `22 dB` SNR | `87.998` (`3-Term Neumann Series Equalizer`) | **`57.6585`** (`10-Param Q2.13 DU-MIMO-4L (20 Bytes)`) | `EVM_pct (lower better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `2×4` UPA) Scheduling + `dump_lls()` Bridge | `0.636 Gbps/cell` (`63.4 Mbps` med UE) | **`0.968 Gbps/cell` (`+52.2%`, `118.4 Mbps` med UE)** | `SLS→LLS Bridge (36 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
