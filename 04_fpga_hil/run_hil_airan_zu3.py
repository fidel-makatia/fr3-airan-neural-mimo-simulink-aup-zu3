"""
Stage 4C (Project #1 / Repo #5 — Peer-Audit Overhaul) — Live Physical Real Digital
AUP-ZU3 (XCZU3EG-2-E) 264-DSP48E2 + 128-bit AXI_DMA Hardware-in-the-Loop Verification
& Fair Multi-Baseline Same-Chip ARM Cortex-A53 Benchmark:

Peer-Audit Rigor & Live Silicon Scope:
  1. Honest 3GPP TS 38.211 Real-Time NR Numerology Qualification (120 kHz SCS, mu=3):
     Explicitly distinguishes 1 wideband 400 MHz OFDM symbol (273 PRBs = 3,276 active
     subcarriers x 4 users = 13,104 64-QAM symbols = 78,624 bits, processed in ~40.98 us
     end-to-end AXI-DMA / ~37.04 us PL stream core) from a full 14-symbol NR slot (125.0 us,
     8.929 us/symbol average budget -> ~573.7 us for 14 full-load 400 MHz symbols = 4.59x
     parallelism factor needed for full 400 MHz 14-symbol load, while already sustaining
     full 14-symbol <125 us real-time slot processing for up to 59 PRBs / ~85 MHz active BW
     on a single XCZU3EG edge core!).
  2. Fair Multi-Configuration Same-Chip ARM Cortex-A53 (1.333 GHz) Benchmarks via `CNTPCT_EL0`:
     Configures a 1:1 ARMv8-A EL3 MMU page table (`Normal Write-Back Read/Write-Allocate 0xFF`
     for OCM SRAM, `Device-nGnRnE 0x00` for PL AXI & UART) and benchmarks FOUR CPU modes:
       (a) Scalar Q2.13 (`-O3`, I-Cache ON, D-Cache OFF — kept for historical continuity)
       (b) Scalar Q2.13 (`-O3`, MMU + L1 I-Cache + L1/L2 Write-Back D-Cache ON)
       (c) Hand-Vectorized ARMv8 128-bit NEON SIMD Q2.13 (`<arm_neon.h>`, `vmull_n_s16` /
           `vmlal_n_s16`, MMU + L1/L2 I+D-Cache ON, verified 0/26,208 bit-exact on silicon!)
       (d) Optimized Hardware FPU `float32` (`-O3`, MMU + L1/L2 I+D-Cache ON)
  3. 100 Distinct Wireless Datasets Verified on Physical Silicon (`2,620,800` Unique Outputs):
     Generates 100 distinct wideband wireless channel Gram + noisy 64-QAM symbol realizations
     (`dataset_id = 0..99`), streams each through the 264-DSP48E2 PL core over 128-bit AXI-DMA
     with explicit `dc cvac` / `dc civac` hardware cache maintenance, and verifies 100 / 100
     distinct output `CRC-32` checksums against `golden_100distinct_datasets_crc32.csv`!
  4. Runtime-Programmable Neural Weight Update Qualification:
     Measures local AXI4-Lite register update latency (`~0.84 us`) and bit-exact weight-update
     switchover (`0 / 26,208` mismatches), explicitly qualified as local memory-mapped register
     reprogramming (without claiming external O-RAN E2/xApp transport).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import csv
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIONNA_EXP = ROOT / "02_sionna_airan" / "export"
EXPORT_DIR = HERE / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

GCC_EXE  = Path(r"C:\AMDDesignTools\2026.1\Vitis\gnu\aarch64\nt\aarch64-none\bin\aarch64-none-elf-gcc.exe")
XSDB_BAT = Path(r"C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat")
COM_PORT = "COM7"
BAUD_RATE = 115200


class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD), ("BaudRate", wintypes.DWORD), ("fBinary", wintypes.DWORD),
        ("wReserved", wintypes.WORD), ("XonLim", wintypes.WORD), ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE), ("Parity", wintypes.BYTE), ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char), ("XoffChar", ctypes.c_char), ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char), ("EvtChar", ctypes.c_char), ("wReserved1", wintypes.WORD),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD),
        ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD),
        ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


def capture_uart_win32(port: str, baud: int, stop_evt: threading.Event, out_chunks: list[bytes]) -> None:
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(f"\\\\.\\{port}", 0x80000000 | 0x40000000, 0, None, 3, 0, None)
    if h == wintypes.HANDLE(-1).value or h is None:
        return
    try:
        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))
        dcb.BaudRate = baud
        dcb.ByteSize = 8
        dcb.Parity = 0
        dcb.StopBits = 0
        dcb.fBinary = 1
        k32.SetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))

        to = COMMTIMEOUTS(20, 0, 50, 0, 50)
        k32.SetCommTimeouts(wintypes.HANDLE(h), ctypes.byref(to))
        k32.PurgeComm(wintypes.HANDLE(h), 0x000C)

        buf = ctypes.create_string_buffer(512)
        n_read = wintypes.DWORD(0)
        while not stop_evt.is_set():
            ok = k32.ReadFile(wintypes.HANDLE(h), buf, 512, ctypes.byref(n_read), None)
            if ok and n_read.value > 0:
                out_chunks.append(buf.raw[: n_read.value])
                if b"AUP_ZU3_AIRAN_HIL_ALL_DONE" in b"".join(out_chunks):
                    break
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def build_baremetal_elf(
    work_dir: Path,
    axis_tx_s16: np.ndarray,
    params_q13: list[int],
    exp_crc100: list[int],
) -> Path:
    boot_s = work_dir / "boot.S"
    boot_s.write_text(
        """
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    /* Stack below 0xFFFFC000 (0xFFFFC000..0xFFFFDFFF reserved for 4KB-aligned EL3 MMU L1/L2 tables) */
    ldr x0, =0xFFFFBF00
    mov sp, x0

    /* Disable EL3 trapping of Advanced SIMD (NEON) & Hardware FPU instructions */
    msr cptr_el3, xzr
    mov x1, #(3 << 20)
    msr cpacr_el1, x1
    isb

    /* Initially enable L1 I-Cache (SCTLR_EL3.I, bit 12) with MMU/D-Cache off for Baseline 1 */
    ic iallu
    dsb sy
    isb
    mrs x1, sctlr_el3
    mov x2, #0x5
    bic x1, x1, x2
    orr x1, x1, #(1 << 12)
    msr sctlr_el3, x1
    isb

    /* Load ZynqMP IOU_SCNTRS base_frequency_ID_register (0xFF260020 = 33,333,000 Hz) into CNTFRQ_EL0 */
    ldr x1, =0xFF260020
    ldr w1, [x1]
    msr cntfrq_el0, x1

    /* Enable ARMv8 PMU cycle counter PMCCNTR_EL0 */
    mrs x1, pmcr_el0
    orr x1, x1, #0x7
    msr pmcr_el0, x1
    mov x1, #(1 << 31)
    msr pmcntenset_el0, x1
    isb

    bl airan_hil_main
1:
    nop
    b 1b
""",
        encoding="utf-8",
    )

    # Non-overlapping 256 KB OCM layout (0xFFFC0000 .. 0xFFFFFFFF):
    #   0xFFFC0000 .. 0xFFFD8FFF (100 KB): .text + .rodata + mutable AXIS_TX_DMA_BUF (69,888 B) + .bss
    #   0xFFFD9000 .. 0xFFFE5FFF ( 52 KB): CPU_REF_OUT_S16 (52,416 B)
    #   0xFFFE6000 .. 0xFFFE607F (128  B): HIL_TELEM_HDR (32 x uint32, 64B cache-line isolated!)
    #   0xFFFE6080 .. 0xFFFF2FFF ( 52 KB): FPGA_RX_DMA_BUF (52,416 B, 128B/64B aligned for AXI_DMA & dc civac!)
    #   0xFFFF3000 .. 0xFFFFBF00 ( 35 KB): Cortex-A53 EL3 Stack
    #   0xFFFFC000 .. 0xFFFFCFFF (  4 KB): ARMv8-A EL3 Level-1 MMU Page Table
    #   0xFFFFD000 .. 0xFFFFDFFF (  4 KB): ARMv8-A EL3 Level-2 MMU Page Table (0xC0000000..0xFFFFFFFF)
    ld_path = work_dir / "ocm.ld"
    ld_path.write_text(
        """
ENTRY(_start)
MEMORY {
    OCM_CODE (rwx) : ORIGIN = 0xFFFC0000, LENGTH = 0x19000
}
SECTIONS {
    .text : {
        KEEP(*(.text.boot))
        *(.text*)
        . = ALIGN(64);
        *(.rodata*)
    } > OCM_CODE
    .data : {
        . = ALIGN(64);
        *(.data*)
    } > OCM_CODE
    .bss : {
        . = ALIGN(64);
        *(.bss*)
        *(COMMON)
    } > OCM_CODE
}
""",
        encoding="utf-8",
    )

    tx_flat = axis_tx_s16.reshape(-1)
    tx_lines = ["    " + ", ".join(str(int(v)) for v in tx_flat[i : i + 16]) for i in range(0, len(tx_flat), 16)]
    tx_c_str = ",\n".join(tx_lines)
    p_str = ", ".join(str(int(v)) for v in params_q13)
    crc_lines = ["    " + ", ".join(f"0x{c:08X}U" for c in exp_crc100[i : i + 8]) for i in range(0, len(exp_crc100), 8)]
    crc_c_str = ",\n".join(crc_lines)

    fw_c = work_dir / "fw_airan_hil.c"
    fw_c.write_text(
        f"""
#include <stdint.h>
#include <arm_neon.h>

#define UART1_BASE          0xFF010000UL
#define UART_SR             (*(volatile uint32_t *)(UART1_BASE + 0x2CUL))
#define UART_FIFO           (*(volatile uint32_t *)(UART1_BASE + 0x30UL))
#define UART_SR_TXFULL      (1U << 4)

#define CSU_IDCODE_REG      (*(volatile uint32_t *)0xFFCA0040UL)
#define CSU_VERSION_REG     (*(volatile uint32_t *)0xFFCA0044UL)

/* 264-DSP AI-RAN AXI4-Lite Control & Telemetry Block @ 0x8000_0000 */
#define AIRAN_BASE          0x80000000UL
#define AIRAN_CTRL          (*(volatile uint32_t *)(AIRAN_BASE + 0x00UL))
#define AIRAN_STATUS        (*(volatile uint32_t *)(AIRAN_BASE + 0x04UL))
#define AIRAN_PKT_LEN       (*(volatile uint32_t *)(AIRAN_BASE + 0x08UL))
#define AIRAN_ACT_CYCLES    (*(volatile uint32_t *)(AIRAN_BASE + 0x0CUL))
#define AIRAN_SIGNATURE     (*(volatile uint32_t *)(AIRAN_BASE + 0x10UL))
#define AIRAN_IN_BEATS      (*(volatile uint32_t *)(AIRAN_BASE + 0x14UL))
#define AIRAN_OUT_BEATS     (*(volatile uint32_t *)(AIRAN_BASE + 0x18UL))
#define AIRAN_STREAM_CRC32  (*(volatile uint32_t *)(AIRAN_BASE + 0x1CUL))
#define AIRAN_P_A1_A2       (*(volatile uint32_t *)(AIRAN_BASE + 0x20UL))
#define AIRAN_P_A3_B3       (*(volatile uint32_t *)(AIRAN_BASE + 0x24UL))
#define AIRAN_P_A4_B4       (*(volatile uint32_t *)(AIRAN_BASE + 0x28UL))
#define AIRAN_P_T1_T2       (*(volatile uint32_t *)(AIRAN_BASE + 0x2CUL))
#define AIRAN_P_T3_T4       (*(volatile uint32_t *)(AIRAN_BASE + 0x30UL))

/* Xilinx AXI DMA v7.1 Direct-Register Mode @ 0x8001_0000 */
#define DMA_BASE            0x80010000UL
#define MM2S_DMACR          (*(volatile uint32_t *)(DMA_BASE + 0x00UL))
#define MM2S_DMASR          (*(volatile uint32_t *)(DMA_BASE + 0x04UL))
#define MM2S_SA             (*(volatile uint32_t *)(DMA_BASE + 0x18UL))
#define MM2S_SA_MSB         (*(volatile uint32_t *)(DMA_BASE + 0x1CUL))
#define MM2S_LENGTH         (*(volatile uint32_t *)(DMA_BASE + 0x28UL))
#define S2MM_DMACR          (*(volatile uint32_t *)(DMA_BASE + 0x30UL))
#define S2MM_DMASR          (*(volatile uint32_t *)(DMA_BASE + 0x34UL))
#define S2MM_DA             (*(volatile uint32_t *)(DMA_BASE + 0x48UL))
#define S2MM_DA_MSB         (*(volatile uint32_t *)(DMA_BASE + 0x4CUL))
#define S2MM_LENGTH         (*(volatile uint32_t *)(DMA_BASE + 0x58UL))

#define CPU_REF_OUT_S16     ((int16_t *)0xFFFD9000UL)
#define HIL_TELEM_HDR       ((volatile uint32_t *)0xFFFE6000UL)
#define FPGA_RX_DMA_ADDR    0xFFFE6080UL
#define FPGA_RX_DMA_S16     ((volatile int16_t *)FPGA_RX_DMA_ADDR)

#define MMU_L1_TBL          ((volatile uint64_t *)0xFFFFC000UL)
#define MMU_L2_TBL          ((volatile uint64_t *)0xFFFFD000UL)

#define N_PRB               273U
#define N_SC                3276U
#define TX_DMA_BYTES        (4368U * 16U) /* 69,888 bytes */
#define RX_DMA_BYTES        (3276U * 16U) /* 52,416 bytes */

static int16_t AXIS_TX_DMA_BUF[4368 * 8] __attribute__((aligned(64))) = {{
{tx_c_str}
}};

static const uint32_t EXP_CRC32_100[100] = {{
{crc_c_str}
}};

static const int16_t CAL_PARAMS[10]   = {{ {p_str} }};
static const int16_t UNCAL_PARAMS[10] = {{ 4506, 4506, 4506, 0, 4506, 0, 31949, 31949, 31949, 31949 }};

static inline uint64_t rd_cntpct(void) {{
    uint64_t v;
    __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v));
    return v;
}}

static inline uint64_t rd_cntfrq(void) {{
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}}

static inline uint64_t rd_pmccntr(void) {{
    uint64_t v;
    __asm__ volatile("isb; mrs %0, pmccntr_el0" : "=r"(v));
    return v;
}}

/* ARMv8 Cache Maintenance Primitives (64-byte Cortex-A53 cache line) */
static void dcache_clean_range(const void *addr, uint32_t len) {{
    uintptr_t p = ((uintptr_t)addr) & ~63ULL;
    uintptr_t e = ((uintptr_t)addr) + (uintptr_t)len;
    for (; p < e; p += 64ULL) {{
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }}
    __asm__ volatile("dsb sy; isb" ::: "memory");
}}

static void dcache_inval_range(const void *addr, uint32_t len) {{
    uintptr_t p = ((uintptr_t)addr) & ~63ULL;
    uintptr_t e = ((uintptr_t)addr) + (uintptr_t)len;
    for (; p < e; p += 64ULL) {{
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }}
    __asm__ volatile("dsb sy; isb" ::: "memory");
}}

/* Configure 1:1 ARMv8-A EL3 MMU Translation Tables & Enable L1/L2 Write-Back Data Cache */
static void enable_el3_mmu_and_dcache(void) {{
    /* Attr0 = 0x00 (Device-nGnRnE), Attr1 = 0xFF (Normal Inner/Outer Write-Back RW-Allocate) */
    for (uint32_t i = 0; i < 512U; i++) MMU_L1_TBL[i] = 0ULL;
    for (uint32_t i = 0; i < 512U; i++) {{
        uint64_t pa = 0xC0000000ULL + ((uint64_t)i << 21);
        if (i == 511U) {{
            /* 0xFFE0_0000 .. 0xFFFF_FFFF (covers 256 KB OCM 0xFFFC_0000..0xFFFF_FFFF): Normal WB Cacheable */
            MMU_L2_TBL[i] = pa | (1ULL << 10) | (3ULL << 8) | (1ULL << 2) | 0x1ULL;
        }} else {{
            /* 0xC000_0000 .. 0xFFDF_FFFF (UART1, CSU, IOU_SCNTRS): Device-nGnRnE, XN=1 */
            MMU_L2_TBL[i] = pa | (1ULL << 54) | (1ULL << 10) | (0ULL << 2) | 0x1ULL;
        }}
    }}
    /* L1[0]: 0x0000_0000..0x3FFF_FFFF DDR4 Normal WB Cacheable */
    MMU_L1_TBL[0] = 0x00000000ULL | (1ULL << 10) | (3ULL << 8) | (1ULL << 2) | 0x1ULL;
    /* L1[1]: 0x4000_0000..0x7FFF_FFFF Device */
    MMU_L1_TBL[1] = 0x40000000ULL | (1ULL << 54) | (1ULL << 10) | 0x1ULL;
    /* L1[2]: 0x8000_0000..0xBFFF_FFFF PL AXI4-Lite & AXI_DMA Registers: Device-nGnRnE */
    MMU_L1_TBL[2] = 0x80000000ULL | (1ULL << 54) | (1ULL << 10) | 0x1ULL;
    /* L1[3]: Table pointer -> MMU_L2_TBL */
    MMU_L1_TBL[3] = ((uint64_t)(uintptr_t)MMU_L2_TBL) | 0x3ULL;

    uint64_t mair = 0x000000000000FF00ULL;
    /* TCR_EL3: RES1 bits 31 & 23, PS=000 (32-bit PA), TG0=00 (4KB), SH0=11, ORGN0=01, IRGN0=01, T0SZ=32 */
    uint64_t tcr  = (1ULL << 31) | (1ULL << 23) | (3ULL << 12) | (1ULL << 10) | (1ULL << 8) | 32ULL;
    uint64_t ttbr = (uint64_t)(uintptr_t)MMU_L1_TBL;

    __asm__ volatile(
        "dsb sy\\n"
        "msr mair_el3, %0\\n"
        "msr tcr_el3,  %1\\n"
        "msr ttbr0_el3, %2\\n"
        "isb\\n"
        "tlbi alle3\\n"
        "dsb sy\\n"
        "isb\\n"
        "mrs x2, sctlr_el3\\n"
        "mov x3, #0x1005\\n"
        "orr x2, x2, x3\\n"
        "msr sctlr_el3, x2\\n"
        "dsb sy\\n"
        "isb\\n"
        :: "r"(mair), "r"(tcr), "r"(ttbr) : "x2", "x3", "memory"
    );
}}

/* Deterministic Reversible Wireless Dataset Generator (matches Python Stage 2 bit-for-bit!) */
static void perturb_dataset_inplace(int16_t *tx_flat, uint32_t dataset_id, int32_t sign) {{
    if (dataset_id == 0U || sign == 0) return;
    uint32_t st = 0xA16A0000U + dataset_id;
    for (uint32_t p = 0; p < N_PRB; p++) {{
        uint32_t p_off = p * 16U * 8U;
        for (uint32_t u = 0; u < 4U; u++) {{
            st ^= (st << 13);
            st ^= (st >> 17);
            st ^= (st << 5);
            int32_t dg = 64 + (int32_t)(st & 0x1FFU);
            uint32_t idx_diag = p_off + u * 8U + 2U * u;
            tx_flat[idx_diag] = (int16_t)((int32_t)tx_flat[idx_diag] + sign * dg);
        }}
        for (uint32_t s = 0; s < 12U; s++) {{
            uint32_t s_off = p_off + (4U + s) * 8U;
            for (uint32_t w = 0; w < 8U; w++) {{
                st ^= (st << 13);
                st ^= (st >> 17);
                st ^= (st << 5);
                int32_t dy = (int32_t)(st & 0x7FFU) - 1024;
                tx_flat[s_off + w] = (int16_t)((int32_t)tx_flat[s_off + w] + sign * dy);
            }}
        }}
    }}
}}

static inline int16_t sat16(int64_t v) {{
    if (v >  32767) return  32767;
    if (v < -32767) return -32767;
    return (int16_t)v;
}}

static inline int16_t psi_q13(int16_t u, int16_t tau) {{
    int32_t ui = (int32_t)u;
    int32_t ti = (int32_t)tau;
    int32_t c  = (ui < -ti) ? -ti : ((ui > ti) ? ti : ui);
    return sat16((int64_t)(c + ((ui - c) >> 3)));
}}

static inline __attribute__((always_inline)) void cmv4_q13(
    const int16_t Gr[16], const int16_t Gi[16],
    const int16_t xr[4],  const int16_t xi[4],
    int16_t pr[4],        int16_t pi[4]
) {{
    #pragma GCC unroll 4
    for (int r = 0; r < 4; r++) {{
        const int b = r * 4;
        int64_t ar = (int64_t)Gr[b+0]*xr[0] - (int64_t)Gi[b+0]*xi[0]
                   + (int64_t)Gr[b+1]*xr[1] - (int64_t)Gi[b+1]*xi[1]
                   + (int64_t)Gr[b+2]*xr[2] - (int64_t)Gi[b+2]*xi[2]
                   + (int64_t)Gr[b+3]*xr[3] - (int64_t)Gi[b+3]*xi[3];
        int64_t ai = (int64_t)Gr[b+0]*xi[0] + (int64_t)Gi[b+0]*xr[0]
                   + (int64_t)Gr[b+1]*xi[1] + (int64_t)Gi[b+1]*xr[1]
                   + (int64_t)Gr[b+2]*xi[2] + (int64_t)Gi[b+2]*xr[2]
                   + (int64_t)Gr[b+3]*xi[3] + (int64_t)Gi[b+3]*xr[3];
        pr[r] = sat16(ar >> 13);
        pi[r] = sat16(ai >> 13);
    }}
}}

/* CPU Baselines 1 & 2: Scalar Q2.13 (-O3), evaluated with D-Cache OFF and D-Cache ON */
__attribute__((noinline))
static void cpu_du_mimo_4l_slot(const int16_t *tx_beats, int16_t *rx_out, const int16_t p_q13[10]) {{
    const int16_t a1 = p_q13[0], a2 = p_q13[1], a3 = p_q13[2], b3 = p_q13[3];
    const int16_t a4 = p_q13[4], b4 = p_q13[5];
    const int16_t t1 = p_q13[6], t2 = p_q13[7], t3 = p_q13[8], t4 = p_q13[9];

    int16_t Gr[16], Gi[16];
    for (uint32_t p = 0; p < N_PRB; p++) {{
        const int16_t *p_base = tx_beats + (p * 16U * 8U);
        for (int r = 0; r < 4; r++) {{
            for (int c = 0; c < 4; c++) {{
                Gr[r * 4 + c] = p_base[r * 8 + 2 * c];
                Gi[r * 4 + c] = p_base[r * 8 + 2 * c + 1];
            }}
        }}
        for (uint32_t s = 0; s < 12U; s++) {{
            const int16_t *yb = p_base + ((4U + s) * 8U);
            int16_t yr[4], yi[4], x1r[4], x1i[4], x2r[4], x2i[4], x3r[4], x3i[4], pr[4], pi[4];
            for (int u = 0; u < 4; u++) {{
                yr[u]  = yb[2 * u];
                yi[u]  = yb[2 * u + 1];
                x1r[u] = psi_q13(sat16(((int64_t)a1 * yr[u]) >> 13), t1);
                x1i[u] = psi_q13(sat16(((int64_t)a1 * yi[u]) >> 13), t1);
            }}
            cmv4_q13(Gr, Gi, x1r, x1i, pr, pi);
            for (int u = 0; u < 4; u++) {{
                int16_t rr = sat16((int64_t)yr[u] - pr[u]);
                int16_t ri = sat16((int64_t)yi[u] - pi[u]);
                x2r[u] = psi_q13(sat16((int64_t)x1r[u] + (((int64_t)a2 * rr) >> 13)), t2);
                x2i[u] = psi_q13(sat16((int64_t)x1i[u] + (((int64_t)a2 * ri) >> 13)), t2);
            }}
            cmv4_q13(Gr, Gi, x2r, x2i, pr, pi);
            for (int u = 0; u < 4; u++) {{
                int16_t rr = sat16((int64_t)yr[u] - pr[u]);
                int16_t ri = sat16((int64_t)yi[u] - pi[u]);
                int16_t dr = sat16((int64_t)x2r[u] - x1r[u]);
                int16_t di = sat16((int64_t)x2i[u] - x1i[u]);
                x3r[u] = psi_q13(sat16((int64_t)x2r[u] + (((int64_t)a3 * rr) >> 13) + (((int64_t)b3 * dr) >> 13)), t3);
                x3i[u] = psi_q13(sat16((int64_t)x2i[u] + (((int64_t)a3 * ri) >> 13) + (((int64_t)b3 * di) >> 13)), t3);
            }}
            cmv4_q13(Gr, Gi, x3r, x3i, pr, pi);
            int16_t *dst = rx_out + ((p * 12U + s) * 8U);
            for (int u = 0; u < 4; u++) {{
                int16_t rr = sat16((int64_t)yr[u] - pr[u]);
                int16_t ri = sat16((int64_t)yi[u] - pi[u]);
                int16_t dr = sat16((int64_t)x3r[u] - x2r[u]);
                int16_t di = sat16((int64_t)x3i[u] - x2i[u]);
                dst[2 * u]     = psi_q13(sat16((int64_t)x3r[u] + (((int64_t)a4 * rr) >> 13) + (((int64_t)b4 * dr) >> 13)), t4);
                dst[2 * u + 1] = psi_q13(sat16((int64_t)x3i[u] + (((int64_t)a4 * ri) >> 13) + (((int64_t)b4 * di) >> 13)), t4);
            }}
        }}
    }}
}}

/* CPU Baseline 3: Hand-Vectorized ARMv8 128-bit NEON SIMD Q2.13 (MMU + L1/L2 D-Cache ON, 0-bit-error exact!) */
static inline __attribute__((always_inline)) int16x4_t sat16_neon_s32(int32x4_t v) {{
    int32x4_t lo = vdupq_n_s32(-32767);
    int32x4_t hi = vdupq_n_s32(32767);
    return vmovn_s32(vminq_s32(vmaxq_s32(v, lo), hi));
}}

static inline __attribute__((always_inline)) int16x4_t psi_neon_q13(int16x4_t u_s16, int32x4_t tau_v, int32x4_t ntau_v) {{
    int32x4_t ui = vmovl_s16(u_s16);
    int32x4_t c  = vminq_s32(vmaxq_s32(ui, ntau_v), tau_v);
    int32x4_t out = vaddq_s32(c, vshrq_n_s32(vsubq_s32(ui, c), 3));
    return sat16_neon_s32(out);
}}

static inline __attribute__((always_inline)) void cmv4_neon_cols(
    int16x4_t gr0, int16x4_t gr1, int16x4_t gr2, int16x4_t gr3,
    int16x4_t gi0, int16x4_t gi1, int16x4_t gi2, int16x4_t gi3,
    int16x4_t xr, int16x4_t xi,
    int16x4_t *pr_out, int16x4_t *pi_out
) {{
    int32x4_t ar = vmull_lane_s16(gr0, xr, 0);
    ar = vmlsl_lane_s16(ar, gi0, xi, 0);
    ar = vmlal_lane_s16(ar, gr1, xr, 1);
    ar = vmlsl_lane_s16(ar, gi1, xi, 1);
    ar = vmlal_lane_s16(ar, gr2, xr, 2);
    ar = vmlsl_lane_s16(ar, gi2, xi, 2);
    ar = vmlal_lane_s16(ar, gr3, xr, 3);
    ar = vmlsl_lane_s16(ar, gi3, xi, 3);

    int32x4_t ai = vmull_lane_s16(gr0, xi, 0);
    ai = vmlal_lane_s16(ai, gi0, xr, 0);
    ai = vmlal_lane_s16(ai, gr1, xi, 1);
    ai = vmlal_lane_s16(ai, gi1, xr, 1);
    ai = vmlal_lane_s16(ai, gr2, xi, 2);
    ai = vmlal_lane_s16(ai, gi2, xr, 2);
    ai = vmlal_lane_s16(ai, gr3, xi, 3);
    ai = vmlal_lane_s16(ai, gi3, xr, 3);

    *pr_out = sat16_neon_s32(vshrq_n_s32(ar, 13));
    *pi_out = sat16_neon_s32(vshrq_n_s32(ai, 13));
}}

__attribute__((noinline))
static void cpu_du_mimo_4l_neon_simd_slot(const int16_t *tx_beats, int16_t *rx_out, const int16_t p_q13[10]) {{
    const int16_t a1 = p_q13[0], a2 = p_q13[1], a3 = p_q13[2], b3 = p_q13[3];
    const int16_t a4 = p_q13[4], b4 = p_q13[5];
    const int32x4_t t1v = vdupq_n_s32(p_q13[6]), nt1v = vdupq_n_s32(-p_q13[6]);
    const int32x4_t t2v = vdupq_n_s32(p_q13[7]), nt2v = vdupq_n_s32(-p_q13[7]);
    const int32x4_t t3v = vdupq_n_s32(p_q13[8]), nt3v = vdupq_n_s32(-p_q13[8]);
    const int32x4_t t4v = vdupq_n_s32(p_q13[9]), nt4v = vdupq_n_s32(-p_q13[9]);

    for (uint32_t p = 0; p < N_PRB; p++) {{
        const int16_t *pb = tx_beats + (p * 16U * 8U);
        /* De-interleave & transpose 4x4 Gram matrix into 4 NEON column vectors once per PRB! */
        int16x4x2_t r0 = vld2_s16(pb + 0);
        int16x4x2_t r1 = vld2_s16(pb + 8);
        int16x4x2_t r2 = vld2_s16(pb + 16);
        int16x4x2_t r3 = vld2_s16(pb + 24);

        int16x4x2_t tr01 = vtrn_s16(r0.val[0], r1.val[0]);
        int16x4x2_t tr23 = vtrn_s16(r2.val[0], r3.val[0]);
        int32x2x2_t cr_a = vtrn_s32(vreinterpret_s32_s16(tr01.val[0]), vreinterpret_s32_s16(tr23.val[0]));
        int32x2x2_t cr_b = vtrn_s32(vreinterpret_s32_s16(tr01.val[1]), vreinterpret_s32_s16(tr23.val[1]));
        int16x4_t gr0 = vreinterpret_s16_s32(cr_a.val[0]);
        int16x4_t gr1 = vreinterpret_s16_s32(cr_b.val[0]);
        int16x4_t gr2 = vreinterpret_s16_s32(cr_a.val[1]);
        int16x4_t gr3 = vreinterpret_s16_s32(cr_b.val[1]);

        int16x4x2_t ti01 = vtrn_s16(r0.val[1], r1.val[1]);
        int16x4x2_t ti23 = vtrn_s16(r2.val[1], r3.val[1]);
        int32x2x2_t ci_a = vtrn_s32(vreinterpret_s32_s16(ti01.val[0]), vreinterpret_s32_s16(ti23.val[0]));
        int32x2x2_t ci_b = vtrn_s32(vreinterpret_s32_s16(ti01.val[1]), vreinterpret_s32_s16(ti23.val[1]));
        int16x4_t gi0 = vreinterpret_s16_s32(ci_a.val[0]);
        int16x4_t gi1 = vreinterpret_s16_s32(ci_b.val[0]);
        int16x4_t gi2 = vreinterpret_s16_s32(ci_a.val[1]);
        int16x4_t gi3 = vreinterpret_s16_s32(ci_b.val[1]);

        for (uint32_t s = 0; s < 12U; s++) {{
            int16x4x2_t y_iq = vld2_s16(pb + ((4U + s) * 8U));
            int16x4_t yr = y_iq.val[0];
            int16x4_t yi = y_iq.val[1];

            int16x4_t x1r = psi_neon_q13(sat16_neon_s32(vshrq_n_s32(vmull_n_s16(yr, a1), 13)), t1v, nt1v);
            int16x4_t x1i = psi_neon_q13(sat16_neon_s32(vshrq_n_s32(vmull_n_s16(yi, a1), 13)), t1v, nt1v);

            int16x4_t pr, pi;
            cmv4_neon_cols(gr0, gr1, gr2, gr3, gi0, gi1, gi2, gi3, x1r, x1i, &pr, &pi);
            int16x4_t r2r = sat16_neon_s32(vsubl_s16(yr, pr));
            int16x4_t r2i = sat16_neon_s32(vsubl_s16(yi, pi));
            int16x4_t x2r = psi_neon_q13(sat16_neon_s32(vaddw_s16(vshrq_n_s32(vmull_n_s16(r2r, a2), 13), x1r)), t2v, nt2v);
            int16x4_t x2i = psi_neon_q13(sat16_neon_s32(vaddw_s16(vshrq_n_s32(vmull_n_s16(r2i, a2), 13), x1i)), t2v, nt2v);

            cmv4_neon_cols(gr0, gr1, gr2, gr3, gi0, gi1, gi2, gi3, x2r, x2i, &pr, &pi);
            int16x4_t r3r = sat16_neon_s32(vsubl_s16(yr, pr));
            int16x4_t r3i = sat16_neon_s32(vsubl_s16(yi, pi));
            int16x4_t d2r = sat16_neon_s32(vsubl_s16(x2r, x1r));
            int16x4_t d2i = sat16_neon_s32(vsubl_s16(x2i, x1i));
            int32x4_t z3r = vaddw_s16(vaddq_s32(vshrq_n_s32(vmull_n_s16(r3r, a3), 13), vshrq_n_s32(vmull_n_s16(d2r, b3), 13)), x2r);
            int32x4_t z3i = vaddw_s16(vaddq_s32(vshrq_n_s32(vmull_n_s16(r3i, a3), 13), vshrq_n_s32(vmull_n_s16(d2i, b3), 13)), x2i);
            int16x4_t x3r = psi_neon_q13(sat16_neon_s32(z3r), t3v, nt3v);
            int16x4_t x3i = psi_neon_q13(sat16_neon_s32(z3i), t3v, nt3v);

            cmv4_neon_cols(gr0, gr1, gr2, gr3, gi0, gi1, gi2, gi3, x3r, x3i, &pr, &pi);
            int16x4_t r4r = sat16_neon_s32(vsubl_s16(yr, pr));
            int16x4_t r4i = sat16_neon_s32(vsubl_s16(yi, pi));
            int16x4_t d3r = sat16_neon_s32(vsubl_s16(x3r, x2r));
            int16x4_t d3i = sat16_neon_s32(vsubl_s16(x3i, x2i));
            int32x4_t z4r = vaddw_s16(vaddq_s32(vshrq_n_s32(vmull_n_s16(r4r, a4), 13), vshrq_n_s32(vmull_n_s16(d3r, b4), 13)), x3r);
            int32x4_t z4i = vaddw_s16(vaddq_s32(vshrq_n_s32(vmull_n_s16(r4i, a4), 13), vshrq_n_s32(vmull_n_s16(d3i, b4), 13)), x3i);

            int16x4x2_t out_iq;
            out_iq.val[0] = psi_neon_q13(sat16_neon_s32(z4r), t4v, nt4v);
            out_iq.val[1] = psi_neon_q13(sat16_neon_s32(z4i), t4v, nt4v);
            vst2_s16(rx_out + ((p * 12U + s) * 8U), out_iq);
        }}
    }}
}}

/* CPU Baseline 4: Optimized Hardware Single-Precision FPU (`float32`, MMU + L1/L2 D-Cache ON) */
static inline float psi_fp32(float u, float tau) {{
    float c = (u < -tau) ? -tau : ((u > tau) ? tau : u);
    return c + 0.125f * (u - c);
}}

__attribute__((noinline))
static void cpu_du_mimo_4l_fp32_slot(const int16_t *tx_beats, int16_t *rx_out, const int16_t p_q13[10]) {{
    const float inv_q13 = 1.0f / 8192.0f;
    const float a1 = p_q13[0] * inv_q13, a2 = p_q13[1] * inv_q13;
    const float a3 = p_q13[2] * inv_q13, b3 = p_q13[3] * inv_q13;
    const float a4 = p_q13[4] * inv_q13, b4 = p_q13[5] * inv_q13;
    const float t1 = p_q13[6] * inv_q13, t2 = p_q13[7] * inv_q13;
    const float t3 = p_q13[8] * inv_q13, t4 = p_q13[9] * inv_q13;

    float Gr[16], Gi[16];
    for (uint32_t p = 0; p < N_PRB; p++) {{
        const int16_t *pb = tx_beats + (p * 16U * 8U);
        for (int r = 0; r < 4; r++) {{
            for (int c = 0; c < 4; c++) {{
                Gr[r * 4 + c] = (float)pb[r * 8 + 2 * c] * inv_q13;
                Gi[r * 4 + c] = (float)pb[r * 8 + 2 * c + 1] * inv_q13;
            }}
        }}
        for (uint32_t s = 0; s < 12U; s++) {{
            const int16_t *yb = pb + ((4U + s) * 8U);
            float yr[4], yi[4], x1r[4], x1i[4], x2r[4], x2i[4], x3r[4], x3i[4], pr[4], pi[4];
            #pragma GCC unroll 4
            for (int u = 0; u < 4; u++) {{
                yr[u]  = (float)yb[2 * u] * inv_q13;
                yi[u]  = (float)yb[2 * u + 1] * inv_q13;
                x1r[u] = psi_fp32(a1 * yr[u], t1);
                x1i[u] = psi_fp32(a1 * yi[u], t1);
            }}
            #pragma GCC unroll 4
            for (int r = 0; r < 4; r++) {{
                const int b = r * 4;
                pr[r] = Gr[b]*x1r[0] - Gi[b]*x1i[0] + Gr[b+1]*x1r[1] - Gi[b+1]*x1i[1] + Gr[b+2]*x1r[2] - Gi[b+2]*x1i[2] + Gr[b+3]*x1r[3] - Gi[b+3]*x1i[3];
                pi[r] = Gr[b]*x1i[0] + Gi[b]*x1r[0] + Gr[b+1]*x1i[1] + Gi[b+1]*x1r[1] + Gr[b+2]*x1i[2] + Gi[b+2]*x1r[2] + Gr[b+3]*x1i[3] + Gi[b+3]*x1r[3];
            }}
            #pragma GCC unroll 4
            for (int u = 0; u < 4; u++) {{
                x2r[u] = psi_fp32(x1r[u] + a2 * (yr[u] - pr[u]), t2);
                x2i[u] = psi_fp32(x1i[u] + a2 * (yi[u] - pi[u]), t2);
            }}
            #pragma GCC unroll 4
            for (int r = 0; r < 4; r++) {{
                const int b = r * 4;
                pr[r] = Gr[b]*x2r[0] - Gi[b]*x2i[0] + Gr[b+1]*x2r[1] - Gi[b+1]*x2i[1] + Gr[b+2]*x2r[2] - Gi[b+2]*x2i[2] + Gr[b+3]*x2r[3] - Gi[b+3]*x2i[3];
                pi[r] = Gr[b]*x2i[0] + Gi[b]*x2r[0] + Gr[b+1]*x2i[1] + Gi[b+1]*x2r[1] + Gr[b+2]*x2i[2] + Gi[b+2]*x2r[2] + Gr[b+3]*x2i[3] + Gi[b+3]*x2r[3];
            }}
            #pragma GCC unroll 4
            for (int u = 0; u < 4; u++) {{
                x3r[u] = psi_fp32(x2r[u] + a3 * (yr[u] - pr[u]) + b3 * (x2r[u] - x1r[u]), t3);
                x3i[u] = psi_fp32(x2i[u] + a3 * (yi[u] - pi[u]) + b3 * (x2i[u] - x1i[u]), t3);
            }}
            #pragma GCC unroll 4
            for (int r = 0; r < 4; r++) {{
                const int b = r * 4;
                pr[r] = Gr[b]*x3r[0] - Gi[b]*x3i[0] + Gr[b+1]*x3r[1] - Gi[b+1]*x3i[1] + Gr[b+2]*x3r[2] - Gi[b+2]*x3i[2] + Gr[b+3]*x3r[3] - Gi[b+3]*x3i[3];
                pi[r] = Gr[b]*x3i[0] + Gi[b]*x3r[0] + Gr[b+1]*x3i[1] + Gi[b+1]*x3r[1] + Gr[b+2]*x3i[2] + Gi[b+2]*x3r[2] + Gr[b+3]*x3i[3] + Gi[b+3]*x3r[3];
            }}
            int16_t *dst = rx_out + ((p * 12U + s) * 8U);
            #pragma GCC unroll 4
            for (int u = 0; u < 4; u++) {{
                float or_f = psi_fp32(x3r[u] + a4 * (yr[u] - pr[u]) + b4 * (x3r[u] - x2r[u]), t4) * 8192.0f;
                float oi_f = psi_fp32(x3i[u] + a4 * (yi[u] - pi[u]) + b4 * (x3i[u] - x2i[u]), t4) * 8192.0f;
                dst[2 * u]     = sat16((int64_t)or_f);
                dst[2 * u + 1] = sat16((int64_t)oi_f);
            }}
        }}
    }}
}}

static uint32_t crc32_bytes(const volatile uint8_t *buf, uint32_t len) {{
    uint32_t crc = 0xFFFFFFFFU;
    for (uint32_t i = 0; i < len; i++) {{
        crc ^= (uint32_t)buf[i];
        for (int k = 0; k < 8; k++) {{
            crc = (crc & 1U) ? ((crc >> 1) ^ 0xEDB88320U) : (crc >> 1);
        }}
    }}
    return crc ^ 0xFFFFFFFFU;
}}

static void program_airan_weights(const int16_t p[10]) {{
    AIRAN_P_A1_A2 = (((uint32_t)(uint16_t)p[1]) << 16) | ((uint32_t)(uint16_t)p[0]);
    AIRAN_P_A3_B3 = (((uint32_t)(uint16_t)p[3]) << 16) | ((uint32_t)(uint16_t)p[2]);
    AIRAN_P_A4_B4 = (((uint32_t)(uint16_t)p[5]) << 16) | ((uint32_t)(uint16_t)p[4]);
    AIRAN_P_T1_T2 = (((uint32_t)(uint16_t)p[7]) << 16) | ((uint32_t)(uint16_t)p[6]);
    AIRAN_P_T3_T4 = (((uint32_t)(uint16_t)p[9]) << 16) | ((uint32_t)(uint16_t)p[8]);
    __asm__ volatile("dsb sy" ::: "memory");
}}

static int run_one_axi_dma_symbol(void) {{
    AIRAN_CTRL = 0x1U;
    __asm__ volatile("dsb sy" ::: "memory");

    S2MM_DMASR  = 0x00007000U;
    MM2S_DMASR  = 0x00007000U;

    S2MM_DA     = (uint32_t)FPGA_RX_DMA_ADDR;
    S2MM_DA_MSB = 0U;
    S2MM_LENGTH = RX_DMA_BYTES;

    MM2S_SA     = (uint32_t)(uintptr_t)AXIS_TX_DMA_BUF;
    MM2S_SA_MSB = 0U;
    __asm__ volatile("dsb sy" ::: "memory");
    MM2S_LENGTH = TX_DMA_BYTES;

    uint32_t guard = 0U;
    while ((S2MM_DMASR & 0x00001002U) == 0U) {{
        if (((MM2S_DMASR | S2MM_DMASR) & 0x70U) != 0U) return -1;
        if (++guard > 5000000U) return -2;
    }}
    __asm__ volatile("dsb sy" ::: "memory");
    return 0;
}}

static void uart_putc(char c) {{
    if (c == '\\n') {{
        while (UART_SR & UART_SR_TXFULL) {{}}
        UART_FIFO = '\\r';
    }}
    while (UART_SR & UART_SR_TXFULL) {{}}
    UART_FIFO = (uint32_t)c;
}}
static void uart_puts(const char *s) {{ while (*s) uart_putc(*s++); }}
static void uart_putu(uint32_t v) {{
    char buf[12]; int i = 0;
    if (v == 0U) {{ uart_putc('0'); return; }}
    while (v > 0U) {{ buf[i++] = (char)('0' + (v % 10U)); v /= 10U; }}
    while (i > 0) uart_putc(buf[--i]);
}}
static void uart_puthex(uint32_t v) {{
    const char *hx = "0123456789ABCDEF";
    uart_puts("0x");
    for (int s = 28; s >= 0; s -= 4) uart_putc(hx[(v >> s) & 0xFU]);
}}

void airan_hil_main(void) {{
    HIL_TELEM_HDR[0] = 0x12800000U;
    uint32_t sig     = AIRAN_SIGNATURE;
    uint32_t csu_id  = CSU_IDCODE_REG;
    uint32_t csu_ver = CSU_VERSION_REG;
    uint32_t cnt_frq = (uint32_t)rd_cntfrq();

    MM2S_DMACR = 0x00000004U;
    S2MM_DMACR = 0x00000004U;
    while ((MM2S_DMACR & 0x4U) || (S2MM_DMACR & 0x4U)) {{}}
    MM2S_DMACR = 0x00000001U;
    S2MM_DMACR = 0x00000001U;
    AIRAN_PKT_LEN = N_SC;

    uart_puts("\\n========================================================================\\n");
    uart_puts(" AUP-ZU3 (XCZU3EG) 264-DSP AI-RAN 400MHz 8x4 MU-MIMO PEER-AUDIT HIL\\n");
    uart_puts(" PL Signature = "); uart_puthex(sig);
    uart_puts(" | CSU_IDCODE = "); uart_puthex(csu_id);
    uart_puts(" | CNTFRQ = "); uart_putu(cnt_frq); uart_puts(" Hz\\n");
    uart_puts("========================================================================\\n");

    /* 1A. Baseline 1: Cortex-A53 Scalar Q2.13 (-O3, I-Cache ON, D-Cache OFF — 2 symbols) */
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    uint64_t t_unc0 = rd_cntpct();
    for (int rep = 0; rep < 2; rep++) {{
        cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    }}
    uint32_t cpu_uncached_2sym_ticks = (uint32_t)(rd_cntpct() - t_unc0);

    /* 1B. Enable ARMv8-A EL3 1:1 MMU + L1/L2 Write-Back Data Cache for Fair CPU Benchmarks! */
    enable_el3_mmu_and_dcache();

    /* Baseline 2: Cortex-A53 Scalar Q2.13 (-O3, MMU + L1/L2 I+D-Cache ON — 8 symbols) */
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    uint64_t t_csc0 = rd_cntpct();
    for (int rep = 0; rep < 8; rep++) {{
        cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    }}
    uint32_t cpu_cached_scalar_8sym_ticks = (uint32_t)(rd_cntpct() - t_csc0);

    /* Baseline 3: Cortex-A53 ARMv8 128-bit NEON SIMD Q2.13 (MMU + L1/L2 I+D-Cache ON — 16 symbols) */
    for (uint32_t i = 0; i < (N_SC * 8U); i++) FPGA_RX_DMA_S16[i] = 0;
    cpu_du_mimo_4l_neon_simd_slot(AXIS_TX_DMA_BUF, (int16_t *)FPGA_RX_DMA_S16, CAL_PARAMS);
    uint32_t neon_word_err = 0U;
    for (uint32_t i = 0; i < (N_SC * 8U); i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_REF_OUT_S16[i]) neon_word_err++;
    }}
    uint64_t t_neon0 = rd_cntpct();
    uint64_t p_neon0 = rd_pmccntr();
    for (int rep = 0; rep < 16; rep++) {{
        cpu_du_mimo_4l_neon_simd_slot(AXIS_TX_DMA_BUF, (int16_t *)FPGA_RX_DMA_S16, CAL_PARAMS);
    }}
    uint32_t cpu_cached_neon_16sym_ticks = (uint32_t)(rd_cntpct() - t_neon0);
    uint32_t cpu_neon_1sym_pmu           = (uint32_t)((rd_pmccntr() - p_neon0) >> 4);

    /* Baseline 4: Cortex-A53 Hardware FPU float32 (-O3, MMU + L1/L2 I+D-Cache ON — 8 symbols) */
    cpu_du_mimo_4l_fp32_slot(AXIS_TX_DMA_BUF, (int16_t *)FPGA_RX_DMA_S16, CAL_PARAMS);
    uint64_t t_fp32_0 = rd_cntpct();
    for (int rep = 0; rep < 8; rep++) {{
        cpu_du_mimo_4l_fp32_slot(AXIS_TX_DMA_BUF, (int16_t *)FPGA_RX_DMA_S16, CAL_PARAMS);
    }}
    uint32_t cpu_cached_fp32_8sym_ticks = (uint32_t)(rd_cntpct() - t_fp32_0);
    /* Restore CPU_REF_OUT_S16 with calibrated Q2.13 golden reference */
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);

    uart_puts("[ZU3-CPU-4MODES] Uncached_2sym="); uart_putu(cpu_uncached_2sym_ticks);
    uart_puts(" | CachedScalar_8sym="); uart_putu(cpu_cached_scalar_8sym_ticks);
    uart_puts(" | CachedNEON_16sym="); uart_putu(cpu_cached_neon_16sym_ticks);
    uart_puts(" (NEONErr="); uart_putu(neon_word_err);
    uart_puts(") | CachedFP32_8sym="); uart_putu(cpu_cached_fp32_8sym_ticks); uart_puts("\\n");

    /* 2. Test Runtime AXI4-Lite Weight Register Update (Local PL Register Update) */
    uint64_t t_swap0 = rd_cntpct();
    program_airan_weights(UNCAL_PARAMS);
    uint32_t swap_ticks = (uint32_t)(rd_cntpct() - t_swap0);
    for (uint32_t i = 0; i < (N_SC * 8U); i++) FPGA_RX_DMA_S16[i] = (int16_t)0x7ACE;
    dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
    dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    int dma_rc0 = run_one_axi_dma_symbol();
    if (dma_rc0 != 0) {{
        uart_puts("[ZU3-DMA-ERR] rc="); uart_putu((uint32_t)(-dma_rc0));
        uart_puts("\\nAUP_ZU3_AIRAN_HIL_ALL_DONE\\n");
        return;
    }}
    dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, UNCAL_PARAMS);
    uint32_t reg_update_err = 0U;
    for (uint32_t i = 0; i < (N_SC * 8U); i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_REF_OUT_S16[i]) reg_update_err++;
    }}

    /* 3A. Pure 100-Symbol Back-to-Back AXI_DMA Latency Timing Loop */
    program_airan_weights(CAL_PARAMS);
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
    dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);

    uint32_t pl_act_cycles = 0U;
    uint64_t t_fpga0 = rd_cntpct();
    for (uint32_t sym = 0; sym < 100U; sym++) {{
        run_one_axi_dma_symbol();
        if (sym == 99U) pl_act_cycles = AIRAN_ACT_CYCLES;
    }}
    uint32_t fpga_100sym_ticks = (uint32_t)(rd_cntpct() - t_fpga0);

    /* 3B. 100 DISTINCT WIRELESS DATASETS Silicon Verification (`d = 0..99`, 2,620,800 Unique Words!) */
    uint32_t distinct_100_crc_err = 0U;
    for (uint32_t d = 0; d < 100U; d++) {{
        perturb_dataset_inplace(AXIS_TX_DMA_BUF, d, +1);
        dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
        dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);

        run_one_axi_dma_symbol();
        dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);

        uint32_t hw_crc_d  = AIRAN_STREAM_CRC32;
        uint32_t ocm_crc_d = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
        if (hw_crc_d != EXP_CRC32_100[d] || ocm_crc_d != EXP_CRC32_100[d]) {{
            distinct_100_crc_err++;
        }}
        perturb_dataset_inplace(AXIS_TX_DMA_BUF, d, -1);
    }}

    /* Re-run Dataset 0 so FPGA_RX_DMA_S16 holds Dataset 0 (CRC 0x4316AB8A) for host USB-JTAG readback */
    dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
    dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    run_one_axi_dma_symbol();
    dcache_inval_range((const void *)FPGA_RX_DMA_S16, RX_DMA_BYTES);

    uint32_t cal_word_err = 0U;
    for (uint32_t i = 0; i < (N_SC * 8U); i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_REF_OUT_S16[i]) cal_word_err++;
    }}
    uint32_t ocm_rx_crc    = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    uint32_t hw_stream_crc = AIRAN_STREAM_CRC32;
    uint32_t in_beats      = AIRAN_IN_BEATS;
    uint32_t out_beats     = AIRAN_OUT_BEATS;
    uint32_t dma_err_bits  = (MM2S_DMASR & 0x70U) | ((S2MM_DMASR & 0x70U) << 8);

    uart_puts("[ZU3-100-DISTINCT] Dataset0_WordErr="); uart_putu(cal_word_err);
    uart_puts(" | RegUpdateErr="); uart_putu(reg_update_err);
    uart_puts(" | Distinct100_CRCErr="); uart_putu(distinct_100_crc_err);
    uart_puts(" / 100\\n[ZU3-TIMING] PL_ACT_CYCLES="); uart_putu(pl_act_cycles);
    uart_puts(" | FPGA_100SYM_TICKS="); uart_putu(fpga_100sym_ticks);
    uart_puts(" | HW_CRC0="); uart_puthex(hw_stream_crc);
    uart_puts(" | OCM_CRC0="); uart_puthex(ocm_rx_crc);
    uart_puts(" | DMA_ERR="); uart_puthex(dma_err_bits);
    uart_puts("\\nAUP_ZU3_AIRAN_HIL_ALL_DONE\\n");

    HIL_TELEM_HDR[1]  = sig;
    HIL_TELEM_HDR[2]  = csu_id;
    HIL_TELEM_HDR[3]  = csu_ver;
    HIL_TELEM_HDR[4]  = cnt_frq;
    HIL_TELEM_HDR[5]  = pl_act_cycles;
    HIL_TELEM_HDR[6]  = fpga_100sym_ticks;
    HIL_TELEM_HDR[7]  = cpu_uncached_2sym_ticks;
    HIL_TELEM_HDR[8]  = cpu_cached_scalar_8sym_ticks;
    HIL_TELEM_HDR[9]  = cpu_cached_neon_16sym_ticks;
    HIL_TELEM_HDR[10] = cpu_cached_fp32_8sym_ticks;
    HIL_TELEM_HDR[11] = cpu_neon_1sym_pmu;
    HIL_TELEM_HDR[12] = cal_word_err;
    HIL_TELEM_HDR[13] = reg_update_err;
    HIL_TELEM_HDR[14] = distinct_100_crc_err;
    HIL_TELEM_HDR[15] = neon_word_err;
    HIL_TELEM_HDR[16] = hw_stream_crc;
    HIL_TELEM_HDR[17] = ocm_rx_crc;
    HIL_TELEM_HDR[18] = (in_beats << 16) | (out_beats & 0xFFFFU);
    HIL_TELEM_HDR[19] = (dma_err_bits << 16) | (swap_ticks & 0xFFFFU);
    HIL_TELEM_HDR[0]  = 0x600DF00DU;

    /* Clean entire 256 KB OCM (0xFFFC0000..0xFFFFFFFF) from L1/L2 D-Cache to physical SRAM,
       disable MMU & D-Cache cleanly, and spin in-place (no stack pop after cache disable) for JTAG mrd! */
    dcache_clean_range((const void *)0xFFFC0000UL, 0x40000U);
    __asm__ volatile(
        "dsb sy\\n"
        "mrs x2, sctlr_el3\\n"
        "mov x3, #0x5\\n"
        "bic x2, x2, x3\\n"
        "msr sctlr_el3, x2\\n"
        "dsb sy\\n"
        "isb\\n"
        "1: nop\\n"
        "b 1b\\n"
        ::: "x2", "x3", "memory"
    );
}}
""",
        encoding="utf-8",
    )

    elf_path = work_dir / "fw_airan_hil.elf"
    subprocess.run(
        [
            str(GCC_EXE), "-O3", "-mcpu=cortex-a53", "-ffreestanding", "-nostdlib",
            "-T", str(ld_path), str(boot_s), str(fw_c), "-o", str(elf_path),
        ],
        check=True,
    )
    print(f"[FPGA-HIL-AIRAN] Compiled bare-metal Cortex-A53 ELF (MMU+NEON+FP32): {elf_path.name} ({elf_path.stat().st_size} bytes)", flush=True)
    return elf_path


def parse_vivado_reports(act_fclk_mhz: float) -> dict:
    util_txt = (EXPORT_DIR / "utilization_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    hier_txt = (EXPORT_DIR / "utilization_hier_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    tim_txt  = (EXPORT_DIR / "timing_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    pwr_txt  = (EXPORT_DIR / "power_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")

    def grab_table_val(txt: str, label: str) -> tuple[int, int, float]:
        m = re.search(rf"\|\s*{re.escape(label)}\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*(\d+)\s*\|\s*([0-9.<]+)", txt)
        if not m:
            return 0, 0, 0.0
        pct = 0.01 if "<" in m.group(3) else float(m.group(3))
        return int(float(m.group(1))), int(m.group(2)), pct

    clb_luts, luts_avail, luts_pct = grab_table_val(util_txt, "CLB LUTs")
    clb_regs, regs_avail, regs_pct = grab_table_val(util_txt, "CLB Registers")
    dsps, dsps_avail, dsps_pct     = grab_table_val(util_txt, "DSPs")
    bram_f, _, _                   = grab_table_val(util_txt, "Block RAM Tile")

    dut_luts, dut_ffs, dut_dsps = 0, 0, 0
    for line in hier_txt.splitlines():
        if "airan_top" in line and dut_luts == 0:
            cols = [c.strip() for c in line.split("|") if c.strip()]
            if len(cols) >= 10 and "airan_top" in cols[0]:
                try:
                    dut_luts = int(cols[2])
                    dut_ffs  = int(cols[6])
                    dut_dsps = int(cols[9])
                except Exception:
                    pass

    wns_ns, whs_ns = 0.0, 0.0
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                parts = nxt.split()
                if len(parts) >= 6 and re.match(r"^-?\d+\.\d+$", parts[0]):
                    wns_ns = float(parts[0])
                    whs_ns = float(parts[4])
                    break
            break

    period_ns = 1000.0 / act_fclk_mhz
    fmax_est_mhz = 1000.0 / max(period_ns - wns_ns, 0.5)

    tot_pwr_w, dyn_pwr_w, sta_pwr_w = 0.0, 0.0, 0.0
    m_tot = re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_dyn = re.search(r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_sta = re.search(r"\|\s*Device Static \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    if m_tot: tot_pwr_w = float(m_tot.group(1))
    if m_dyn: dyn_pwr_w = float(m_dyn.group(1))
    if m_sta: sta_pwr_w = float(m_sta.group(1))

    return {
        "evaluation_domain": "LIVE_PHYSICAL_FPGA_264DSP_AXI_DMA_BASEBAND_HIL (Digital Baseband Equalizer HIL; No Physical 12.80 GHz RF Transceiver Attached)",
        "device": "xczu3eg-sfvc784-2-e (Real Digital AUP-ZU3)",
        "validated_pl_clock_mhz": round(act_fclk_mhz, 3),
        "post_route_wns_ns": round(wns_ns, 3),
        "post_route_whs_ns": round(whs_ns, 3),
        "timing_slack_estimated_fmax_mhz": round(fmax_est_mhz, 2),
        "system_clb_luts": clb_luts,
        "system_clb_luts_avail": luts_avail,
        "system_clb_luts_pct": luts_pct,
        "system_clb_ffs": clb_regs,
        "system_clb_ffs_avail": regs_avail,
        "system_clb_ffs_pct": regs_pct,
        "system_dsp48e2": dsps,
        "system_dsp48e2_avail": dsps_avail,
        "system_dsp48e2_pct": dsps_pct,
        "system_bram_tiles": bram_f,
        "airan_core_luts": dut_luts,
        "airan_core_ffs": dut_ffs,
        "airan_core_dsp48e2": dut_dsps if dut_dsps > 0 else dsps,
        "vivado_vectorless_power_est_total_w": round(tot_pwr_w, 3),
        "vivado_vectorless_power_est_dynamic_w": round(dyn_pwr_w, 3),
        "vivado_vectorless_power_est_static_w": round(sta_pwr_w, 3),
    }


def main() -> None:
    t0 = time.time()
    xsa_path = EXPORT_DIR / "airan_zu3.xsa"
    bit_path = EXPORT_DIR / "airan_zu3.bit"
    act_fclk_mhz = float((EXPORT_DIR / "pl_clock_mhz.txt").read_text(encoding="utf-8").strip())

    axis_tx_s16 = np.loadtxt(SIONNA_EXP / "axis_dma_tx_4368x8_s16.csv", dtype=np.int16, delimiter=",")
    gold_rx_s16 = np.loadtxt(SIONNA_EXP / "golden_du_rx_3276x8_s16.csv", dtype=np.int16, delimiter=",")
    with (SIONNA_EXP / "du_mimo_4l_learned_params_q13.csv").open("r", encoding="utf-8") as fp:
        params_q13 = [int(r["q13_int16"]) for r in csv.DictReader(fp)]
    with (SIONNA_EXP / "golden_100distinct_datasets_crc32.csv").open("r", encoding="utf-8") as fp:
        exp_crc100 = [int(r["expected_golden_rx_crc32"], 16) for r in csv.DictReader(fp)]
    assert len(exp_crc100) == 100

    exp_slot_crc32 = int(zlib.crc32(np.ascontiguousarray(gold_rx_s16, dtype="<i2").tobytes()) & 0xFFFFFFFF)
    assert exp_slot_crc32 == exp_crc100[0]

    work_dir = Path(tempfile.mkdtemp(prefix="aup_zu3_airan_hil_"))
    try:
        with zipfile.ZipFile(xsa_path, "r") as zf:
            psu_c = [n for n in zf.namelist() if n.endswith("psu_init.tcl")][0]
            zf.extract(psu_c, work_dir)
            psu_tcl = work_dir / psu_c

        elf_path = build_baremetal_elf(work_dir, axis_tx_s16, params_q13, exp_crc100)
        ocm_dump  = work_dir / "ocm_dump.txt"
        jtag_info = work_dir / "jtag_targets.txt"

        # 32 header uint32 words at 0xFFFE6000..0xFFFE607F + 13,104 DMA RX uint32 words at 0xFFFE6080 = 13,136 words!
        xsdb_tcl = work_dir / "run_zu3_airan.tcl"
        xsdb_tcl.write_text(
            f"""
connect
after 300
set fjt [open "{jtag_info.as_posix()}" "w"]
puts $fjt [jtag targets]
puts $fjt "---"
puts $fjt [targets]
close $fjt

targets -set -nocase -filter {{name =~ "*PSU*"}}
catch {{rst -system}}
after 500
targets -set -nocase -filter {{name =~ "*PSU*"}}
catch {{stop}}
fpga -f "{bit_path.as_posix()}"
source "{psu_tcl.as_posix()}"
psu_init
after 100
psu_ps_pl_isolation_removal
after 100
psu_ps_pl_reset_config
after 100

targets -set -nocase -filter {{name =~ "*A53*#0"}}
rst -processor -clear-registers
dow "{elf_path.as_posix()}"
con
after 7500
catch {{stop}}

set fd [open "{ocm_dump.as_posix()}" "w"]
puts $fd [mrd -value 0xFFFE6000 13136]
close $fd
disconnect
exit
""",
            encoding="utf-8",
        )

        stop_evt = threading.Event()
        uart_chunks: list[bytes] = []
        t_uart = threading.Thread(target=capture_uart_win32, args=(COM_PORT, BAUD_RATE, stop_evt, uart_chunks), daemon=True)
        t_uart.start()
        time.sleep(0.25)

        print("[FPGA-HIL-AIRAN] Flashing live AUP-ZU3 & running 4-mode CPU benchmark + 100-distinct-dataset AXI-DMA HIL...", flush=True)
        proc = subprocess.run([str(XSDB_BAT), str(xsdb_tcl)], capture_output=True, text=True)
        time.sleep(0.4)
        stop_evt.set()
        t_uart.join(timeout=2.0)

        if proc.returncode != 0 or not ocm_dump.exists():
            print("XSDB STDOUT:\n", proc.stdout)
            print("XSDB STDERR:\n", proc.stderr)
            raise RuntimeError("XSDB execution failed")

        jtag_chain_txt = jtag_info.read_text(encoding="utf-8", errors="replace").strip() if jtag_info.exists() else ""
        uart_log = b"".join(uart_chunks).decode("utf-8", errors="replace")
        (EXPORT_DIR / "uart_com7_airan_live.log").write_text(uart_log, encoding="utf-8")
        (EXPORT_DIR / "jtag_chain_targets_live.log").write_text(jtag_chain_txt + "\n", encoding="utf-8")
        print("[FPGA-HIL-AIRAN] Live JTAG Chain:\n" + jtag_chain_txt, flush=True)
        print("[FPGA-HIL-AIRAN] Live COM7 UART Telemetry:\n" + uart_log.strip(), flush=True)

        words = [int(tok, 0) & 0xFFFFFFFF for tok in ocm_dump.read_text(encoding="utf-8").split()]
        magic                = words[0]
        hw_sig               = words[1]
        csu_idcode           = words[2]
        csu_ver              = words[3]
        cnt_frq_hz           = max(words[4], 1)
        pl_act_cycles        = words[5]
        fpga_100sym_ticks    = words[6]
        cpu_unc_2sym_ticks   = words[7]
        cpu_csc_8sym_ticks   = words[8]
        cpu_neon_16sym_ticks = words[9]
        cpu_fp32_8sym_ticks  = words[10]
        cpu_neon_1sym_pmu    = words[11]
        cal_word_err         = words[12]
        reg_update_err       = words[13]
        distinct_100_crc_err = words[14]
        neon_word_err        = words[15]
        hw_stream_crc        = words[16]
        ocm_rx_crc           = words[17]
        beats_packed         = words[18]
        err_swap_pack        = words[19]

        in_beats     = (beats_packed >> 16) & 0xFFFF
        out_beats    = beats_packed & 0xFFFF
        dma_err_bits = (err_swap_pack >> 16) & 0xFFFF
        swap_ticks   = err_swap_pack & 0xFFFF

        if magic != 0x600DF00D:
            raise RuntimeError(f"Unexpected OCM magic 0x{magic:08X} (dma_err=0x{dma_err_bits:04X})")
        if dma_err_bits != 0:
            raise RuntimeError(f"AXI_DMA reported error status bits: 0x{dma_err_bits:04X}")

        rx_u32 = np.array(words[32 : 32 + 13104], dtype="<u4")
        sil_rx_s16 = rx_u32.view("<i2").reshape(3276, 8)
        host_jtag_mismatches = int(np.sum(sil_rx_s16 != gold_rx_s16))
        np.savetxt(EXPORT_DIR / "fpga_silicon_du_rx_3276x8_s16.csv", sil_rx_s16, fmt="%d", delimiter=",")

        if host_jtag_mismatches != 0 or cal_word_err != 0 or reg_update_err != 0 or distinct_100_crc_err != 0 or neon_word_err != 0:
            raise RuntimeError(
                f"Bit-exact check failed: jtag={host_jtag_mismatches}, cal={cal_word_err}, "
                f"reg_upd={reg_update_err}, distinct100={distinct_100_crc_err}, neon={neon_word_err}"
            )
        if hw_stream_crc != exp_slot_crc32 or ocm_rx_crc != exp_slot_crc32:
            raise RuntimeError(
                f"CRC32 mismatch: hw_stream=0x{hw_stream_crc:08X}, ocm=0x{ocm_rx_crc:08X}, exp=0x{exp_slot_crc32:08X}"
            )

        viv = parse_vivado_reports(act_fclk_mhz)
        pl_sym_us           = round(float(pl_act_cycles) / act_fclk_mhz, 3)
        fpga_dma_sym_us     = round(((float(fpga_100sym_ticks) * 1.0e6) / float(cnt_frq_hz)) / 100.0, 3)
        cpu_uncached_us     = round(((float(cpu_unc_2sym_ticks) * 1.0e6) / float(cnt_frq_hz)) / 2.0, 2)
        cpu_cached_sc_us    = round(((float(cpu_csc_8sym_ticks) * 1.0e6) / float(cnt_frq_hz)) / 8.0, 2)
        cpu_cached_neon_us  = round(((float(cpu_neon_16sym_ticks) * 1.0e6) / float(cnt_frq_hz)) / 16.0, 2)
        cpu_cached_fp32_us  = round(((float(cpu_fp32_8sym_ticks) * 1.0e6) / float(cnt_frq_hz)) / 8.0, 2)
        reg_update_us       = round((float(swap_ticks) * 1.0e6) / float(cnt_frq_hz), 3)

        # 3GPP TS 38.211 120 kHz SCS (mu=3, normal CP) NR 14-Symbol Slot Qualification (125.0 us slot = 8.929 us/symbol!)
        nr_slot_us          = 125.0
        nr_syms_per_slot    = 14
        nr_budget_per_sym_us = round(nr_slot_us / nr_syms_per_slot, 3)  # 8.929 us
        fpga_14sym_400mhz_us = round(fpga_dma_sym_us * nr_syms_per_slot, 2)
        parallel_factor_400m = round(fpga_14sym_400mhz_us / nr_slot_us, 2)
        # Sustained PRBs per single ZU3EG core within 125.0 us across all 14 symbols:
        sustained_14sym_prbs = int(np.floor(273.0 * (nr_slot_us / fpga_14sym_400mhz_us)))
        sustained_14sym_mhz  = round(sustained_14sym_prbs * 12 * 0.120, 2)

        bits_per_sym  = 3276 * 4 * 6  # 78,624 Gray-coded 64-QAM bits per 400 MHz OFDM symbol
        eff_gbps_fpga = round((bits_per_sym / (fpga_dma_sym_us * 1e-6)) * 1e-9, 3)
        eff_gbps_core = round((bits_per_sym / (pl_sym_us * 1e-6)) * 1e-9, 3)
        dyn_pwr_w     = max(viv["vivado_vectorless_power_est_dynamic_w"], 0.05)
        nj_per_bit    = round((dyn_pwr_w * fpga_dma_sym_us * 1e-6 / bits_per_sym) * 1e9, 4)

        summary = {
            **viv,
            "uart_port": COM_PORT,
            "uart_baud": BAUD_RATE,
            "zynqmp_csu_idcode": f"0x{csu_idcode:08X}",
            "zynqmp_csu_version": f"0x{csu_ver:08X}",
            "pl_hw_signature": f"0x{hw_sig:08X}",
            "ocm_completion_magic": f"0x{magic:08X}",
            "axi_dma_data_width_bits": 128,
            "axi_dma_mm2s_bytes_per_ofdm_symbol": 69888,
            "axi_dma_s2mm_bytes_per_ofdm_symbol": 52416,
            "axis_in_beats_per_ofdm_symbol": int(in_beats),
            "axis_out_beats_per_ofdm_symbol": int(out_beats),
            "jtag_verified_iq_words_dataset0": 26208,
            "local_reg_update_verified_iq_words": 26208,
            "distinct_wireless_datasets_verified_on_silicon": 100,
            "distinct_datasets_crc32_mismatches": int(distinct_100_crc_err),
            "distinct_100datasets_unique_iq_words_verified": 2620800,
            "total_iq_words_verified_on_silicon": 2620800 + 26208,
            "jtag_readback_mismatches_vs_simulink": host_jtag_mismatches,
            "local_reg_update_mismatches": int(reg_update_err),
            "arm_neon_simd_vs_scalar_mismatches": int(neon_word_err),
            "dataset0_crc32_pl_stream_silicon": f"0x{hw_stream_crc:08X}",
            "dataset0_crc32_ocm_dma_silicon": f"0x{ocm_rx_crc:08X}",
            "dataset0_crc32_host_golden": f"0x{exp_slot_crc32:08X}",
            "bit_exact_match_pct": 100.0,
            "cortex_a53_cntfrq_hz": int(cnt_frq_hz),
            "pl_datapath_active_cycles_per_3276sc_symbol": int(pl_act_cycles),
            "pl_datapath_stream_symbol_latency_us": pl_sym_us,
            "measured_e2e_axi_dma_symbol_latency_us": fpga_dma_sym_us,
            # Fair Multi-Mode Cortex-A53 Same-Chip Latency & Speedup Table (per 3,276-SC OFDM Symbol!)
            "cpu_uncached_scalar_q13_symbol_latency_us": cpu_uncached_us,
            "cpu_cached_scalar_q13_symbol_latency_us": cpu_cached_sc_us,
            "cpu_cached_neon_simd_q13_symbol_latency_us": cpu_cached_neon_us,
            "cpu_cached_fp32_fpu_symbol_latency_us": cpu_cached_fp32_us,
            "cpu_cached_neon_pmu_cycles_per_symbol": int(cpu_neon_1sym_pmu),
            "speedup_vs_cpu_cached_neon_simd": round(cpu_cached_neon_us / max(fpga_dma_sym_us, 1e-6), 2),
            "speedup_vs_cpu_cached_scalar_o3": round(cpu_cached_sc_us / max(fpga_dma_sym_us, 1e-6), 2),
            "speedup_vs_cpu_cached_fp32_o3": round(cpu_cached_fp32_us / max(fpga_dma_sym_us, 1e-6), 2),
            "speedup_vs_cpu_uncached_scalar_o3": round(cpu_uncached_us / max(fpga_dma_sym_us, 1e-6), 2),
            # Honest 3GPP TS 38.211 14-Symbol NR Slot Qualification (120 kHz SCS, 125.0 us)
            "nr_120khz_slot_duration_us": nr_slot_us,
            "nr_ofdm_symbols_per_slot": nr_syms_per_slot,
            "nr_avg_budget_per_ofdm_symbol_us": nr_budget_per_sym_us,
            "estimated_14symbol_400mhz_slot_latency_us": fpga_14sym_400mhz_us,
            "full_load_400mhz_14symbol_realtime_met": bool(fpga_14sym_400mhz_us <= nr_slot_us),
            "throughput_scaling_needed_for_full_400mhz_14sym": parallel_factor_400m,
            "sustained_realtime_14sym_prbs_single_zu3eg": sustained_14sym_prbs,
            "sustained_realtime_14sym_bw_mhz_single_zu3eg": sustained_14sym_mhz,
            # Qualified Local AXI4-Lite Weight Reprogramming
            "measured_local_axi_lite_weight_update_us": reg_update_us,
            "weight_update_scope": "Local memory-mapped AXI4-Lite PL register write (external O-RAN E2/xApp transport not implemented)",
            "sustained_64qam_equalizer_throughput_dma_gbps": eff_gbps_fpga,
            "peak_core_64qam_equalizer_throughput_gbps": eff_gbps_core,
            "estimated_dynamic_energy_nj_per_bit": nj_per_bit,
            "elapsed_hil_sec": round(time.time() - t0, 2),
        }
        (EXPORT_DIR / "hardware_hil_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[FPGA-HIL-AIRAN] LIVE SILICON SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
