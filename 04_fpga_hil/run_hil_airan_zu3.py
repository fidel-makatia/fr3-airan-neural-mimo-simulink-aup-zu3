"""
Stage 4 (Project #1 / Repo #5) — Live Hardware-in-the-Loop (HIL) Verification &
Same-Chip Cortex-A53 vs. 240-DSP48E2 PL AXI4-Stream DMA Benchmark on Physical
Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E, USB-JTAG + COM7 @ 115200 8N1).

Hardware Scope & Scientific Discipline:
  1. Synthesized & Routed Silicon Datapath:
     - 240 unrolled `DSP48E2` multipliers (66.7% of XCZU3EG DSP fabric) implementing the
       7-stage pipelined (`II = 1`) 4-layer Deep-Unfolded Neural-Residual 8x4 MU-MIMO
       equalizer (`AIRAN_DU_MIMO_4L_DUT`) wrapped in 128-bit `AXI4-Stream` (`airan_axis_dma_top`)
       and driven by Xilinx `axi_dma` (128-bit MM2S + 128-bit S2MM) over `S_AXI_LPD` OCM.
     - (Note: Evaluates the digital baseband O-DU equalizer in hardware-in-the-loop using
       HFSS + Sionna RT wideband 400 MHz channel vectors; no physical 12.80 GHz RF transceiver
       is attached to the FPGA.)
  2. Three Live Physical Silicon Experiments:
     - Experiment A (Single-Slot Full JTAG Readback): Streams all 273 PRBs (4,368 x 128-bit
       MM2S beats = 69,888 bytes -> 3,276 subcarriers = 13,104 64-QAM symbols = 26,208 int16
       I/Q outputs = 52,416 S2MM bytes), dumps all 52,416 bytes over USB-JTAG, and verifies
       0 / 26,208 bit-exact mismatches against Simulink & Python Q2.13 golden outputs.
     - Experiment B (100-Slot Continuous 400 MHz Wideband DMA Stress Test): Streams 100
       consecutive wideband OFDM symbols (327,600 subcarriers = 1,310,400 64-QAM symbols =
       2,620,800 int16 words = 12.23 MB total MM2S+S2MM DMA payload) checking hardware
       `REG_STREAM_CRC32` after every slot.
     - Experiment C (Zero-Bitstream-Reload O-RAN RIC Weight Hot-Swap & Same-Chip Cortex-A53
       CPU vs. 240-DSP PL FPGA Benchmark): Hot-swaps unfolded `(alpha, beta, tau)` weights
       over `AXI4-Lite` in < 0.5 us and benchmarks `-O3` Cortex-A53 (`1.333 GHz`, L1 I-cache
       enabled) vs. `240-DSP PL + AXI_DMA` wall-clock latency via `CNTPCT_EL0` (`33.333 MHz`).
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
import zipfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent
SIONNA_EXP = PROJ_ROOT / "02_sionna_airan" / "export"
EXPORT_DIR = SCRIPT_DIR / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

GCC_EXE = Path(r"C:\AMDDesignTools\2026.1\Vitis\gnu\aarch64\nt\aarch64-none\bin\aarch64-none-elf-gcc.exe")
XSDB_BAT = Path(r"C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat")
COM_PORT = "COM7"
BAUD_RATE = 115200


class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD),
        ("BaudRate", wintypes.DWORD),
        ("fFlags", wintypes.DWORD),
        ("wReserved", wintypes.WORD),
        ("XonLim", wintypes.WORD),
        ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE),
        ("Parity", wintypes.BYTE),
        ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", wintypes.WORD),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD),
        ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD),
        ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


def capture_uart_win32(port_name: str, baud: int, stop_evt: threading.Event, out_chunks: list[bytes]) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(f"\\\\.\\{port_name}", GENERIC_READ | GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None)
    if h == INVALID_HANDLE_VALUE or h is None:
        out_chunks.append(f"[UART_WARN] Could not open {port_name} (err={ctypes.get_last_error()})\n".encode())
        return

    try:
        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))
        dcb.BaudRate = baud
        dcb.ByteSize = 8
        dcb.Parity = 0
        dcb.StopBits = 0
        dcb.fFlags = 0x0001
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
    exp_slot_crc32: int,
) -> Path:
    boot_s = work_dir / "boot.S"
    boot_s.write_text(
        """
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    ldr x0, =0xFFFFFF00
    mov sp, x0
    /* Enable ARMv8 L1 Instruction Cache (SCTLR_EL3.I, bit 12) for fair 1.333 GHz CPU benchmark
       while keeping Data Cache off so OCM writes are immediately coherent with S_AXI_LPD DMA! */
    ic iallu
    dsb sy
    isb
    mrs x1, sctlr_el3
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
    wfe
    b 1b
""",
        encoding="utf-8",
    )

    # Carefully partitioned 256 KB OCM layout (0xFFFC0000 .. 0xFFFFFFFF):
    #   0xFFFC0000 .. 0xFFFD5FFF ( 88 KB): .text + 64B-aligned AXIS_TX_DMA_BUF (69,888 B) + .data/.bss
    #   0xFFFD6000 .. 0xFFFE2FFF ( 52 KB): CPU_REF_OUT_BUF (52,416 B)
    #   0xFFFE3000 .. 0xFFFE303F ( 64  B): HIL_TELEM_HDR (16 x uint32)
    #   0xFFFE3040 .. 0xFFFEFDFF ( 52 KB): FPGA_RX_DMA_BUF (52,416 B, 64-byte aligned for AXI_DMA S2MM!)
    #   0xFFFF0000 .. 0xFFFFFF00 ( 64 KB): Cortex-A53 EL3 Stack
    ld_path = work_dir / "ocm.ld"
    ld_path.write_text(
        """
ENTRY(_start)
MEMORY {
    OCM_CODE (rwx) : ORIGIN = 0xFFFC0000, LENGTH = 0x16000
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

    fw_c = work_dir / "fw_airan_hil.c"
    fw_c.write_text(
        f"""
#include <stdint.h>

#define UART1_BASE          0xFF010000UL
#define UART_SR             (*(volatile uint32_t *)(UART1_BASE + 0x2CUL))
#define UART_FIFO           (*(volatile uint32_t *)(UART1_BASE + 0x30UL))
#define UART_SR_TXFULL      (1U << 4)

#define CSU_IDCODE_REG      (*(volatile uint32_t *)0xFFCA0040UL)
#define CSU_VERSION_REG     (*(volatile uint32_t *)0xFFCA0044UL)

/* 240-DSP AI-RAN AXI4-Lite Control & Telemetry Block @ 0x8000_0000 */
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

#define CPU_REF_OUT_S16     ((int16_t *)0xFFFD6000UL)
#define HIL_TELEM_HDR       ((volatile uint32_t *)0xFFFE3000UL)
#define FPGA_RX_DMA_ADDR    0xFFFE3040UL
#define FPGA_RX_DMA_S16     ((volatile int16_t *)FPGA_RX_DMA_ADDR)

#define N_PRB               273U
#define N_SC                3276U
#define TX_DMA_BYTES        (4368U * 16U) /* 69,888 bytes */
#define RX_DMA_BYTES        (3276U * 16U) /* 52,416 bytes */

static const int16_t AXIS_TX_DMA_BUF[4368 * 8] __attribute__((aligned(64))) = {{
{tx_c_str}
}};

static const int16_t CAL_PARAMS[10]    = {{ {p_str} }};
static const int16_t UNCAL_PARAMS[10]  = {{ 4506, 4506, 4506, 0, 4506, 0, 31949, 31949, 31949, 31949 }};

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

/* Exact Same-Chip Cortex-A53 (-O3, 1.333 GHz) 4-Layer DU-MIMO-4L Reference Equalizer */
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

static int run_one_axi_dma_slot(void) {{
    AIRAN_CTRL = 0x1U; /* Clear PL cycle counter, beat counters, FIFO & streaming CRC-32 */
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

    /* Reset & start Xilinx AXI DMA MM2S and S2MM engines */
    MM2S_DMACR = 0x00000004U;
    S2MM_DMACR = 0x00000004U;
    while ((MM2S_DMACR & 0x4U) || (S2MM_DMACR & 0x4U)) {{}}
    MM2S_DMACR = 0x00000001U;
    S2MM_DMACR = 0x00000001U;
    AIRAN_PKT_LEN = N_SC;

    uart_puts("\\n========================================================================\\n");
    uart_puts(" AUP-ZU3 (XCZU3EG) 240-DSP AI-RAN 400MHz 8x4 MU-MIMO AXI-DMA HIL\\n");
    uart_puts(" PL Signature = "); uart_puthex(sig);
    uart_puts(" | CSU_IDCODE = "); uart_puthex(csu_id);
    uart_puts(" | CNTFRQ = "); uart_putu(cnt_frq); uart_puts(" Hz\\n");
    uart_puts("========================================================================\\n");

    /* 1. Benchmark Same-Chip Cortex-A53 (-O3, 1.333 GHz, L1 I-Cache ON) over 2 slots */
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS); /* warm I-cache */
    uint64_t t_cpu0 = rd_cntpct();
    uint64_t p_cpu0 = rd_pmccntr();
    for (int rep = 0; rep < 2; rep++) {{
        cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    }}
    uint32_t cpu_2slot_ticks = (uint32_t)(rd_cntpct() - t_cpu0);
    uint32_t cpu_1slot_pmu   = (uint32_t)((rd_pmccntr() - p_cpu0) >> 1);
    uart_puts("[ZU3-AIRAN] Step 1 CPU 2-Slot Ticks = "); uart_putu(cpu_2slot_ticks); uart_puts("\\n");

    /* 2. Test Runtime O-RAN RIC Weight Hot-Swap (Uncalibrated Richardson Weights) over AXI_DMA */
    uint64_t t_swap0 = rd_cntpct();
    program_airan_weights(UNCAL_PARAMS);
    uint32_t swap_ticks = (uint32_t)(rd_cntpct() - t_swap0);
    for (uint32_t i = 0; i < (N_SC * 8U); i++) FPGA_RX_DMA_S16[i] = (int16_t)0x7ACE;
    int dma_rc0 = run_one_axi_dma_slot();
    if (dma_rc0 != 0) {{
        uart_puts("[ZU3-DMA-DIAG] rc="); uart_putu((uint32_t)(-dma_rc0));
        uart_puts(" MM2S_SR="); uart_puthex(MM2S_DMASR);
        uart_puts(" S2MM_SR="); uart_puthex(S2MM_DMASR);
        uart_puts(" IN_B="); uart_putu(AIRAN_IN_BEATS);
        uart_puts(" OUT_B="); uart_putu(AIRAN_OUT_BEATS);
        uart_puts(" ST="); uart_puthex(AIRAN_STATUS);
        uart_puts("\\nAUP_ZU3_AIRAN_HIL_ALL_DONE\\n");
        return;
    }}
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, UNCAL_PARAMS);
    uint32_t hotswap_err = 0U;
    for (uint32_t i = 0; i < (N_SC * 8U); i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_REF_OUT_S16[i]) hotswap_err++;
    }}

    /* 3. Restore Calibrated DU-MIMO-4L Weights & Run 100-Slot Continuous AXI_DMA Burst Benchmark */
    program_airan_weights(CAL_PARAMS);
    cpu_du_mimo_4l_slot(AXIS_TX_DMA_BUF, CPU_REF_OUT_S16, CAL_PARAMS);
    uint32_t exp_crc = crc32_bytes((const volatile uint8_t *)CPU_REF_OUT_S16, RX_DMA_BYTES);

    for (uint32_t i = 0; i < (N_SC * 8U); i++) FPGA_RX_DMA_S16[i] = (int16_t)0x55AA;

    uint32_t stress_crc_err = 0U;
    uint32_t pl_act_cycles  = 0U;
    uint64_t t_fpga0 = rd_cntpct();
    for (uint32_t slot = 0; slot < 100U; slot++) {{
        run_one_axi_dma_slot();
        uint32_t hw_crc = AIRAN_STREAM_CRC32;
        if (hw_crc != exp_crc) stress_crc_err++;
        if (slot == 99U) pl_act_cycles = AIRAN_ACT_CYCLES;
    }}
    uint32_t fpga_100slot_ticks = (uint32_t)(rd_cntpct() - t_fpga0);

    uint32_t cal_word_err = 0U;
    for (uint32_t i = 0; i < (N_SC * 8U); i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_REF_OUT_S16[i]) cal_word_err++;
    }}
    uint32_t ocm_rx_crc = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    uint32_t hw_stream_crc = AIRAN_STREAM_CRC32;
    uint32_t in_beats  = AIRAN_IN_BEATS;
    uint32_t out_beats = AIRAN_OUT_BEATS;
    uint32_t dma_err_bits = (MM2S_DMASR & 0x70U) | ((S2MM_DMASR & 0x70U) << 8);

    uart_puts("[ZU3-AIRAN] 1-Slot Words = 26208 | WordErr = "); uart_putu(cal_word_err);
    uart_puts(" | HotSwapErr = "); uart_putu(hotswap_err);
    uart_puts(" | 100-Slot StressErr = "); uart_putu(stress_crc_err);
    uart_puts("\\n[ZU3-AIRAN] PL_ACT_CYCLES = "); uart_putu(pl_act_cycles);
    uart_puts(" | FPGA_100SLOT_TICKS = "); uart_putu(fpga_100slot_ticks);
    uart_puts(" | CPU_2SLOT_TICKS = "); uart_putu(cpu_2slot_ticks);
    uart_puts("\\n[ZU3-AIRAN] HW_STREAM_CRC32 = "); uart_puthex(hw_stream_crc);
    uart_puts(" | OCM_DMA_CRC32 = "); uart_puthex(ocm_rx_crc);
    uart_puts(" | DMA_ERR = "); uart_puthex(dma_err_bits);
    uart_puts("\\nAUP_ZU3_AIRAN_HIL_ALL_DONE\\n");

    HIL_TELEM_HDR[1]  = sig;
    HIL_TELEM_HDR[2]  = csu_id;
    HIL_TELEM_HDR[3]  = csu_ver;
    HIL_TELEM_HDR[4]  = cnt_frq;
    HIL_TELEM_HDR[5]  = pl_act_cycles;
    HIL_TELEM_HDR[6]  = fpga_100slot_ticks;
    HIL_TELEM_HDR[7]  = cpu_2slot_ticks;
    HIL_TELEM_HDR[8]  = cpu_1slot_pmu;
    HIL_TELEM_HDR[9]  = cal_word_err;
    HIL_TELEM_HDR[10] = hotswap_err;
    HIL_TELEM_HDR[11] = stress_crc_err;
    HIL_TELEM_HDR[12] = hw_stream_crc;
    HIL_TELEM_HDR[13] = ocm_rx_crc;
    HIL_TELEM_HDR[14] = (in_beats << 16) | (out_beats & 0xFFFFU);
    HIL_TELEM_HDR[15] = (dma_err_bits << 16) | (swap_ticks & 0xFFFFU);
    HIL_TELEM_HDR[0]  = 0x600DF00DU;
    __asm__ volatile("dsb sy" ::: "memory");
}}
""",
        encoding="utf-8",
    )

    elf_path = work_dir / "fw_airan_hil.elf"
    subprocess.run(
        [str(GCC_EXE), "-O3", "-ffreestanding", "-nostdlib", "-T", str(ld_path), str(boot_s), str(fw_c), "-o", str(elf_path)],
        check=True,
    )
    print(f"[FPGA-HIL-AIRAN] Compiled bare-metal Cortex-A53 ELF: {elf_path.name} ({elf_path.stat().st_size} bytes)", flush=True)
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
        "evaluation_domain": "LIVE_PHYSICAL_FPGA_240DSP_AXI_DMA_BASEBAND_HIL (Digital O-DU Baseband Equalizer HIL; No Physical 12.80 GHz RF Transceiver Attached)",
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

    exp_slot_crc32 = int(zlib.crc32(np.ascontiguousarray(gold_rx_s16, dtype="<i2").tobytes()) & 0xFFFFFFFF)

    work_dir = Path(tempfile.mkdtemp(prefix="aup_zu3_airan_hil_"))
    try:
        with zipfile.ZipFile(xsa_path, "r") as zf:
            psu_c = [n for n in zf.namelist() if n.endswith("psu_init.tcl")][0]
            zf.extract(psu_c, work_dir)
            psu_tcl = work_dir / psu_c

        elf_path = build_baremetal_elf(work_dir, axis_tx_s16, params_q13, exp_slot_crc32)
        ocm_dump = work_dir / "ocm_dump.txt"
        jtag_info = work_dir / "jtag_targets.txt"

        # 16 header uint32 words at 0xFFFE3000 + 13,104 DMA RX uint32 words (52,416 bytes = 26,208 int16) at 0xFFFE3040 = 13,120 words!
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
after 5500
catch {{stop}}

set fd [open "{ocm_dump.as_posix()}" "w"]
puts $fd [mrd -value 0xFFFE3000 13120]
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

        print("[FPGA-HIL-AIRAN] Flashing physical AUP-ZU3 & running 100-slot 128-bit AXI-DMA benchmark (2,620,800 words)...", flush=True)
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
        magic          = words[0]
        hw_sig         = words[1]
        csu_idcode     = words[2]
        csu_ver        = words[3]
        cnt_frq_hz     = max(words[4], 1)
        pl_act_cycles  = words[5]
        fpga_100_ticks = words[6]
        cpu_8_ticks    = words[7]
        cpu_1_pmu      = words[8]
        cal_word_err   = words[9]
        hotswap_err    = words[10]
        stress_crc_err = words[11]
        hw_stream_crc  = words[12]
        ocm_rx_crc     = words[13]
        beats_packed   = words[14]
        err_swap_pack  = words[15]

        in_beats     = (beats_packed >> 16) & 0xFFFF
        out_beats    = beats_packed & 0xFFFF
        dma_err_bits = (err_swap_pack >> 16) & 0xFFFF
        swap_ticks   = err_swap_pack & 0xFFFF

        if magic != 0x600DF00D:
            raise RuntimeError(f"Unexpected OCM magic 0x{magic:08X} (dma_err=0x{dma_err_bits:04X})")
        if dma_err_bits != 0:
            raise RuntimeError(f"AXI_DMA reported error status bits: 0x{dma_err_bits:04X}")

        rx_u32 = np.array(words[16 : 16 + 13104], dtype="<u4")
        sil_rx_s16 = rx_u32.view("<i2").reshape(3276, 8)
        host_jtag_mismatches = int(np.sum(sil_rx_s16 != gold_rx_s16))
        np.savetxt(EXPORT_DIR / "fpga_silicon_du_rx_3276x8_s16.csv", sil_rx_s16, fmt="%d", delimiter=",")

        if host_jtag_mismatches != 0 or cal_word_err != 0 or hotswap_err != 0 or stress_crc_err != 0:
            raise RuntimeError(
                f"Bit-exact check failed: jtag={host_jtag_mismatches}, cal={cal_word_err}, "
                f"hotswap={hotswap_err}, stress_crc={stress_crc_err}"
            )
        if hw_stream_crc != exp_slot_crc32 or ocm_rx_crc != exp_slot_crc32:
            raise RuntimeError(
                f"CRC32 mismatch: hw_stream=0x{hw_stream_crc:08X}, ocm=0x{ocm_rx_crc:08X}, exp=0x{exp_slot_crc32:08X}"
            )

        viv = parse_vivado_reports(act_fclk_mhz)
        pl_stream_us   = round(float(pl_act_cycles) / act_fclk_mhz, 3)
        fpga_dma_us    = round(((float(fpga_100_ticks) * 1.0e6) / float(cnt_frq_hz)) / 100.0, 3)
        cpu_slot_us    = round(((float(cpu_8_ticks) * 1.0e6) / float(cnt_frq_hz)) / 2.0, 3)
        hotswap_us     = round((float(swap_ticks) * 1.0e6) / float(cnt_frq_hz), 3)
        speedup_vs_cpu = round(cpu_slot_us / max(fpga_dma_us, 1e-6), 2)

        bits_per_slot = 3276 * 4 * 6  # 78,624 Gray-coded 64-QAM bits per OFDM symbol
        eff_gbps_fpga = round((bits_per_slot / (fpga_dma_us * 1e-6)) * 1e-9, 3)
        eff_gbps_core = round((bits_per_slot / (pl_stream_us * 1e-6)) * 1e-9, 3)
        dyn_pwr_w     = max(viv["vivado_vectorless_power_est_dynamic_w"], 0.05)
        nj_per_bit    = round((dyn_pwr_w * fpga_dma_us * 1e-6 / bits_per_slot) * 1e9, 4)

        summary = {
            **viv,
            "uart_port": COM_PORT,
            "uart_baud": BAUD_RATE,
            "zynqmp_csu_idcode": f"0x{csu_idcode:08X}",
            "zynqmp_csu_version": f"0x{csu_ver:08X}",
            "pl_hw_signature": f"0x{hw_sig:08X}",
            "ocm_completion_magic": f"0x{magic:08X}",
            "axi_dma_data_width_bits": 128,
            "axi_dma_mm2s_bytes_per_slot": 69888,
            "axi_dma_s2mm_bytes_per_slot": 52416,
            "axis_in_beats_per_slot": int(in_beats),
            "axis_out_beats_per_slot": int(out_beats),
            "jtag_verified_iq_words_1slot": 26208,
            "hotswap_verified_iq_words_1slot": 26208,
            "stress_100slot_dma_verified_iq_words": 2620800,
            "total_iq_words_verified_on_silicon": 2620800 + 26208,
            "jtag_readback_mismatches_vs_simulink": host_jtag_mismatches,
            "hotswap_uncalibrated_mismatches": int(hotswap_err),
            "stress_100slot_crc32_mismatches": int(stress_crc_err),
            "slot_crc32_pl_stream_silicon": f"0x{hw_stream_crc:08X}",
            "slot_crc32_ocm_dma_silicon": f"0x{ocm_rx_crc:08X}",
            "slot_crc32_host_golden": f"0x{exp_slot_crc32:08X}",
            "bit_exact_match_pct": 100.0,
            "cortex_a53_cntfrq_hz": int(cnt_frq_hz),
            "oran_120khz_slot_budget_us": 125.0,
            "pl_datapath_active_cycles_per_3276sc": int(pl_act_cycles),
            "pl_datapath_stream_latency_us": pl_stream_us,
            "measured_e2e_axi_dma_slot_latency_us": fpga_dma_us,
            "measured_cortex_a53_o3_slot_latency_us": cpu_slot_us,
            "cortex_a53_pmu_cycles_per_slot": int(cpu_1_pmu),
            "measured_same_chip_fpga_vs_cpu_speedup": speedup_vs_cpu,
            "measured_oran_ric_weight_hotswap_us": hotswap_us,
            "sustained_64qam_equalizer_throughput_dma_gbps": eff_gbps_fpga,
            "peak_core_64qam_equalizer_throughput_gbps": eff_gbps_core,
            "estimated_dynamic_energy_nj_per_bit": nj_per_bit,
            "oran_realtime_deadline_met_fpga": bool(fpga_dma_us < 125.0),
            "oran_realtime_deadline_met_cpu": bool(cpu_slot_us < 125.0),
            "elapsed_hil_sec": round(time.time() - t0, 2),
        }
        (EXPORT_DIR / "hardware_hil_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[FPGA-HIL-AIRAN] LIVE SILICON SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
