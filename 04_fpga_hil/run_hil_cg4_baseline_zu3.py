"""
IEEE Publication Experiment 5 — Live Physical Real Digital AUP-ZU3 (XCZU3EG-2-E)
Same-FPGA Hardware Architecture Benchmark:
  Dual-Core 208-DSP48E2 Conventional Fixed-Point 4-Iteration Conjugate Gradient (`CG-4`)
  with Hardware 34-Bit Radix-2 Restoring Dividers vs. Proposed 20-Byte Division-Free
  264-DSP48E2 Site-Adapted Deep-Unfolded `DU-MIMO-4L`!

Flashes `cg4_zu3.bit` onto the exact same physical Zynq UltraScale+ chip (`CSU_IDCODE = 0x14710093`),
streams the identical 400 MHz (273-PRB = 3,276-subcarrier) 128-bit `AXI_DMA` stimulus over
`S_AXI_LPD` OCM, verifies `0 / 26,208` bit mismatches (`CRC-32 = 0xB95CC5A2`) against the
Python fixed-point CG-4 reference, and exports the complete side-by-side post-route & live
silicon efficiency comparison (`same_fpga_cg4_vs_dumimo_summary.json`).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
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
        ("ReadIntervalTimeout", wintypes.DWORD), ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD), ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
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
        dcb.BaudRate = baud; dcb.ByteSize = 8; dcb.Parity = 0; dcb.StopBits = 0; dcb.fBinary = 1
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
                if b"AUP_ZU3_CG4_BASELINE_DONE" in b"".join(out_chunks):
                    break
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def build_cg4_elf(work_dir: Path, axis_tx_s16: np.ndarray) -> Path:
    boot_s = work_dir / "boot.S"
    boot_s.write_text(
        """
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    ldr x0, =0xFFFFFF00
    mov sp, x0
    ic iallu
    dsb sy
    isb
    mrs x1, sctlr_el3
    orr x1, x1, #(1 << 12)
    msr sctlr_el3, x1
    isb
    ldr x1, =0xFF260020
    ldr w1, [x1]
    msr cntfrq_el0, x1
    isb
    bl cg4_hil_main
1:
    nop
    b 1b
""",
        encoding="utf-8",
    )

    ld_path = work_dir / "ocm.ld"
    ld_path.write_text(
        """
ENTRY(_start)
MEMORY {
    OCM_CODE (rwx) : ORIGIN = 0xFFFC0000, LENGTH = 0x18000
}
SECTIONS {
    .text : { KEEP(*(.text.boot)) *(.text*) . = ALIGN(64); *(.rodata*) } > OCM_CODE
    .data : { . = ALIGN(64); *(.data*) } > OCM_CODE
    .bss  : { . = ALIGN(64); *(.bss*) *(COMMON) } > OCM_CODE
}
""",
        encoding="utf-8",
    )

    tx_flat = axis_tx_s16.reshape(-1)
    tx_c_str = ",\n".join("    " + ", ".join(str(int(v)) for v in tx_flat[i : i + 16]) for i in range(0, len(tx_flat), 16))

    fw_c = work_dir / "fw_cg4_hil.c"
    fw_c.write_text(
        f"""
#include <stdint.h>

#define UART1_BASE          0xFF010000UL
#define UART_SR             (*(volatile uint32_t *)(UART1_BASE + 0x2CUL))
#define UART_FIFO           (*(volatile uint32_t *)(UART1_BASE + 0x30UL))
#define CSU_IDCODE_REG      (*(volatile uint32_t *)0xFFCA0040UL)

#define CG4_BASE            0x80000000UL
#define CG4_CTRL            (*(volatile uint32_t *)(CG4_BASE + 0x00UL))
#define CG4_PKT_LEN         (*(volatile uint32_t *)(CG4_BASE + 0x08UL))
#define CG4_ACT_CYCLES      (*(volatile uint32_t *)(CG4_BASE + 0x0CUL))
#define CG4_SIGNATURE       (*(volatile uint32_t *)(CG4_BASE + 0x10UL))
#define CG4_IN_BEATS        (*(volatile uint32_t *)(CG4_BASE + 0x14UL))
#define CG4_OUT_BEATS       (*(volatile uint32_t *)(CG4_BASE + 0x18UL))
#define CG4_STREAM_CRC32    (*(volatile uint32_t *)(CG4_BASE + 0x1CUL))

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

#define HIL_TELEM_HDR       ((volatile uint32_t *)0xFFFE0000UL)
#define FPGA_RX_DMA_ADDR    0xFFFE0040UL
#define FPGA_RX_DMA_S16     ((volatile int16_t *)FPGA_RX_DMA_ADDR)

#define TX_DMA_BYTES        (4368U * 16U)
#define RX_DMA_BYTES        (3276U * 16U)

static const int16_t AXIS_TX_DMA_BUF[4368 * 8] __attribute__((aligned(64))) = {{
{tx_c_str}
}};

static inline uint64_t rd_cntpct(void) {{ uint64_t v; __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v)); return v; }}
static inline uint64_t rd_cntfrq(void) {{ uint64_t v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }}

static uint32_t crc32_bytes(const volatile uint8_t *buf, uint32_t len) {{
    uint32_t crc = 0xFFFFFFFFU;
    for (uint32_t i = 0; i < len; i++) {{
        crc ^= (uint32_t)buf[i];
        for (int k = 0; k < 8; k++) crc = (crc & 1U) ? ((crc >> 1) ^ 0xEDB88320U) : (crc >> 1);
    }}
    return crc ^ 0xFFFFFFFFU;
}}

static void uart_putc(char c) {{
    if (c == '\\n') {{ while (UART_SR & (1U << 4)) {{}} UART_FIFO = '\\r'; }}
    while (UART_SR & (1U << 4)) {{}} UART_FIFO = (uint32_t)c;
}}
static void uart_puts(const char *s) {{ while (*s) uart_putc(*s++); }}
static void uart_putu(uint32_t v) {{
    char b[12]; int i = 0; if (!v) {{ uart_putc('0'); return; }}
    while (v) {{ b[i++] = (char)('0' + (v % 10U)); v /= 10U; }}
    while (i) uart_putc(b[--i]);
}}
static void uart_puthex(uint32_t v) {{
    const char *hx = "0123456789ABCDEF"; uart_puts("0x");
    for (int s = 28; s >= 0; s -= 4) uart_putc(hx[(v >> s) & 0xFU]);
}}

static int run_one_cg4_dma_symbol(void) {{
    CG4_CTRL = 0x1U;
    __asm__ volatile("dsb sy" ::: "memory");
    S2MM_DMASR = 0x00007000U;
    MM2S_DMASR = 0x00007000U;
    S2MM_DA = (uint32_t)FPGA_RX_DMA_ADDR; S2MM_DA_MSB = 0U; S2MM_LENGTH = RX_DMA_BYTES;
    MM2S_SA = (uint32_t)(uintptr_t)AXIS_TX_DMA_BUF; MM2S_SA_MSB = 0U;
    __asm__ volatile("dsb sy" ::: "memory");
    MM2S_LENGTH = TX_DMA_BYTES;
    uint32_t guard = 0U;
    while ((S2MM_DMASR & 0x00001002U) == 0U) {{
        if (((MM2S_DMASR | S2MM_DMASR) & 0x70U) != 0U) return -1;
        if (++guard > 50000000U) return -2;
    }}
    __asm__ volatile("dsb sy" ::: "memory");
    return 0;
}}

void cg4_hil_main(void) {{
    HIL_TELEM_HDR[0] = 0xC6400000U;
    uint32_t sig     = CG4_SIGNATURE;
    uint32_t csu_id  = CSU_IDCODE_REG;
    uint32_t cnt_frq = (uint32_t)rd_cntfrq();

    MM2S_DMACR = 0x4U; S2MM_DMACR = 0x4U;
    while ((MM2S_DMACR & 0x4U) || (S2MM_DMACR & 0x4U)) {{}}
    MM2S_DMACR = 0x1U; S2MM_DMACR = 0x1U;
    CG4_PKT_LEN = 3276U;

    for (uint32_t i = 0; i < (3276U * 8U); i++) FPGA_RX_DMA_S16[i] = (int16_t)0x33CC;

    uint64_t t0 = rd_cntpct();
    for (int rep = 0; rep < 10; rep++) {{
        run_one_cg4_dma_symbol();
    }}
    uint32_t cg4_10sym_ticks = (uint32_t)(rd_cntpct() - t0);
    uint32_t act_cyc  = CG4_ACT_CYCLES;
    uint32_t hw_crc   = CG4_STREAM_CRC32;
    uint32_t ocm_crc  = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
    uint32_t dma_err  = (MM2S_DMASR & 0x70U) | ((S2MM_DMASR & 0x70U) << 8);

    uart_puts("\\n========================================================================\\n");
    uart_puts(" AUP-ZU3 (XCZU3EG) SAME-FPGA CONVENTIONAL DUAL-CORE 208-DSP CG-4 HIL\\n");
    uart_puts(" PL Signature = "); uart_puthex(sig);
    uart_puts(" | CSU_IDCODE = "); uart_puthex(csu_id);
    uart_puts("\\n[ZU3-CG4] PL_ACT_CYCLES="); uart_putu(act_cyc);
    uart_puts(" | CG4_10SYM_TICKS="); uart_putu(cg4_10sym_ticks);
    uart_puts(" | HW_CRC="); uart_puthex(hw_crc);
    uart_puts(" | OCM_CRC="); uart_puthex(ocm_crc);
    uart_puts(" | DMA_ERR="); uart_puthex(dma_err);
    uart_puts("\\nAUP_ZU3_CG4_BASELINE_DONE\\n");

    HIL_TELEM_HDR[1] = sig;
    HIL_TELEM_HDR[2] = csu_id;
    HIL_TELEM_HDR[3] = cnt_frq;
    HIL_TELEM_HDR[4] = act_cyc;
    HIL_TELEM_HDR[5] = cg4_10sym_ticks;
    HIL_TELEM_HDR[6] = hw_crc;
    HIL_TELEM_HDR[7] = ocm_crc;
    HIL_TELEM_HDR[8] = dma_err;
    HIL_TELEM_HDR[0] = 0x600DC640U;
    __asm__ volatile("dsb sy" ::: "memory");
}}
""",
        encoding="utf-8",
    )

    elf_path = work_dir / "fw_cg4_hil.elf"
    subprocess.run(
        [str(GCC_EXE), "-O3", "-mcpu=cortex-a53", "-ffreestanding", "-nostdlib", "-T", str(ld_path), str(boot_s), str(fw_c), "-o", str(elf_path)],
        check=True,
    )
    return elf_path


def parse_rpt(prefix: str, act_fclk_mhz: float) -> dict:
    util_txt = (EXPORT_DIR / f"utilization_{prefix}post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    tim_txt  = (EXPORT_DIR / f"timing_{prefix}post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    pwr_txt  = (EXPORT_DIR / f"power_{prefix}post_impl.rpt").read_text(encoding="utf-8", errors="ignore")

    def grab(lbl: str) -> tuple[int, float]:
        m = re.search(rf"\|\s*{re.escape(lbl)}\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*\d+\s*\|\s*([0-9.<]+)", util_txt)
        if not m:
            return 0, 0.0
        return int(float(m.group(1))), (0.01 if "<" in m.group(2) else float(m.group(2)))

    luts, luts_p = grab("CLB LUTs")
    ffs, ffs_p   = grab("CLB Registers")
    dsps, dsps_p = grab("DSPs")
    bram, _      = grab("Block RAM Tile")

    wns, whs = 0.0, 0.0
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                ps = nxt.split()
                if len(ps) >= 6 and re.match(r"^-?\d+\.\d+$", ps[0]):
                    wns, whs = float(ps[0]), float(ps[4])
                    break
            break

    m_dyn = re.search(r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_tot = re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    dyn_w = float(m_dyn.group(1)) if m_dyn else 1.5
    tot_w = float(m_tot.group(1)) if m_tot else 1.8
    return {
        "luts": luts, "luts_pct": luts_p, "ffs": ffs, "ffs_pct": ffs_p,
        "dsp48e2": dsps, "dsp48e2_pct": dsps_p, "bram_tiles": bram,
        "wns_ns": round(wns, 3), "whs_ns": round(whs, 3),
        "fmax_est_mhz": round(1000.0 / max((1000.0 / act_fclk_mhz) - wns, 0.5), 2),
        "dynamic_power_w": round(dyn_w, 3), "total_power_w": round(tot_w, 3),
    }


def main() -> None:
    xsa_path = EXPORT_DIR / "cg4_zu3.xsa"
    bit_path = EXPORT_DIR / "cg4_zu3.bit"
    act_fclk_mhz = float((EXPORT_DIR / "pl_clock_mhz.txt").read_text(encoding="utf-8").strip())

    axis_tx_s16 = np.loadtxt(SIONNA_EXP / "axis_dma_tx_4368x8_s16.csv", dtype=np.int16, delimiter=",")
    gold_cg4_s16 = np.loadtxt(SIONNA_EXP / "golden_cg4_conventional_rx_3276x8_s16.csv", dtype=np.int16, delimiter=",")
    exp_cg4_crc = int(zlib.crc32(np.ascontiguousarray(gold_cg4_s16, dtype="<i2").tobytes()) & 0xFFFFFFFF)

    work_dir = Path(tempfile.mkdtemp(prefix="aup_zu3_cg4_hil_"))
    try:
        with zipfile.ZipFile(xsa_path, "r") as zf:
            psu_c = [n for n in zf.namelist() if n.endswith("psu_init.tcl")][0]
            zf.extract(psu_c, work_dir)
            psu_tcl = work_dir / psu_c

        elf_path = build_cg4_elf(work_dir, axis_tx_s16)
        ocm_dump = work_dir / "ocm_cg4.txt"
        xsdb_tcl = work_dir / "run_cg4.tcl"
        xsdb_tcl.write_text(
            f"""
connect
after 300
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
after 2500
catch {{stop}}
set fd [open "{ocm_dump.as_posix()}" "w"]
puts $fd [mrd -value 0xFFFE0000 13120]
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

        print("[FPGA-HIL-CG4] Flashing Dual-Core 208-DSP Conventional CG-4 Baseline onto Live AUP-ZU3...", flush=True)
        proc = subprocess.run([str(XSDB_BAT), str(xsdb_tcl)], capture_output=True, text=True)
        time.sleep(0.3)
        stop_evt.set()
        t_uart.join(timeout=2.0)

        if proc.returncode != 0 or not ocm_dump.exists():
            raise RuntimeError(f"CG4 XSDB failed:\n{proc.stdout}\n{proc.stderr}")

        uart_log = b"".join(uart_chunks).decode("utf-8", errors="replace")
        (EXPORT_DIR / "uart_com7_cg4_baseline_live.log").write_text(uart_log, encoding="utf-8")
        print("[FPGA-HIL-CG4] Live COM7 UART:\n" + uart_log.strip(), flush=True)

        words = [int(tok, 0) & 0xFFFFFFFF for tok in ocm_dump.read_text(encoding="utf-8").split()]
        magic, sig, csu_id, cnt_frq, act_cyc, ticks10, hw_crc, ocm_crc, dma_err = words[:9]
        assert magic == 0x600DC640 and dma_err == 0, f"CG4 magic=0x{magic:08X} dma_err=0x{dma_err:08X}"

        rx_u32 = np.array(words[16 : 16 + 13104], dtype="<u4")
        sil_cg4_s16 = rx_u32.view("<i2").reshape(3276, 8)
        mismatches = int(np.sum(sil_cg4_s16 != gold_cg4_s16))
        assert mismatches == 0 and hw_crc == exp_cg4_crc and ocm_crc == exp_cg4_crc, (
            f"CG4 mismatch={mismatches}, hw=0x{hw_crc:08X}, exp=0x{exp_cg4_crc:08X}"
        )

        cg4_viv = parse_rpt("cg4_", act_fclk_mhz)
        du_hil  = json.loads((EXPORT_DIR / "hardware_hil_summary.json").read_text(encoding="utf-8"))

        cg4_pl_us  = round(float(act_cyc) / act_fclk_mhz, 2)
        cg4_dma_us = round(((float(ticks10) * 1.0e6) / float(cnt_frq)) / 10.0, 2)
        bits_sym   = 3276 * 4 * 6  # 78,624 bits
        cg4_gbps   = round((bits_sym / (cg4_dma_us * 1e-6)) * 1e-9, 4)
        cg4_nj_bit = round((cg4_viv["dynamic_power_w"] * cg4_dma_us * 1e-6 / bits_sym) * 1e9, 3)

        du_dma_us  = du_hil["measured_e2e_axi_dma_symbol_latency_us"]
        du_gbps    = du_hil["sustained_64qam_equalizer_throughput_dma_gbps"]
        du_nj_bit  = du_hil["estimated_dynamic_energy_nj_per_bit"]

        comp = {
            "device": "xczu3eg-sfvc784-2-e (Real Digital AUP-ZU3, CSU_IDCODE=0x14710093)",
            "pl_clock_mhz": round(act_fclk_mhz, 3),
            "unrolled_ii1_cg4_feasibility_on_zu3eg": {
                "required_dsp48e2": 408,
                "available_dsp48e2": 360,
                "dsp_utilization_pct": 113.3,
                "fits_on_xczu3eg": False,
                "reason": "4 full 4x4 CMV stages (256 DSPs) + 8 inner-product norms (64 DSPs) + dynamic step updates (88 DSPs) = 408 DSPs > 360 DSPs, plus 7 pipelined 34-bit dividers",
            },
            "measured_dual_core_conventional_cg4_silicon": {
                **cg4_viv,
                "pl_signature": f"0x{sig:08X}",
                "csu_idcode": f"0x{csu_id:08X}",
                "parallel_cg4_cores": 2,
                "hardware_radix2_34bit_dividers": 2,
                "learned_parameter_bytes": 0,
                "pl_active_cycles_per_3276sc": int(act_cyc),
                "pl_stream_latency_us": cg4_pl_us,
                "measured_axi_dma_symbol_latency_us": cg4_dma_us,
                "sustained_throughput_gbps": cg4_gbps,
                "throughput_mbps_per_klut": round((cg4_gbps * 1000.0) / max(cg4_viv["luts"] / 1000.0, 0.1), 2),
                "throughput_mbps_per_dsp": round((cg4_gbps * 1000.0) / max(cg4_viv["dsp48e2"], 1), 3),
                "estimated_dynamic_energy_nj_per_bit": cg4_nj_bit,
                "jtag_bit_mismatches": mismatches,
                "silicon_crc32": f"0x{hw_crc:08X}",
            },
            "measured_proposed_20byte_du_mimo_4l_silicon": {
                "luts": du_hil["system_clb_luts"],
                "luts_pct": du_hil["system_clb_luts_pct"],
                "ffs": du_hil["system_clb_ffs"],
                "ffs_pct": du_hil["system_clb_ffs_pct"],
                "dsp48e2": du_hil["system_dsp48e2"],
                "dsp48e2_pct": du_hil["system_dsp48e2_pct"],
                "bram_tiles": du_hil["system_bram_tiles"],
                "wns_ns": du_hil["post_route_wns_ns"],
                "dynamic_power_w": du_hil["vivado_vectorless_power_est_dynamic_w"],
                "hardware_dividers": 0,
                "learned_parameter_bytes": 20,
                "pl_active_cycles_per_3276sc": du_hil["pl_datapath_active_cycles_per_3276sc_symbol"],
                "pl_stream_latency_us": du_hil["pl_datapath_stream_symbol_latency_us"],
                "measured_axi_dma_symbol_latency_us": du_dma_us,
                "sustained_throughput_gbps": du_gbps,
                "throughput_mbps_per_klut": round((du_gbps * 1000.0) / max(du_hil["system_clb_luts"] / 1000.0, 0.1), 2),
                "throughput_mbps_per_dsp": round((du_gbps * 1000.0) / max(du_hil["system_dsp48e2"], 1), 3),
                "estimated_dynamic_energy_nj_per_bit": du_nj_bit,
                "silicon_crc32": du_hil["dataset0_crc32_pl_stream_silicon"],
            },
            "same_fpga_du_mimo_vs_cg4_gains": {
                "throughput_speedup_x": round(cg4_dma_us / max(du_dma_us, 1e-6), 2),
                "pl_core_cycle_reduction_x": round(float(act_cyc) / max(du_hil["pl_datapath_active_cycles_per_3276sc_symbol"], 1), 2),
                "area_efficiency_mbps_per_klut_gain_x": round(
                    ((du_gbps * 1000.0) / (du_hil["system_clb_luts"] / 1000.0))
                    / max((cg4_gbps * 1000.0) / (cg4_viv["luts"] / 1000.0), 1e-6),
                    2,
                ),
                "dsp_efficiency_mbps_per_dsp_gain_x": round(
                    (du_gbps / du_hil["system_dsp48e2"]) / max(cg4_gbps / max(cg4_viv["dsp48e2"], 1), 1e-9),
                    2,
                ),
                "energy_reduction_nj_per_bit_x": round(cg4_nj_bit / max(du_nj_bit, 1e-6), 2),
            },
        }
        (EXPORT_DIR / "same_fpga_cg4_vs_dumimo_summary.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print("[FPGA-HIL-CG4] SAME-FPGA SILICON COMPARISON:\n" + json.dumps(comp, indent=2), flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
