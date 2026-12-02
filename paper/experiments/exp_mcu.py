"""Microcontroller targets by emulation (paper, Results: calibration and arithmetic).

Many embedded processors have no double-precision floating-point unit: a Cortex-M3 (e.g. STM32F1) has no
floating-point unit at all, a Cortex-M4F (e.g. STM32F4) only a single-precision one. A model identified
in 64-bit floating point and deployed in 64-bit floating point on them runs its arithmetic in software.
This script measures that cost without hardware:

  1. calibration: chains of dependent additions and multiplications (32- and 64-bit) are compiled with the
     Arm GNU toolchain (arm-none-eabi-gcc -O2) for each core and executed in the Unicorn emulator; the
     number of executed instructions per operation, minus the loop overhead, is the cost of the operation;
  2. the NARX Green identification of every benchmark is repeated with each measured cost;
  3. every selected model (and the Standard model) is compiled to straight-line C for the core and
     simulated in free run in the emulator; executed instructions per sample are compared with the
     predicted complexity, and the models chosen with the core's cost with those of a plain operation count.

Executed instructions are a proxy for cycles: most Cortex-M instructions take one cycle, but flash wait
states, branches and the multi-cycle multiply of some cores are not modelled.

    ARM_GCC_BIN=<path to arm-none-eabi bin> python paper/experiments/exp_mcu.py --machine windows
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import METHODS, base_config, examples, load, save

TARGETS = {
    "Cortex-M3": ["-mcpu=cortex-m3", "-mthumb", "-mfloat-abi=soft"],
    "Cortex-M4F": ["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"],
}
PRECISIONS = {"float32": "float", "float64": "double"}
BASE = 0x08000000
STACK = 0x20010000
SIM_SAMPLES = (60, 160)  # two run lengths; their difference gives instructions per sample

CAL_C = r"""
typedef REAL T;
T chain_add(int n){ volatile T k0 = (T)1e-9; T k = k0, x = (T)1.25; for(int i=0;i<n;i++){ x = x + k; __asm__ volatile("" : "+r"(i)); } return x; }
T chain_mul(int n){ volatile T k0 = (T)1.0000001; T k = k0, x = (T)1.25; for(int i=0;i<n;i++){ x = x * k; __asm__ volatile("" : "+r"(i)); } return x; }
T chain_nop(int n){ volatile T k0 = (T)1.0; T x = k0; for(int i=0;i<n;i++){ __asm__ volatile("" : "+r"(i)); } return x; }
"""


def gcc():
    d = os.environ.get("ARM_GCC_BIN")
    exe = Path(d) / "arm-none-eabi-gcc" if d else shutil.which("arm-none-eabi-gcc")
    if not exe:
        raise RuntimeError("arm-none-eabi-gcc not found: set ARM_GCC_BIN to the bin folder of the Arm GNU toolchain")
    return str(exe)


def build(src, flags, workdir, name):
    """Compile C for the core and return (flat binary, {symbol: address})."""
    g = gcc()
    tool = lambda t: str(Path(g).with_name(Path(g).name.replace("gcc", t)))
    c, elf, binf = workdir / f"{name}.c", workdir / f"{name}.elf", workdir / f"{name}.bin"
    c.write_text(src)
    subprocess.run([g, "-O2", *flags, "-ffreestanding", "-nostdlib", "-nostartfiles", f"-Wl,-Ttext={BASE:#x}",
                    "-Wl,--entry=0", "-Wl,-Tbss=0x20004000", "-Wl,--no-warn-rwx-segments", str(c), "-lgcc", "-o", str(elf)], check=True,
                   capture_output=True)
    subprocess.run([tool("objcopy"), "-O", "binary", "-j", ".text", "-j", ".rodata", str(elf), str(binf)], check=True)
    syms = {}
    for line in subprocess.run([tool("nm"), str(elf)], capture_output=True, text=True, check=True).stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    return binf.read_bytes(), syms


class Core:
    """Unicorn Cortex-M with code at BASE and RAM for the stack; counts executed instructions."""

    def __init__(self, code, fpu):
        from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
        from unicorn.arm_const import UC_CPU_ARM_CORTEX_M4

        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        self.uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)  # the Thumb-2 instruction set of M3 and M4
        self.uc.mem_map(BASE, (len(code) // 4096 + 2) * 4096)
        self.uc.mem_write(BASE, code)
        self.uc.mem_map(0x20000000, 0x10000)
        self.uc.mem_map(0xE0000000, 0x100000)  # system control space
        if fpu:  # enable CP10/CP11 (CPACR) for the single-precision unit
            self.uc.mem_write(0xE000ED88, (0xF << 20).to_bytes(4, "little"))
        self.count = 0
        self.uc.hook_add(UC_HOOK_CODE, self._hook)

    def _hook(self, uc, addr, size, data):
        self.count += 1

    def call(self, addr, *args):
        from unicorn.arm_const import UC_ARM_REG_LR, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_SP

        regs = [UC_ARM_REG_R0, UC_ARM_REG_R1]
        for r, v in zip(regs, args):
            self.uc.reg_write(r, v)
        self.uc.reg_write(UC_ARM_REG_SP, STACK)
        ret = 0x20000100  # return into RAM: stop there
        self.uc.reg_write(UC_ARM_REG_LR, ret | 1)
        self.count = 0
        self.uc.emu_start(addr | 1, ret)
        return self.count


def calibrate(work):
    out = {}
    for tname, flags in TARGETS.items():
        for pname, ctype in PRECISIONS.items():
            code, syms = build(CAL_C.replace("REAL", ctype), flags, work, f"cal_{tname}_{pname}")
            core = Core(code, "fpu" in " ".join(flags))
            per = {}
            for op in ("add", "mul", "nop"):
                n1, n2 = 200, 600
                c1, c2 = core.call(syms[f"chain_{op}"], n1), core.call(syms[f"chain_{op}"], n2)
                per[op] = (c2 - c1) / (n2 - n1)
            t_add, t_mul = per["add"] - per["nop"], per["mul"] - per["nop"]
            out[f"{tname}, {pname}"] = {"t_add": t_add, "t_mult": t_mul, "rho": t_mul / t_add}
            print(f"{tname:10s} {pname}: add {t_add:6.1f}  mult {t_mul:6.1f} instructions  rho {t_mul / t_add:.2f}",
                  flush=True)
    return out


def model_c(codes, theta, ctype, u, y0, n):
    """Straight-line free-run simulation of one model in C (y history kept in a ring-free array)."""
    terms = [[(int(c) // 1000, int(c) % 1000) for c in row if c] for row in codes]
    lag = max([lg for t in terms for _, lg in t] or [1])
    expr = []
    for th, fac in zip(theta, terms):
        f = "".join(f"*{'y' if s == 1 else 'u'}[k-{lg}]" for s, lg in fac)
        expr.append(f"({ctype}){float(th)!r}{f}")
    body = " + ".join(expr) or "0"
    ua = ",".join(repr(float(v)) for v in u[:n])
    ya = ",".join(repr(float(v)) for v in y0[:lag])
    return (f"typedef {ctype} T; static const T u[{n}] = {{{ua}}}; static const T y0[{lag}] = {{{ya}}};\n"
            f"T y[{n}];\nT run(int n){{ for(int k=0;k<{lag};k++) y[k]=y0[k];\n"
            f"  for(int k={lag};k<n;k++){{ y[k] = {body}; }} return y[n-1]; }}\n"), lag


def count_model(m, data, tname, ctype, work, tag):
    u, y = data[2], data[3]
    src, lag = model_c(m["codes"], m["theta"], ctype, u, y, SIM_SAMPLES[1])
    flags = TARGETS[tname]
    code, syms = build(src, flags, work, tag)
    core = Core(code, "fpu" in " ".join(flags))
    # y lives in .bss after the code: map it in RAM by placing .bss at the stack region would be cleaner;
    # here y is addressed through the symbol, which the linker put after .rodata in the same image.
    a, b = (core.call(syms["run"], n) for n in SIM_SAMPLES)
    return (b - a) / (SIM_SAMPLES[1] - SIM_SAMPLES[0])


def main():
    from greenbox.pipeline import run

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    bench = load(a.machine, "benchmarks")
    out = {"targets": {}, "benchmarks": {}}
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        cal = calibrate(work)
        out["targets"] = cal
        for key, name, ex, data in examples():
            ref = bench["benchmarks"][key]["runs"]["latency"]["models"]
            fp = {m["method"]: m for m in ref if m["kind"] == "green"}
            rows = {}
            for tp, c in cal.items():
                tname, pname = tp.split(", ")
                if abs(c["rho"] - 1) < 0.05:
                    continue  # same choice as the floating-point calibration (Proposition 1)
                cfg = {**base_config("NARX"), "cost_model": "calibrated", "t_add_ns": c["t_add"],
                       "t_mult_ns": c["t_mult"], "run_standard": False}
                res = run(cfg, *data[:4], continuation=data[4])
                ctype = PRECISIONS[pname]
                diff = []
                for m in res["models"]:
                    r0 = fp[m["method"]]
                    if sorted(m["terms"]) == sorted(r0["terms"]):
                        continue
                    row = {"method": m["method"], "n_terms": m["n_terms"], "n_add": m["n_add"], "n_mult": m["n_mult"],
                           "val_r2": m["metrics"]["R2"], "fp_n_terms": r0["n_terms"], "fp_n_add": r0["n_add"],
                           "fp_n_mult": r0["n_mult"], "fp_val_r2": r0["val_r2"],
                           "pred": c["t_add"] * m["n_add"] + c["t_mult"] * m["n_mult"],
                           "fp_pred": c["t_add"] * r0["n_add"] + c["t_mult"] * r0["n_mult"]}
                    row["instr"] = count_model(m, data, tname, ctype, work, f"m_{key}_{m['method']}")
                    row["fp_instr"] = count_model(r0, data, tname, ctype, work, f"f_{key}_{m['method']}")
                    diff.append(row)
                    print(f"{key:20s} {tp:20s} {m['method']}: {m['n_terms']}t a{m['n_add']} b{m['n_mult']} "
                          f"{row['instr']:.0f} instr/sample | fp64-calibration choice {r0['n_terms']}t a{r0['n_add']} "
                          f"b{r0['n_mult']} {row['fp_instr']:.0f}", flush=True)
                rows[tp] = {"n_changed": len(diff), "changed": diff}
                print(f"{key:20s} {tp:20s} different model for {len(diff)}/{len(METHODS)} methods", flush=True)
            # predicted complexity vs executed instructions for the Standard and Green models (float64, M4F)
            pts = []
            c = cal["Cortex-M4F, float64"]
            seen = set()
            for m in ref:
                k = tuple(sorted(m["terms"]))
                if k in seen:
                    continue
                seen.add(k)
                pts.append({"pred": c["t_add"] * m["n_add"] + c["t_mult"] * m["n_mult"],
                            "instr": count_model(m, data, "Cortex-M4F", "double", work, f"p_{key}_{len(seen)}")})
            out["benchmarks"][key] = {"targets": rows, "prediction": pts}
    allp = [p for b in out["benchmarks"].values() for p in b["prediction"]]
    pr, me = np.array([p["pred"] for p in allp]), np.array([p["instr"] for p in allp])
    A = np.column_stack([np.ones_like(pr), pr])
    coef = np.linalg.lstsq(A, me, rcond=None)[0]
    res = me - A @ coef
    out["fit"] = {"slope": float(coef[1]), "intercept": float(coef[0]),
                  "r2": float(1 - res @ res / np.sum((me - me.mean()) ** 2))}
    print("predicted vs executed instructions (M4F, float64):", out["fit"], flush=True)
    save(a.machine, "mcu", out)


if __name__ == "__main__":
    main()
