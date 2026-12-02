"""Soft-core processor, cycle-exact (paper, Results: calibration and arithmetic).

The emulated microcontrollers of exp_mcu.py count executed instructions. Here the processor is a real one, the
AMD MicroBlaze-V (RISC-V) soft core, simulated at register-transfer level (Vivado behavioural simulation, xsim),
so every number is an exact clock count of the hardware description; no board is needed. The system
(fpga/sim.tcl) is the CPU with 128 KB of local memory (LMB block RAM, one-cycle access) and a reset; the
testbench (fpga/tb.v) prints the clock cycle at which the program writes to a peripheral address (a mark before
and after each timed call; the constant cost of the marks cancels in the differences below). The CPU's own
counters are left out of the core: with them the simulation is about 50 times slower. Processor configurations:

  RV32I    no multiplier: integer multiplication and both floating-point precisions in software;
  RV32IM   hardware integer multiply/divide, floating point in software;
  RV32IMF  plus the single-precision FPU: float32 in hardware, float64 in software.

As in exp_mcu.py:
  1. calibration: chains of dependent additions and multiplications (32- and 64-bit) compiled with the RISC-V
     GNU toolchain (gcc -O2); cycles per operation (chains of 120 minus 40 operations), minus the loop overhead;
  2. every model of the NARX benchmarks (Standard and Green, as selected in benchmarks.json) is compiled to
     straight-line C and simulated in free run for SIM_K samples (run(lag + K) minus run(lag)); cycles per
     sample are compared with the predicted complexity a + rho b (fit per configuration and precision);
  3. the Green identification is repeated with each measured rho and compared with rho = 1 (operation count).

    python paper/experiments/exp_fpga.py --machine windows        (about an hour with 5 parallel simulations)
Environment: VIVADO_BIN (default D:/Xilinx/2026.1/Vivado/bin), RISCV_GCC_BIN (default D:/Xilinx/2026.1/gnu/riscv/nt/bin),
XILINXD_LICENSE_FILE (default ~/.Xilinx/Xilinx_basic_only.lic if present), FPGA_WORK (Vivado projects, default temp).
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import HERE, METHODS, examples, load, save
from exp_mcu import CAL_C, PRECISIONS, model_c

FPGA = HERE / "fpga"
CONFIGS = {  # C_USE_MULDIV, C_USE_FPU of the core; -march, -mabi of the compiler
    "RV32I": {"muldiv": 0, "fpu": 0, "march": "rv32i", "mabi": "ilp32"},
    "RV32IM": {"muldiv": 1, "fpu": 0, "march": "rv32im", "mabi": "ilp32"},
    "RV32IMF": {"muldiv": 1, "fpu": 1, "march": "rv32imf_zicsr", "mabi": "ilp32f"},
}
CAL_N = (40, 120)  # chain lengths; their difference gives cycles per operation
SIM_K = 20  # free-run samples per model (the simulation runs at a few thousand cycles per second)
MEM_BYTES = 0x20000 - 0x2000  # program and data below the 8 KB stack
OUT = 0x44A00000  # testbench output register

MAIN_C = r"""
static void mark(void){ *(volatile unsigned*)(OUTADDR + 8) = 0; }  /* the testbench prints the clock cycle */
DECLS
volatile double sink;
static void time1(FN f, int n){ mark(); sink = f(n); mark(); }
int main(void){
CALLS
  return 0; }
"""


def tool(name):
    d = Path(os.environ.get("RISCV_GCC_BIN", "D:/Xilinx/2026.1/gnu/riscv/nt/bin"))
    return str(d / f"riscv64-unknown-elf-{name}.exe" if os.name == "nt" else d / f"riscv64-unknown-elf-{name}")


def xenv():
    # Vivado runs its scripts from the current directory
    env = {k: v for k, v in os.environ.items() if k.upper() != "NODEFAULTCURRENTDIRECTORYINEXEPATH"}
    lic = Path.home() / ".Xilinx" / "Xilinx_basic_only.lic"
    if not any(k.upper() == "XILINXD_LICENSE_FILE" for k in env) and lic.exists():
        env["XILINXD_LICENSE_FILE"] = str(lic)
    return env


def vivado_bin(name):
    d = Path(os.environ.get("VIVADO_BIN", "D:/Xilinx/2026.1/Vivado/bin"))
    return str(d / (f"{name}.bat" if os.name == "nt" else name))


def build(units, cfg, work, name):
    """Compile C units (with the start-up code) for the configuration; return the ELF path."""
    c = CONFIGS[cfg]
    srcs = []
    for i, src in enumerate(units):
        p = work / f"{name}_{i}.c"
        p.write_text(src)
        srcs.append(str(p))
    elf = work / f"{name}.elf"
    flags = [f"-march={c['march']}", f"-mabi={c['mabi']}"] + (["-DFPU"] if c["fpu"] else [])
    subprocess.run([tool("gcc"), "-O2", *flags, "-ffreestanding", "-nostdlib", "-nostartfiles", "-T", str(FPGA / "link.ld"),
                    "-Wl,--no-warn-rwx-segments", "-Wl,--build-id=none", str(FPGA / "crt0.S"), *srcs, "-lgcc", "-o", str(elf)], check=True)
    end = int(next(ln.split()[0] for ln in subprocess.run([tool("nm"), str(elf)], capture_output=True, text=True,
                                                            check=True).stdout.splitlines() if ln.endswith(" _end")), 16)
    if end > MEM_BYTES:
        raise RuntimeError(f"{name}: program and data ({end} bytes) do not fit in the local memory")
    return elf


def xsim_dir(cfg, root):
    return root / cfg / "mbv.sim" / "sim_1" / "behav" / "xsim"


def elaborate(cfg, root, work):
    """Create the block design for the configuration and compile/elaborate it (once; reused across runs)."""
    d = xsim_dir(cfg, root)
    if (d / "xsim.dir" / "tb_behav").exists() and (d / "d_lmb_bram_0.mem").exists():
        return
    elf = build(["int main(void){ return 0; }\n"], cfg, work, f"boot_{cfg}")
    c = CONFIGS[cfg]
    t0 = time.time()
    r = subprocess.run([vivado_bin("vivado"), "-mode", "batch", "-nojournal", "-nolog", "-source", str(FPGA / "sim.tcl"),
                        "-tclargs", str(root / cfg).replace("\\", "/"), str(c["muldiv"]), str(c["fpu"]),
                        str(elf).replace("\\", "/")], env=xenv(), capture_output=True, text=True)
    (root / f"{cfg}.log").write_text(r.stdout + r.stderr)
    if r.returncode or not (d / "xsim.dir" / "tb_behav").exists():
        raise RuntimeError(f"Vivado failed for {cfg}:\n" + "\n".join(ln for ln in r.stdout.splitlines() if "ERROR" in ln))
    print(f"{cfg}: system built and elaborated in {time.time() - t0:.0f} s", flush=True)


def simulate(cfg, root, elf, slot=0):
    """Load the ELF into the block RAM (memory initialisation file read by the simulation model) and run it in
    a copy of the elaborated simulation (one per parallel slot). Returns the cycles of every timed call."""
    d = xsim_dir(cfg, root)
    if slot:
        src, d = d, d.with_name(f"xsim_{slot}")
        if not (d / "xsim.dir").exists():
            shutil.copytree(src, d, dirs_exist_ok=True)
    binf = elf.with_suffix(".bin")
    subprocess.run([tool("objcopy"), "-O", "binary", str(elf), str(binf)], check=True)
    b = binf.read_bytes()
    b += bytes(-len(b) % 4)
    words = (f"{int.from_bytes(b[i:i + 4], 'little'):08X}" for i in range(0, len(b), 4))
    (d / "d_lmb_bram_0.mem").write_text("@00000000\n" + "\n".join(words) + "\n")
    t0 = time.time()
    r = subprocess.run([vivado_bin("xsim"), "tb_behav", "-R"], cwd=d, env=xenv(), capture_output=True, text=True)
    marks = [int(m) for m in re.findall(r"^MARK (\d+)", r.stdout, re.M)]
    vals = [b - a for a, b in zip(marks[::2], marks[1::2])]
    done = re.search(r"^DONE (\d+)", r.stdout, re.M)
    if not done:
        raise RuntimeError(f"simulation of {elf.name} did not finish:\n{r.stdout[-2000:]}")
    return vals, int(done.group(1)), time.time() - t0


def program(units, items, ctype):
    """main(): times f(n) for every (function, n) in items, writing the cycle count of each call."""
    decls = "typedef double (*FN)(int);\n" + "".join(f"double {f}(int);\n" for f in dict.fromkeys(f for f, _ in items))
    calls = "".join(f"  time1({f}, {n});\n" for f, n in items)
    main = MAIN_C.replace("OUTADDR", hex(OUT)).replace("DECLS", decls).replace("CALLS", calls)
    return units + [main]


def wrap(src, tag, ctype):
    """Give the globals of one generated unit a unique name and a double-returning entry point."""
    pre = "".join(f"#define {s} {s}_{tag}\n" for s in ("run", "u", "y", "y0"))
    return pre + src + f"#undef run\ndouble run_{tag}_d(int n){{ return (double)run_{tag}(n); }}\n"


def calibrate(cfg, pname, root, work, slot=0):
    ctype = PRECISIONS[pname]
    cal = CAL_C.replace("REAL", ctype).replace("chain_", f"chain_{pname}_")
    cal += "".join(f"double d_{op}_{pname}(int n){{ return (double)chain_{pname}_{op}(n); }}\n" for op in ("add", "mul", "nop"))
    items = [(f"d_{op}_{pname}", n) for op in ("add", "mul", "nop") for n in CAL_N]
    vals, _, sec = simulate(cfg, root, build(program([cal], items, ctype), cfg, work, f"cal_{cfg}_{pname}"), slot)
    per = {op: (vals[2 * i + 1] - vals[2 * i]) / (CAL_N[1] - CAL_N[0]) for i, op in enumerate(("add", "mul", "nop"))}
    t_add, t_mul = per["add"] - per["nop"], per["mul"] - per["nop"]
    print(f"{cfg:8s} {pname}: add {t_add:7.1f}  mult {t_mul:7.1f} cycles  rho {t_mul / t_add:.2f}  ({sec:.0f} s)", flush=True)
    return {"t_add": t_add, "t_mult": t_mul, "rho": t_mul / t_add, "loop": per["nop"]}


def measure_model(cfg, pname, root, work, m, data, tag, slot=0):
    """Cycles per sample of the free-run simulation of one model: run(lag + K) minus run(lag) (no sample), / K."""
    ctype = PRECISIONS[pname]
    _, lag = model_c(m["codes"], m["theta"], ctype, data[2], data[3], 1)
    src, _ = model_c(m["codes"], m["theta"], ctype, data[2], data[3], lag + SIM_K)
    items = [("run_m_d", lag), ("run_m_d", lag + SIM_K)]
    vals, cyc, sec = simulate(cfg, root, build(program([wrap(src, "m", ctype)], items, ctype), cfg, work, tag), slot)
    return (vals[1] - vals[0]) / SIM_K, cyc, sec


class Pool:
    """Parallel simulations, each in its own copy of the elaborated design (slot)."""

    def __init__(self, n):
        self.ex = ThreadPoolExecutor(n)
        self.slots = queue.Queue()
        for k in range(1, n + 1):
            self.slots.put(k)

    def submit(self, fn, *args):
        def job():
            k = self.slots.get()
            try:
                return fn(*args, slot=k)
            finally:
                self.slots.put(k)
        return self.ex.submit(job)


def fit(pts):
    pr, me = np.array([p["pred"] for p in pts]), np.array([p["cycles"] for p in pts])
    A = np.column_stack([np.ones_like(pr), pr])
    coef = np.linalg.lstsq(A, me, rcond=None)[0]
    res = me - A @ coef
    return {"slope": float(coef[1]), "intercept": float(coef[0]), "r2": float(1 - res @ res / np.sum((me - me.mean()) ** 2)),
            "n": len(pts)}


def selection(rhos, exs):
    """Green choice with each measured rho vs the operation count (rho = 1), for every benchmark."""
    from exp_rho import identify

    sel = {"rho": rhos, "benchmarks": {}}
    for key, name, ex, data in exs:
        base = identify(data, 1.0)
        row = {}
        for tp, rho in rhos.items():
            res = base if abs(rho - 1) < 1e-9 else identify(data, rho)
            ch = [{"method": w, "rho1": base[w][1], "calibrated": res[w][1]} for w in METHODS if res[w][0] != base[w][0]]
            row[tp] = {"n_changed": len(ch), "changed": ch}
            print(f"{key:20s} {tp:20s} rho {rho:6.2f}: different model for {len(ch)}/{len(METHODS)} methods", flush=True)
        sel["benchmarks"][key] = row
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel simulations")
    ap.add_argument("--no-selection", action="store_true", help="skip the Green identification with each rho")
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    bench = load(a.machine, "benchmarks")
    root = Path(os.environ.get("FPGA_WORK") or Path(tempfile.gettempdir()) / "greenbox_fpga")
    root.mkdir(parents=True, exist_ok=True)
    out = {"system": "AMD MicroBlaze-V (microblaze_riscv 1.0), 128 KB LMB block RAM, Vivado behavioural simulation (xsim)",
           "configs": {c: {k: CONFIGS[c][k] for k in ("muldiv", "fpu", "march", "mabi")} for c in cfgs},
           "sim_k": SIM_K, "cal_n": CAL_N, "targets": {}, "benchmarks": {}, "fit": {}}
    t_start = time.time()
    tps = [(cfg, p) for cfg in cfgs for p in PRECISIONS]
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        with ThreadPoolExecutor(len(cfgs)) as ex:
            list(ex.map(lambda c: elaborate(c, root, work), cfgs))
        pool = Pool(a.jobs)
        cal = {tp: pool.submit(calibrate, *tp, root, work) for tp in tps}
        for cfg, p in tps:
            out["targets"].setdefault(cfg, {})[p] = cal[cfg, p].result()
        exs = examples()
        jobs = {}
        for key, name, ex, data in exs:
            seen = set()
            for i, m in enumerate(bench["benchmarks"][key]["runs"]["latency"]["models"]):
                k = tuple(sorted(m["terms"]))
                if k in seen:
                    continue
                seen.add(k)
                for cfg, p in tps:
                    jobs[key, i, cfg, p] = pool.submit(measure_model, cfg, p, root, work, m, data, f"m_{key}_{i}_{cfg}_{p}")
        if not a.no_selection:  # runs in this thread while the simulations run
            out["selection"] = selection({f"{cfg}, {p}": out["targets"][cfg][p]["rho"] for cfg, p in tps}, exs)
        for key, name, ex, data in exs:
            ref = bench["benchmarks"][key]["runs"]["latency"]["models"]
            pts = {}
            for cfg, p in tps:
                c = out["targets"][cfg][p]
                rows = []
                for (k2, i, c2, p2), fut in jobs.items():
                    if (k2, c2, p2) != (key, cfg, p):
                        continue
                    m = ref[i]
                    cyc, total, sec = fut.result()
                    rows.append({"kind": m["kind"], "method": m["method"], "n_terms": m["n_terms"], "n_add": m["n_add"],
                                 "n_mult": m["n_mult"], "pred": c["t_add"] * m["n_add"] + c["t_mult"] * m["n_mult"],
                                 "cycles": cyc})
                    print(f"{key:20s} {cfg:8s} {p} {m['name'][:14]:14s} a{m['n_add']:3d} b{m['n_mult']:3d}: "
                          f"{cyc:9.1f} cycles/sample, predicted {rows[-1]['pred']:9.1f} ({sec:.0f} s)", flush=True)
                pts[f"{cfg}, {p}"] = rows
            out["benchmarks"][key] = {"name": name, "prediction": pts}
        for cfg, p in tps:
            tp = f"{cfg}, {p}"
            out["fit"][tp] = fit([q for b in out["benchmarks"].values() for q in b["prediction"][tp]])
            print(f"predicted vs measured cycles, {tp}: {out['fit'][tp]}", flush=True)
    out["seconds"] = time.time() - t_start
    save(a.machine, "fpga", out)


if __name__ == "__main__":
    main()
