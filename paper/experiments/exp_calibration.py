"""Calibration of the arithmetic cost on this machine (paper, Section 3.3 / Results a).

Two measurements:
  1. processor arithmetic: latency and throughput of ONE 64-bit add and multiply (C -O2),
     repeated REPEATS times (greenbox.calibration.compile_pure / run_pure);
  2. implementation cost: t = t0 + t_add*a + t_mult*b fitted on 40 polynomials of known (a, b),
     with a 95 % bootstrap interval of rho, for Python, NumPy and C -O0/-O2
     (teste_multiplicacao/calibracao_por_linguagem.py).

    python paper/experiments/exp_calibration.py --machine windows
"""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
from pathlib import Path

from common import c_compiler, save

REPEATS = 5


def processor_arithmetic(cc):
    from greenbox.calibration import compile_pure, run_pure

    with tempfile.TemporaryDirectory() as d:
        exe = compile_pure(Path(d) / ("pure.exe" if os.name == "nt" else "pure"), cc)
        runs = [run_pure(exe, f"C {cc} -O2") for _ in range(REPEATS)]

    def summary(kind, op):
        v = [r[kind][op] for r in runs]
        return {"median_ns": statistics.median(v), "min_ns": min(v), "max_ns": max(v), "runs": v}

    out = {k: {op: summary(k, op) for op in ("add", "mult")} for k in ("latency", "throughput")}
    for k in out:
        out[k]["rho"] = out[k]["mult"]["median_ns"] / out[k]["add"]["median_ns"]
    return out


def implementations():
    import calibracao_por_linguagem as cal

    sts = cal.structures()
    steps = {"Python (CPython)": lambda: cal.engine_python(sts, True),
             "NumPy (vectorised over samples)": lambda: cal.engine_numpy(sts),
             "C -O0": lambda: cal.engine_c(sts, "-O0"),
             "C -O2": lambda: cal.engine_c(sts, "-O2")}
    out = {}
    for name, f in steps.items():
        print("timing:", name, flush=True)
        r = cal.fit(f())
        out[name] = {k: (list(map(float, v)) if isinstance(v, (list, tuple)) and k != "points" else v)
                     for k, v in r.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    cc = c_compiler()
    proc = processor_arithmetic(cc)
    print(f"latency  add {proc['latency']['add']['median_ns']:.3f} ns  mult {proc['latency']['mult']['median_ns']:.3f} ns"
          f"  rho {proc['latency']['rho']:.3f}")
    print(f"through. add {proc['throughput']['add']['median_ns']:.3f} ns  mult {proc['throughput']['mult']['median_ns']:.3f} ns"
          f"  rho {proc['throughput']['rho']:.3f}")
    impl = implementations()
    for k, r in impl.items():
        print(f"{k:34s} t_add {r['t_add_ns']:8.3f}  t_mult {r['t_mult_ns']:8.3f}  rho {r['rho']:5.2f} "
              f"[{r['rho_ci95'][0]:.2f}, {r['rho_ci95'][1]:.2f}]  R2 {r['r2']:.3f}")
    save(a.machine, "calibration", {"compiler": cc, "processor": proc, "implementations": impl})


if __name__ == "__main__":
    main()
