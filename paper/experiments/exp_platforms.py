"""Arithmetics with a cost ratio rho clearly different from one (paper, Results: other arithmetics).

On floating-point hardware an addition and a multiplication cost the same (rho ~ 1), so the calibrated
cost selects the same models as a plain operation count. Software arithmetic is different. This script
calibrates, on the same processor, three software arithmetics:
  binary128   IEEE quadruple precision (__float128, C, libquadmath soft-float)
  decimal-200 / decimal-1000   arbitrary-precision decimal arithmetic with 200 / 1000 digits
              (Python decimal module, libmpdec)
with the latency method of exp_calibration.py (a chain of dependent operations, median of five runs; for decimal, a full-precision value times a short constant, as in a model whose parameters and inputs come from 64-bit floats).
For each arithmetic the whole Green identification is run with its measured t_add, t_mult; where the
chosen model differs from the one chosen with the 64-bit floating-point calibration, both models are
simulated in free run in that arithmetic and their measured time per sample is compared.

    python paper/experiments/exp_platforms.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse
import decimal
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from common import METHODS, base_config, c_compiler, examples, load, save

QUAD_C = r"""
#include <stdio.h>
#include <time.h>
#define N 20000000L
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
#define KEEP(x) __asm__ volatile("" : : "m"(x) : "memory")
static double lat(int mul){volatile double vk = mul ? 1.0000000001 : 1e-9; __float128 k = vk, x = 1; double t0 = now();
 if(mul) for(long i=0;i<N;i++){x=x*k;KEEP(x);} else for(long i=0;i<N;i++){x=x+k;KEEP(x);}
 double t=(now()-t0)/N; if((double)x==42.0) puts(""); return t;}
int main(void){ double w=1, t0=now(); while(now()-t0<5e8){ for(int i=0;i<1000000;i++){w*=1.0000000001;} }
 for(int r=0;r<5;r++) printf("%.6f %.6f\n", lat(0), lat(1)); return w==0; }
"""
DIGITS = (200, 1000)
SIM_SAMPLES = 1000  # samples of validation input simulated in each software arithmetic


def calibrate_quad():
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "q.c", Path(d) / "q.exe"
        src.write_text(QUAD_C)
        subprocess.run([c_compiler(), "-O2", str(src), "-o", str(exe)], check=True, capture_output=True)
        rows = [list(map(float, line.split())) for line in
                subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n") if line]
    return {"t_add_ns": statistics.median(r[0] for r in rows), "t_mult_ns": statistics.median(r[1] for r in rows)}


def calibrate_decimal(digits, n=100000):
    decimal.setcontext(decimal.Context(prec=digits))
    # the chain value x has full precision, the constant k is short: in a model most products involve a
    # parameter or an input that comes from a 64-bit float (about 17 digits), and in decimal arithmetic
    # the cost of a product depends on the length of its operands
    k = decimal.Decimal(repr(1 / 7))
    runs = []
    for _ in range(5):
        x = decimal.Decimal(1) / decimal.Decimal(3)
        t = time.perf_counter()
        for _ in range(n):
            x = x + k
        ta = (time.perf_counter() - t) / n
        x = decimal.Decimal(1) / decimal.Decimal(3)
        t = time.perf_counter()
        for _ in range(n):
            x = x * k
        tm = (time.perf_counter() - t) / n
        runs.append((ta * 1e9, tm * 1e9))
    return {"t_add_ns": statistics.median(r[0] for r in runs), "t_mult_ns": statistics.median(r[1] for r in runs)}


def simulate_decimal(codes, theta, u, y0, digits, n):
    """Free run of a polynomial model in decimal arithmetic; returns ns per sample."""
    decimal.setcontext(decimal.Context(prec=digits))
    D = decimal.Decimal
    th = [D(repr(float(t))) for t in theta]
    terms = [[(int(c) // 1000, int(c) % 1000) for c in row if c] for row in codes]
    lag = max([lg for t in terms for _, lg in t] or [1])
    n = min(n, len(u))
    uu = [D(repr(float(v))) for v in u[:n]]
    yy = [D(repr(float(v))) for v in y0[:lag]] + [D(0)] * (n - lag)
    t0 = time.perf_counter()
    for k in range(lag, n):
        acc = None
        for t, fac in zip(th, terms):
            v = t
            for sig, lg in fac:
                v = v * (yy[k - lg] if sig == 1 else uu[k - lg])
            acc = v if acc is None else acc + v
        yy[k] = acc
    return (time.perf_counter() - t0) / (n - lag) * 1e9


def main():
    from greenbox.pipeline import run

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    bench = load(a.machine, "benchmarks")
    arith = {}
    try:  # __float128 is not available in every compiler (e.g. clang on Apple ARM): then it is skipped
        arith["binary128 (soft-float)"] = calibrate_quad()
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"binary128 skipped: {exc}", flush=True)
    for d in DIGITS:
        arith[f"decimal, {d} digits"] = calibrate_decimal(d)
    for name, c in arith.items():
        c["rho"] = c["t_mult_ns"] / c["t_add_ns"]
        print(f"{name:24s} t+ {c['t_add_ns']:9.2f} ns  tx {c['t_mult_ns']:10.2f} ns  rho {c['rho']:.2f}", flush=True)
    out = {"arithmetics": arith, "methods": METHODS, "benchmarks": {}}
    for key, name, ex, data in examples():
        ref = {m["method"]: m for m in bench["benchmarks"][key]["runs"]["latency"]["models"] if m["kind"] == "green"}
        out["benchmarks"][key] = {}
        for an, c in arith.items():
            cfg = {**base_config("NARX"), "cost_model": "calibrated", "t_add_ns": c["t_add_ns"],
                   "t_mult_ns": c["t_mult_ns"], "run_standard": False}
            res = run(cfg, *data[:4], continuation=data[4])
            rows = []
            for m in res["models"]:
                r0 = ref[m["method"]]
                same = sorted(m["terms"]) == sorted(r0["terms"])
                row = {"method": m["method"], "same_as_fp64": same, "n_terms": m["n_terms"], "n_add": m["n_add"],
                       "n_mult": m["n_mult"], "val_r2": m["metrics"]["R2"],
                       "fp64_n_terms": r0["n_terms"], "fp64_n_add": r0["n_add"], "fp64_n_mult": r0["n_mult"],
                       "fp64_val_r2": r0["val_r2"],
                       "pred_ns": c["t_add_ns"] * m["n_add"] + c["t_mult_ns"] * m["n_mult"],
                       "fp64_pred_ns": c["t_add_ns"] * r0["n_add"] + c["t_mult_ns"] * r0["n_mult"]}
                if not same and an.startswith("decimal"):
                    digits = int(an.split(",")[1].split()[0])
                    u_va, y_va = data[2], data[3]
                    row["meas_ns"] = simulate_decimal(m["codes"], m["theta"], u_va, y_va, digits, SIM_SAMPLES)
                    row["fp64_meas_ns"] = simulate_decimal(r0["codes"], r0["theta"], u_va, y_va, digits, SIM_SAMPLES)
                rows.append(row)
            out["benchmarks"][key][an] = rows
            diff = [r for r in rows if not r["same_as_fp64"]]
            print(f"{key:20s} {an:24s} different model for {len(diff)}/{len(METHODS)} methods", flush=True)
            for r in diff:
                extra = (f"  measured {r['meas_ns'] / 1e3:.1f} vs {r['fp64_meas_ns'] / 1e3:.1f} us/sample"
                         if "meas_ns" in r else "")
                print(f"   {r['method']}: {r['n_terms']}t a{r['n_add']} b{r['n_mult']} R2 {r['val_r2']} | fp64 choice "
                      f"{r['fp64_n_terms']}t a{r['fp64_n_add']} b{r['fp64_n_mult']} R2 {r['fp64_val_r2']}{extra}", flush=True)
    save(a.machine, "platforms", out)


if __name__ == "__main__":
    main()
