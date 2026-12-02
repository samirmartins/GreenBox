"""Measured run time of every identified model against its predicted complexity (paper, Results d).

Each Standard / Green model of benchmarks.json (latency-calibration run) is turned into straight-line
code that simulates it in free run over the validation input, in two implementations:
  C -O2   one generated C program per benchmark (gcc / clang), time per sample = median of REPEATS
  Python  one generated function per model, the same recursion in CPython
and the measured time is compared with the prediction t_add*n_add + t_mult*n_mult of the calibration
of that implementation (calibration.json).

    python paper/experiments/exp_runtime.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from common import c_compiler, examples, load, save

COST = "latency"
N_SAMPLES = 20000
REPEATS = 7
MIN_SECONDS = 0.05


def factor(code, lang):
    sig, lag = divmod(int(code), 1000)
    name = {1: "y", 2: "u"}[sig]
    return f"{name}[k-{lag}]" if lag else f"{name}[k]"


def expression(codes, theta, lang):
    parts = []
    for row, th in zip(codes, theta):
        fs = [factor(c, lang) for c in row if c]
        parts.append("*".join([repr(float(th))] + fs))
    return " + ".join(parts) if parts else "0.0"


def unique_models(models):
    seen, out = set(), []
    for m in models:
        key = tuple(map(tuple, m["codes"]))
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def time_c(models, u, lag, cc):
    funcs, calls = [], []
    for i, m in enumerate(models):
        funcs.append(f"static double sim{i}(const double*u,double*y,int n){{double s=0;"
                     f"for(int k={lag};k<n;k++){{y[k]={expression(m['codes'], m['theta'], 'c')};s+=y[k];}}return s;}}")
        calls.append(f"sim{i}")
    src = r"""#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
typedef double (*F)(const double*,double*,int);
""" + "\n".join(funcs) + r"""
int main(int argc,char**argv){ F fs[]={""" + ",".join(calls) + r"""}; int n=""" + str(len(u)) + r""";
 double *u=malloc(n*sizeof(double)), *y=calloc(n,sizeof(double)); FILE*f=fopen(argv[1],"r");
 for(int k=0;k<n;k++) if(fscanf(f,"%lf",&u[k])!=1) return 2; fclose(f);
 volatile double sink=0;
 for(unsigned i=0;i<sizeof fs/sizeof fs[0];i++){ double v[""" + str(REPEATS) + r"""];
  for(int r=0;r<""" + str(REPEATS) + r""";r++){ long loops=0; double t0=now(),el;
   do{ for(int k=0;k<""" + str(lag) + r""";k++) y[k]=0; sink+=fs[i](u,y,n); loops++; el=now()-t0; }while(el<""" + str(MIN_SECONDS * 1e9) + r""");
   v[r]=el/(loops*(double)(n-""" + str(lag) + r"""));}
  for(int p=0;p<""" + str(REPEATS) + r""";p++)for(int q=p+1;q<""" + str(REPEATS) + r""";q++) if(v[q]<v[p]){double t=v[p];v[p]=v[q];v[q]=t;}
  printf("%.6f\n", v[""" + str(REPEATS // 2) + r"""]); }
 return sink==42.0; }
"""
    with tempfile.TemporaryDirectory() as d:
        c, exe, inp = Path(d) / "rt.c", Path(d) / ("rt.exe" if os.name == "nt" else "rt"), Path(d) / "u.txt"
        c.write_text(src)
        np.savetxt(inp, u)
        subprocess.run([cc, "-O2", str(c), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe), str(inp)], capture_output=True, text=True, check=True).stdout.split()
    return [float(t) for t in out]


def time_python(m, u, lag):
    src = (f"def sim(u, y, n):\n    for k in range({lag}, n):\n"
           f"        y[k] = {expression(m['codes'], m['theta'], 'py')}\n")
    ns = {}
    exec(src, ns)  # generated from the model's own term codes and coefficients
    sim, n = ns["sim"], len(u)
    ul = list(map(float, u))
    v = []
    for _ in range(5):
        loops, t0 = 0, time.perf_counter()
        while True:
            y = [0.0] * n
            sim(ul, y, n)
            loops += 1
            el = time.perf_counter() - t0
            if el >= 0.2:
                break
        v.append(el / (loops * (n - lag)) * 1e9)
    return statistics.median(v)


def fit_line(pred, meas):
    p, m = np.asarray(pred), np.asarray(meas)
    A = np.column_stack([np.ones_like(p), p])
    coef, *_ = np.linalg.lstsq(A, m, rcond=None)
    r = m - A @ coef
    r2 = 1 - r @ r / np.sum((m - m.mean()) ** 2)
    rank = float(np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(m)))[0, 1])
    return {"intercept_ns": float(coef[0]), "slope": float(coef[1]), "r2": float(r2), "spearman": rank}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    cc = c_compiler()
    cal = load(a.machine, "calibration")
    bench = load(a.machine, "benchmarks")
    impl = {"C -O2": cal["implementations"]["C -O2"], "Python": cal["implementations"]["Python (CPython)"]}
    proc = cal["processor"]["latency"]
    out = {"n_samples": N_SAMPLES, "benchmarks": {}}
    rows_all = []
    for key, name, ex, data in examples():
        models = unique_models(bench["benchmarks"][key]["runs"][COST]["models"])
        lag = max(max((c % 1000 for row in m["codes"] for c in row if c), default=1) for m in models)
        u = np.resize(np.asarray(data[2], dtype=float), N_SAMPLES)  # validation input, repeated to N_SAMPLES
        t_c = time_c(models, u, lag, cc)
        rows = []
        for m, tc in zip(models, t_c):
            tp = time_python(m, u, lag)
            row = {"name": m["name"], "n_terms": m["n_terms"], "n_add": m["n_add"], "n_mult": m["n_mult"],
                   "pred_processor_ns": proc["add"]["median_ns"] * m["n_add"] + proc["mult"]["median_ns"] * m["n_mult"],
                   "pred_c_ns": impl["C -O2"]["t_add_ns"] * m["n_add"] + impl["C -O2"]["t_mult_ns"] * m["n_mult"],
                   "pred_python_ns": impl["Python"]["t_add_ns"] * m["n_add"] + impl["Python"]["t_mult_ns"] * m["n_mult"],
                   "meas_c_ns": tc, "meas_python_ns": tp}
            rows.append(row)
            rows_all.append(row)
            print(f"{key:24s} {m['name'][:22]:22s} a={m['n_add']:3d} b={m['n_mult']:3d}  C {tc:7.2f} ns  Py {tp:8.1f} ns", flush=True)
        out["benchmarks"][key] = {"name": name, "models": rows}
    out["fit"] = {
        "C -O2 vs processor prediction": fit_line([r["pred_processor_ns"] for r in rows_all], [r["meas_c_ns"] for r in rows_all]),
        "C -O2 vs C calibration": fit_line([r["pred_c_ns"] for r in rows_all], [r["meas_c_ns"] for r in rows_all]),
        "Python vs Python calibration": fit_line([r["pred_python_ns"] for r in rows_all], [r["meas_python_ns"] for r in rows_all]),
    }
    for k, f in out["fit"].items():
        print(f"{k:32s} slope {f['slope']:.3f}  intercept {f['intercept_ns']:.2f} ns  R2 {f['r2']:.3f}  Spearman {f['spearman']:.3f}")
    save(a.machine, "runtime", out)


if __name__ == "__main__":
    main()
