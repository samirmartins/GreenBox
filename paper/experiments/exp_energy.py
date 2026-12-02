"""Energy per sample of Standard and Green models (paper, Results e).

Each Green model (one per decision method) is simulated in free run in a compiled
C loop (gcc/clang -O2, one core) for DURATION seconds; the processor energy is read before and after.
An idle run of the same program (sleeping for DURATION) right before every model run gives a paired
baseline, which cancels the drift of the background load, so

    dynamic power  dP = E_model / t_model - P_idle                       (W, one value per pair)
    energy per sample = median(dP) * median(t_model / samples)            (nJ)

The dynamic power of one busy core hardly depends on the model, while the idle power drifts by several
watts on a desktop; the median of dP times the (very stable) time per sample is therefore more robust
than the direct difference of energies, which is also stored (nj_per_sample_direct).

Energy sources:
  Windows  Intel RAPL through the "Energy Meter" performance counters (cumulative pWh, no admin rights);
           domain rapl_package0_pp0 (cores) and rapl_package0_pkg (whole package)
  macOS    `sudo powermetrics --samplers cpu_power` (CPU power, mW), integrated over the run
  other    not available: the script records the run times only

    python paper/experiments/exp_energy.py --machine windows   (after exp_benchmarks.py)
    sudo -v && python paper/experiments/exp_energy.py --machine mac
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from common import METHODS, c_compiler, examples, load, save
from exp_runtime import expression

COST = "latency"
DURATION = 10.0      # seconds per measurement
REPEATS = 5
PWH_TO_J = 3.6e-9


# ------------------------------------------------------------------ energy readers
class WindowsRAPL:
    name = "Intel RAPL via Windows Energy Meter counters"
    domains = ("rapl_package0_pp0", "rapl_package0_pkg")

    def read(self):
        paths = ",".join(f'"\\Energy Meter({d})\\Energy"' for d in self.domains)
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              f"(Get-Counter {paths}).CounterSamples | ForEach-Object {{ $_.CookedValue }}"],
                             capture_output=True, text=True, check=True).stdout.split()
        return {d: float(v) * PWH_TO_J for d, v in zip(self.domains, out)}

    def measure(self, cmd):
        e0 = self.read()
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        dt = time.perf_counter() - t0
        e1 = self.read()
        return {d: e1[d] - e0[d] for d in self.domains}, dt, res


class MacPowermetrics:
    name = "macOS powermetrics (CPU power)"
    domains = ("cpu",)

    def measure(self, cmd):
        n = int(DURATION) + 2
        pm = subprocess.Popen(["sudo", "-n", "powermetrics", "--samplers", "cpu_power", "-i", "1000", "-n", str(n)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.0)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        dt = time.perf_counter() - t0
        out, err = pm.communicate()
        if pm.returncode:
            raise RuntimeError(f"powermetrics failed (run `sudo -v` first): {err.strip()}")
        mw = [float(x) for x in re.findall(r"CPU Power:\s*([\d.]+)\s*mW", out)]
        return {"cpu": statistics.mean(mw[1:-1] or mw) * 1e-3 * dt}, dt, res


def energy_reader():
    if os.name == "nt":
        return WindowsRAPL()
    if sys.platform == "darwin":
        return MacPowermetrics()
    return None


# ------------------------------------------------------------------ program
def build(models, u, lag, cc, d):
    funcs = [f"static double sim{i}(const double*u,double*y,int n){{double s=0;"
             f"for(int k={lag};k<n;k++){{y[k]={expression(m['codes'], m['theta'], 'c')};s+=y[k];}}return s;}}"
             for i, m in enumerate(models)]
    src = r"""#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#define SLEEP(s) Sleep((DWORD)((s)*1000))
#else
#include <unistd.h>
#define SLEEP(s) usleep((useconds_t)((s)*1e6))
#endif
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef double (*F)(const double*,double*,int);
""" + "\n".join(funcs) + r"""
int main(int argc,char**argv){ F fs[]={""" + ",".join(f"sim{i}" for i in range(len(models))) + r"""};
 int n=""" + str(len(u)) + r""", m=atoi(argv[2]); double dur=atof(argv[3]);
 double *u=malloc(n*sizeof(double)), *y=calloc(n,sizeof(double)); FILE*f=fopen(argv[1],"r");
 for(int k=0;k<n;k++) if(fscanf(f,"%lf",&u[k])!=1) return 2; fclose(f);
 if(m<0){ SLEEP(dur); printf("0\n"); return 0; }
 volatile double sink=0; long long loops=0; double t0=now();  /* 64-bit: > 2^31 samples in 10 s */
 do{ for(int k=0;k<""" + str(lag) + r""";k++) y[k]=0; sink+=fs[m](u,y,n); loops++; }while(now()-t0<dur);
 printf("%lld\n", loops*(long long)(n-""" + str(lag) + r""")); return sink==42.0; }
"""
    c, exe, inp = Path(d) / "en.c", Path(d) / ("en.exe" if os.name == "nt" else "en"), Path(d) / "u.txt"
    c.write_text(src)
    np.savetxt(inp, u)
    subprocess.run([cc, "-O2", str(c), "-o", str(exe)], check=True)
    return exe, inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--duration", type=float, default=DURATION)
    a = ap.parse_args()
    reader = energy_reader()
    if reader is None:
        save(a.machine, "energy", {"available": False, "reason": "no energy counters on this platform"})
        return
    cc = c_compiler()
    bench = load(a.machine, "benchmarks")
    out = {"available": True, "source": reader.name, "duration_s": a.duration, "repeats": REPEATS, "benchmarks": {}}
    for key, name, ex, data in examples():
        allm = bench["benchmarks"][key]["runs"][COST]["models"]
        green = [m for w in METHODS for m in allm if m["kind"] == "green" and m["method"] == w]
        models = []  # distinct structures, measured once each
        for m in green:
            if not any(m["codes"] == u["codes"] for u in models):
                models.append(m)
        lag = max(max((c % 1000 for row in m["codes"] for c in row if c), default=1) for m in models)
        u = np.resize(np.asarray(data[2], dtype=float), 20000)
        with tempfile.TemporaryDirectory() as d:
            exe, inp = build(models, u, lag, cc, d)
            idle = []
            rows = []
            for i, m in enumerate(models):
                reps = []
                for _ in range(REPEATS):
                    ei, di, _ = reader.measure([str(exe), str(inp), "-1", str(a.duration)])
                    p_idle = {k: v / di for k, v in ei.items()}  # idle power (W) just before the run
                    idle.append(p_idle)
                    e, dt, res = reader.measure([str(exe), str(inp), str(i), str(a.duration)])
                    samples = int(res.split()[0])
                    net = {k: (v - p_idle[k] * dt) / samples * 1e9 for k, v in e.items()}
                    reps.append({"samples": samples, "seconds": dt, "nj_per_sample": net, "idle_w": p_idle,
                                 "busy_w": {k: v / dt for k, v in e.items()}})
                t_s = statistics.median(r["seconds"] / r["samples"] for r in reps)
                dp = {k: statistics.median(r["busy_w"][k] - r["idle_w"][k] for r in reps) for k in reader.domains}
                med = {k: dp[k] * t_s * 1e9 for k in reader.domains}
                direct = {k: statistics.median(r["nj_per_sample"][k] for r in reps) for k in reader.domains}
                rows.append({"name": m["name"], "kind": m["kind"], "method": m.get("method"), "n_terms": m["n_terms"],
                             "n_add": m["n_add"], "n_mult": m["n_mult"], "val_r2": m["val_r2"],
                             "ns_per_sample": t_s * 1e9, "dynamic_w": dp, "nj_per_sample": med,
                             "nj_per_sample_direct": direct, "repeats": reps})
                print(f"{key:24s} {m['name'][:26]:26s} terms {m['n_terms']:3d}  "
                      + "  ".join(f"{k} {v:7.3f} nJ" for k, v in med.items()), flush=True)
        by_codes = [(m["codes"], r) for m, r in zip(models, rows)]
        rows = [dict(next(r for c, r in by_codes if c == m["codes"]), name=m["name"], method=m["method"])
                for m in green]
        out["benchmarks"][key] = {"name": name, "idle_w": idle, "models": rows}
    save(a.machine, "energy", out)


if __name__ == "__main__":
    main()
