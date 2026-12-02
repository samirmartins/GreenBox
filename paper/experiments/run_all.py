"""Run the selected Python experiment stages, then rebuild tables and figures.

Microcontroller measurements and external MATLAB/R comparisons have separate entry
points and are not run by this driver. See paper/reproduction.md.

    python paper/experiments/run_all.py --machine windows
    sudo -v && python paper/experiments/run_all.py --machine mac      # macOS: sudo for powermetrics

Results go to paper/results/<machine>/; tables and figures combine all machines found.
Steps can be chosen with --only calibration,benchmarks,baselines,runtime,energy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from common import HERE

STEPS = ["calibration", "benchmarks", "baselines", "runtime", "rho", "platforms", "selection", "literature", "energy", "terms", "fpga"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, help="results folder name, e.g. windows or mac")
    ap.add_argument("--only", help="comma-separated subset of " + ",".join(STEPS))
    a = ap.parse_args()
    steps = a.only.split(",") if a.only else STEPS
    for step in steps:
        t0 = time.perf_counter()
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / f"exp_{step}.py"), "--machine", a.machine], check=True)
        print(f"=== {step} done in {time.perf_counter() - t0:.0f} s", flush=True)
    if not a.only or "baselines" in steps:
        subprocess.run([sys.executable, str(HERE / "check_divergence.py"), "--machine", a.machine], check=True)
    for script in ("make_tables.py", "make_figures.py"):
        subprocess.run([sys.executable, str(HERE / script)], check=True)


if __name__ == "__main__":
    main()
