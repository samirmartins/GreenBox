"""GreenBox identification of the benchmarks with every model family and the calibration of this processor.

For every benchmark, one GreenBox run on the estimation data: the Green model of every decision method on the Pareto set
(structure search and candidate set on the estimation data). The validation record is used only to report the models.
Every family uses the latency calibration; NARX is also run with the throughput calibration (calibration.json).

    python paper/experiments/exp_benchmarks.py --machine windows   (after exp_calibration.py)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from common import CALIBRATIONS, METHODS, base_config, calibrated_cost, examples, save

KEEP = ("name", "kind", "method", "structure", "n_terms", "terms", "codes", "theta", "n_add", "n_mult", "complexity",
        "time_ns_per_sample", "holdout_r2")


def model_row(m):
    r = {k: m.get(k) for k in KEEP}
    r["val_r2"] = m["metrics"]["R2"]
    r["val_nrmse"] = m["metrics"].get("NRMSE")
    r["val_rmse"] = m["metrics"].get("RMSE")
    return r


FAMILIES = ["ARX", "ARMAX", "FIR", "NARX", "NARMAX", "Volterra"]


def run_row(res, seconds):
    pool = res.get("green_pool") or {}
    ref = next(m for m in res["models"] if m["kind"] == "green" and m["method"] == "accurate")
    return {"seconds": seconds, "reference_structure": ref.get("structure"),
            "models": [model_row(m) for m in res["models"]],
            "pool": {k: np.asarray(pool[k]).tolist() for k in ("n_terms", "complexity", "holdout_r2", "admissible")
                     if k in pool},
            "pool_structures": pool.get("structure"), "warnings": res["warnings"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    costs = {use: calibrated_cost(use) for use in CALIBRATIONS}
    out = {"methods": METHODS, "cost_models": costs, "families": FAMILIES, "benchmarks": {}}
    for key, name, ex, data in examples():
        b = out["benchmarks"][key] = {"name": name, "runs": {}, "families": {}}
        for fam in FAMILIES:
            uses = CALIBRATIONS if fam == "NARX" else ("latency",)
            for use in uses:
                t0 = time.perf_counter()
                res = run(base_config(fam, use), *data[:4], continuation=data[4])
                row = run_row(res, time.perf_counter() - t0)
                if use == "latency":
                    b["families"][fam] = row
                if fam == "NARX":
                    b["runs"][use] = row  # NARX: both calibrations (Proposition 1)
                print(f"{key:20s} {fam:8s} {use:10s} {row['seconds']:6.0f}s Green terms "
                      + " ".join(str(m["n_terms"]) for m in res["models"]), flush=True)
    save(a.machine, "benchmarks", out)


from greenbox.pipeline import run  # noqa: E402  (after common sets sys.path)

if __name__ == "__main__":
    main()
