"""Sensitivity of the Green choice to the cost ratio rho = t_mult / t_add (paper, Results f).

The choice depends on the cost model only through rho (Proposition 1), so one sweep over rho covers
every processor and every theoretical model: uniform operation count (rho = 1), Toom-3 (64^0.465 ~ 6.9),
Karatsuba (64^0.585 ~ 11.4) and schoolbook (64). For every benchmark and rho, the whole Green identification (its
structure search and candidate set, on the estimation data) is run again; for every decision method the script
records which model is chosen at each rho and the intervals of rho over which the choice is constant.

    python paper/experiments/exp_rho.py --machine windows   (machine only labels the output folder)
"""

from __future__ import annotations

import argparse
import json
import math

from common import PAPER, METHODS, base_config, examples, save

RHOS = [0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.5, 64 ** (math.log(5, 3) - 1), 64 ** 0.585, 16.0, 32.0, 64.0]
# hardware range, theoretical models and points in between (to place the breakpoints)
THEORY = {"uniform": 1.0, "Toom-3": 64 ** (math.log(5, 3) - 1), "Karatsuba": 64 ** 0.585, "schoolbook": 64.0}


def intervals(rhos, keys):
    """[(rho_from, rho_to, key)] runs of constant choice along the sorted rho grid."""
    out = []
    for r, k in zip(rhos, keys):
        if out and out[-1][2] == k:
            out[-1][1] = r
        else:
            out.append([r, r, k])
    return out


def identify(data, rho):
    """Full Green identification (structure search + candidate set) at this rho: {method: (terms key, model)}."""
    from greenbox.pipeline import run

    cfg = {**base_config("NARX"), "cost_model": "calibrated", "t_add_ns": 1.0, "t_mult_ns": rho, "run_standard": False}
    res = run(cfg, *data[:4], continuation=data[4])
    out = {}
    for m in res["models"]:
        if m["kind"] == "green":
            out[m["method"]] = (" + ".join(sorted(m["terms"])), {"n_terms": m["n_terms"], "n_add": m["n_add"],
                                                             "n_mult": m["n_mult"], "val_r2": m["metrics"]["R2"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--add", action="store_true", help="compute only the values of rho missing from rho.json and merge")
    a = ap.parse_args()
    measured = {}  # rho of the instruction latency measured on every machine with results
    for cal in sorted((PAPER / "results").glob("*/calibration.json")):
        c = json.loads(cal.read_text(encoding="utf-8"))
        m = cal.parent.name
        for use in ("latency", "throughput"):
            measured[f"{m}: {use}"] = c["processor"][use]["rho"]
    rhos = sorted(set(RHOS) | set(round(v, 4) for v in measured.values() if v > 0))
    old = None
    path = PAPER / "results" / a.machine / "rho.json"
    if a.add and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
    out = {"rhos": rhos, "theory": THEORY, "measured": measured, "methods": METHODS, "benchmarks": {}}
    for key, name, ex, data in examples():
        models, at = {}, {}  # at[rho][w] = terms key
        if old and key in old["benchmarks"]:
            ob = old["benchmarks"][key]
            byid = {mm["id"]: mm for mm in ob["models"]}
            for mm in ob["models"]:
                models[mm["terms"]] = {k: mm[k] for k in ("n_terms", "n_add", "n_mult", "val_r2")}
            for i, rho in enumerate(old["rhos"]):
                at[rho] = {w: byid[ob["choice"][w][i]]["terms"] for w in ob["choice"]}
        for rho in rhos:
            if any(abs(rho - r0) < 1e-9 for r0 in at):
                continue
            res = identify(data, rho)
            at[rho] = {w: k for w, (k, v) in res.items()}
            for k, v in res.values():
                models[k] = v
            print(f"{key:24s} rho {rho:6.2f}: " + " ".join(str(models[at[rho][w]]["n_terms"]) for w in METHODS), flush=True)
        grid = sorted(at)
        out["rhos"] = grid
        choice = {w: [at[r][w] for r in grid] for w in METHODS}
        ids = {k: i for i, k in enumerate(models)}
        out["benchmarks"][key] = {
            "name": name, "models": [{"id": ids[k], "terms": k, **v} for k, v in models.items()],
            "choice": {str(w): [ids[k] for k in ch] for w, ch in choice.items()},
            "intervals": {str(w): [[lo, hi, ids[k]] for lo, hi, k in intervals(grid, ch)] for w, ch in choice.items()},
        }
    save(a.machine, "rho", out)


if __name__ == "__main__":
    main()
