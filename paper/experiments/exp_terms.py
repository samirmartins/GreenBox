"""Operations or terms? The same Green identification with two complexity measures, and robustness to the split.

  operations : complexity = a + b (an addition and a multiplication weigh the same; rho = 1)
  terms      : complexity = number of terms (a multiplication weighs nothing: rho -> 0, so C = a = p - 1)
The same search algorithm and settings are used, but cost-dependent paths and candidate sets may change.
This compares complete procedures, not only the final objective on a fixed candidate pool. Run on the nonlinear families of
the benchmarks and on synthetic NARX systems with known structure (tests/battery.py). Also repeats the NARX
identification of the benchmarks with training/test splits of 60/40 and 80/20 (default 70/30).

    python paper/experiments/exp_terms.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse

from common import BALANCED, METHODS, base_config, examples, load, save

FAMILIES = ("NARX", "NARMAX", "Volterra")
SYNTHETIC = ("nl1_white_low", "nl2_steps_low", "nl2_binary", "nl1_sines")
SPLITS = (0.2, 0.4)  # test share; 0.3 is the default run in benchmarks.json
TERMS_COST = {"cost_model": "calibrated", "t_add_ns": 1.0, "t_mult_ns": 1e-6}  # multiplications weigh nothing


def rows(res):
    out = {}
    for m in res["models"]:
        if m["kind"] == "green":
            out[str(m["method"])] = {"n_terms": m["n_terms"], "n_add": m["n_add"], "n_mult": m["n_mult"],
                                  "ops": m["n_add"] + m["n_mult"], "test_r2": m.get("holdout_r2"),
                                  "val_r2": m["metrics"]["R2"]}
    return out


def main():
    from battery import synthetic_cases
    from greenbox.pipeline import run

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    bench = load(a.machine, "benchmarks")
    out = {"methods": METHODS, "benchmarks": {}, "synthetic": {}, "splits": {}}
    for key, name, ex, data in examples():
        out["benchmarks"][key] = {}
        for fam in FAMILIES:
            ops = rows({"models": [m | {"metrics": {"R2": m["val_r2"]}} for m in bench["benchmarks"][key]["families"][fam]["models"]]})
            res = run({**base_config(fam), **TERMS_COST}, *data[:4], continuation=data[4])
            out["benchmarks"][key][fam] = {"operations": ops, "terms": rows(res)}
            t = out["benchmarks"][key][fam]["terms"]
            print(f"{key:20s} {fam:8s} " + "  ".join(
                f"{w}: ops {ops[str(w)]['ops']}/{t[str(w)]['ops']} ({ops[str(w)]['n_terms']}t/{t[str(w)]['n_terms']}t)"
                for w in METHODS), flush=True)
        for frac in SPLITS:
            res = run({**base_config("NARX"), "holdout_fraction": frac}, *data[:4], continuation=data[4])
            out["splits"].setdefault(key, {})[str(frac)] = rows(res)
            r = out["splits"][key][str(frac)]
            print(f"{key:20s} split test {frac}: " + "  ".join(f"{w}: {r[str(w)]['ops']} ops val {r[str(w)]['val_r2']}"
                                                               for w in (BALANCED, "accurate")), flush=True)
    for case in synthetic_cases():
        if case.key not in SYNTHETIC:
            continue
        cfg = {**case.cfg, "run_standard": False, "green_methods": METHODS,
               "structure_search": True}
        r_ops = run({**cfg, "cost_model": "uniform"}, *case.data[:4], continuation=case.data[4])
        r_terms = run({**cfg, **TERMS_COST}, *case.data[:4], continuation=case.data[4])
        out["synthetic"][case.key] = {"description": case.description, "true_terms": case.true_terms,
                                      "operations": rows(r_ops), "terms": rows(r_terms)}
        o, t = out["synthetic"][case.key]["operations"], out["synthetic"][case.key]["terms"]
        print(f"{case.key:20s} " + "  ".join(f"{w}: ops {o[str(w)]['ops']}/{t[str(w)]['ops']}" for w in METHODS),
              flush=True)
    save(a.machine, "terms", out)


if __name__ == "__main__":
    main()
