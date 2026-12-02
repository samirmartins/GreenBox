"""Standard and Green models next to the selection methods of other tools (paper, Results).

Every method gets the same estimation data and, where it needs one, the structure (degree, lags) that the
most accurate Green model has, chosen on the estimation data (benchmarks.json); nothing is chosen on the
validation record. All are validated in free run with the same code and costed with the latency calibration:
  Classical ERR + AIC / BIC  ERR order, size by information criterion on one-step residuals
  SysIdentPy FROLS AIC/BIC   the reference open-source NARMAX package (Lacerda et al., 2020)
  Green models               from benchmarks.json (most accurate and Euclidean compromise)
The structures are also written to external_config.json for the MATLAB and R tools.

    python paper/experiments/exp_baselines.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from common import BALANCED, base_config, examples, load, output_gain, save

COST = "latency"


def greenbox_method(cfg, data, cost):
    from greenbox.pipeline import run

    t0 = time.perf_counter()
    res = run({**cfg, **cost, "green_methods": [], "run_standard": True}, *data[:4], continuation=data[4])
    m = res["models"][0]
    return {"n_terms": m["n_terms"], "terms": m["terms"], "n_add": m["n_add"], "n_mult": m["n_mult"],
            "complexity": m["complexity"], "val_r2": m["metrics"]["R2"], "val_rmse": m["metrics"].get("RMSE"),
            "seconds": time.perf_counter() - t0, "_yhat": np.asarray(m["yhat"], dtype=float)}


def sysidentpy_method(st, data, criterion, cost):
    from sysidentpy.basis_function import Polynomial
    from sysidentpy.model_structure_selection import FROLS
    from sysidentpy.parameter_estimation import LeastSquares

    from greenbox.green import calibrated_cost_model, model_complexity, operation_count
    from greenbox.metrics import fit_metrics
    from greenbox.pipeline import Validator
    from greenbox.terms import model_to_strings

    u_tr, y_tr, u_va, y_va, cont = data
    t0 = time.perf_counter()
    m = FROLS(order_selection=True, info_criteria=criterion, n_info_values=40, ylag=st["lag_y"], xlag=st["lag_u"],
              estimator=LeastSquares(), basis_function=Polynomial(degree=st["degree"]), model_type="NARMAX")
    m.fit(X=u_tr.reshape(-1, 1), y=y_tr.reshape(-1, 1))
    seconds = time.perf_counter() - t0
    model = np.asarray(m.final_model, dtype=int)
    theta = np.asarray(m.theta, dtype=float).ravel()
    lag = max(st["lag_y"], st["lag_u"])
    ys = Validator(u_tr, y_tr, u_va, y_va, cont, lag).run(model, theta)
    yt = Validator(u_tr, y_tr, u_va, y_va, cont, lag).y_true
    fm = fit_metrics(yt, ys) if np.all(np.isfinite(ys)) else {}
    r2, rmse = fm.get("R2"), fm.get("RMSE")
    cs = calibrated_cost_model(cost["t_add_ns"], cost["t_mult_ns"])
    n_add, n_mult = operation_count(model)
    return {"n_terms": int(len(model)), "terms": model_to_strings(model), "n_add": n_add, "n_mult": n_mult,
            "complexity": model_complexity(model, cs), "val_r2": None if r2 is None or not np.isfinite(r2) else float(r2),
            "val_rmse": None if rmse is None or not np.isfinite(rmse) else float(rmse),
            "seconds": seconds, "_yhat": np.asarray(ys, dtype=float)}


def simulate(m, data):
    """Free-run simulation of a stored model (codes, theta) on the validation record."""
    from greenbox.pipeline import Validator
    from greenbox.terms import info

    u_tr, y_tr, u_va, y_va, cont = data
    model = np.asarray(m["codes"], dtype=int)
    lag = info(model)[2]
    return np.asarray(Validator(u_tr, y_tr, u_va, y_va, cont, lag).run(model, np.asarray(m["theta"], float)), float)


def main():
    import json

    from common import HERE

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    bench = load(a.machine, "benchmarks")
    cost = bench["cost_models"][COST]
    out = {"cost_model": COST, "benchmarks": {}}
    external = {}
    series = {}
    for key, name, ex, data in examples():
        run_ = bench["benchmarks"][key]["runs"][COST]
        ref = next(m for m in run_["models"] if m["kind"] == "green" and m["method"] == "accurate")
        st = {k: ref["structure"][k] for k in ("degree", "lag_y", "lag_u")}  # most accurate Green model
        cfg = {**base_config("NARX", **st), "green_methods": []}
        rows = {}
        for m in run_["models"]:
            if m["kind"] == "green" and m["method"] in ("accurate", BALANCED):
                label = f"GreenBox Green {m['method']}"
                rows[label] = {k: m[k] for k in ("n_terms", "terms", "n_add", "n_mult", "complexity")} \
                    | {"val_r2": m["val_r2"], "val_rmse": m.get("val_rmse"), "_yhat": simulate(m, data)}
        rows["Classical ERR + AIC"] = greenbox_method({**cfg, "size_selection": "criterion", "criterion": "AIC"}, data, cost)
        rows["Classical ERR + BIC"] = greenbox_method({**cfg, "size_selection": "criterion", "criterion": "BIC"}, data, cost)
        rows["SysIdentPy FROLS + AIC"] = sysidentpy_method(st, data, "aic", cost)
        rows["SysIdentPy FROLS + BIC"] = sysidentpy_method(st, data, "bic", cost)
        gain = output_gain(key)
        for r in rows.values():  # RMSE in the physical units of the benchmark output
            r["val_rmse_phys"] = None if r.get("val_rmse") is None else r["val_rmse"] * gain
        out["benchmarks"][key] = {"name": name, "structure": st, "output_gain": gain, "methods": rows}
        # validation output and free-run simulation of every method, aligned on the validation samples
        y_va = np.asarray(data[3], dtype=float)
        series[f"{key}|measured"] = y_va * gain
        for m in run_["models"]:  # the Green menu in time: cheapest, balanced and most accurate model
            if m["kind"] == "green" and m["method"] == "cheapest":
                yh = simulate(m, data)
                full = np.full(len(y_va), np.nan)
                full[len(y_va) - len(yh):] = yh
                series[f"{key}|GreenBox Green cheapest"] = full * gain
        for meth, r in rows.items():
            yh = r.pop("_yhat", None)
            if yh is None:
                continue
            full = np.full(len(y_va), np.nan)
            full[len(y_va) - len(yh):] = yh
            series[f"{key}|{meth}"] = full * gain
        s_ = ex["setup"]
        external[key] = {"file": ex["file"], "mode": s_["mode"], "n_train": s_.get("n_train"), "degree": st["degree"],
                         "ny": st["lag_y"], "nu": st["lag_u"]}
        for meth, r in rows.items():
            r2 = "div." if r["val_r2"] is None else f"{r['val_r2']:.3f}"
            print(f"{key:24s} {meth:30s} terms {r['n_terms']:3d}  C {r['complexity']:9.2f}  R2 {r2}", flush=True)
    save(a.machine, "baselines", out)
    from common import results_dir
    np.savez_compressed(results_dir(a.machine) / "timeseries.npz", **series)
    (HERE / "external_config.json").write_text(json.dumps(external, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
