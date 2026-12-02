"""Check that the models reported as 'diverging' really diverge, independently of GreenBox's simulator.

For every benchmark and every baseline whose validation R^2 is missing (not stable in free run):
  * SysIdentPy models are simulated with SysIdentPy's own predict() (free run, steps_ahead=None);
  * classical ERR + AIC/BIC models are simulated with a plain loop written here from the model terms;
  * the one-step-ahead R^2 of each model is reported, to show that the model fits the data well and
    that the failure is a property of its free-run (output-error) behaviour.

    python paper/experiments/check_divergence.py --machine windows   (after exp_baselines.py)
"""

from __future__ import annotations

import numpy as np

from common import base_config, examples, save


def r2(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    if not np.all(np.isfinite(yh)) or np.max(np.abs(yh)) > 1e6 * (np.max(np.abs(y)) + 1):
        return None
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def regressor(row, y, u, k):
    v = 1.0
    for c in row:
        if c:
            sig, lag = divmod(int(c), 1000)
            v *= (y if sig == 1 else u)[k - lag]
    return v


def plain_free_run(model, theta, u, y0, n):
    """Free-run simulation written from scratch: y(k) = sum theta_i * prod of lagged factors."""
    lag = max(int(c) % 1000 for row in model for c in row if c)
    y = np.zeros(n)
    y[:lag] = y0[:lag]
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(lag, n):
            y[k] = sum(t * regressor(row, y, u, k) for t, row in zip(theta, model))
            if not np.isfinite(y[k]) or abs(y[k]) > 1e12:
                y[k:] = np.inf
                break
    return y


def one_step(model, theta, u, y):
    lag = max(int(c) % 1000 for row in model for c in row if c)
    return np.array([sum(t * regressor(row, y, u, k) for t, row in zip(theta, model)) for k in range(lag, len(y))]), lag


def main():
    from greenbox.pipeline import run
    from sysidentpy.basis_function import Polynomial
    from sysidentpy.model_structure_selection import FROLS
    from sysidentpy.parameter_estimation import LeastSquares

    import argparse

    from common import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    machine = ap.parse_args().machine
    base = load(machine, "baselines")
    out = {}
    for key, name, ex, data in examples():
        u_tr, y_tr, u_va, y_va, cont = data
        st = base["benchmarks"][key]["structure"]  # Standard structure, chosen on estimation data
        lag = max(st["lag_y"], st["lag_u"])
        rows = {}
        # classical ERR + information criterion (GreenBox implementation)
        for crit in ("AIC", "BIC"):
            cfg = {**base_config("NARX", **st), "size_selection": "criterion", "criterion": crit, "green_methods": [], "run_standard": True}
            m = run(cfg, *data[:4], continuation=cont)["models"][0]
            model = np.array(m["codes"], dtype=int)
            theta = np.array(m["theta"], dtype=float)
            ysim = plain_free_run(model, theta, u_va, y_va, len(y_va))
            yos, l0 = one_step(model, theta, u_va, y_va)
            rows[f"Classical ERR + {crit}"] = {"terms": len(model), "free_run_r2_plain_loop": r2(y_va[lag:], ysim[lag:]),
                                              "free_run_r2_greenbox": m["metrics"]["R2"],
                                              "one_step_r2": r2(y_va[l0:], yos)}
        # SysIdentPy with its own simulator
        for crit in ("aic", "bic"):
            fm = FROLS(order_selection=True, info_criteria=crit, n_info_values=40, ylag=st["lag_y"], xlag=st["lag_u"],
                       estimator=LeastSquares(), basis_function=Polynomial(degree=st["degree"]), model_type="NARMAX")
            fm.fit(X=u_tr.reshape(-1, 1), y=y_tr.reshape(-1, 1))
            with np.errstate(all="ignore"):
                ys = fm.predict(X=u_va.reshape(-1, 1), y=y_va[:fm.max_lag].reshape(-1, 1)).ravel()
                yo = fm.predict(X=u_va.reshape(-1, 1), y=y_va.reshape(-1, 1), steps_ahead=1).ravel()
            n = min(len(ys), len(y_va))
            rows[f"SysIdentPy FROLS + {crit.upper()}"] = {
                "terms": int(len(fm.final_model)),
                "free_run_r2_sysidentpy": r2(y_va[fm.max_lag:n], ys[fm.max_lag:n]),
                "one_step_r2_sysidentpy": r2(y_va[fm.max_lag:len(yo)], yo[fm.max_lag:]),
            }
        out[key] = rows
        print(f"\n{name}")
        for meth, r in rows.items():
            print(f"  {meth:24s} " + "  ".join(f"{k}={'div.' if v is None else (round(v, 4) if isinstance(v, float) else v)}"
                                             for k, v in r.items()))
    save(machine, "divergence_check", {"checks": out})


if __name__ == "__main__":
    main()
