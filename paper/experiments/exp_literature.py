"""Published polynomial models with an explicit equation, re-estimated on the same data (paper, Results).

Only models whose terms are printed in a peer-reviewed paper are used. Each published structure is
re-estimated by least squares on the estimation data of the benchmark (the published coefficients refer to
the authors' scaling of the data) and simulated in free run on the validation record with the GreenBox code,
so that its operations, complexity and validation R^2 are comparable with the Standard and Green models.

  DC motor   Lacerda et al. (2020), JOSS 5(54):2384, Eq. (3): NARMAX, 9 process terms and one noise term
             y(k-1), y(k-2), x(k-1), x(k-1)y(k-1), x(k-2), x(k-1)y(k-2), x(k-2)y(k-1), x(k-2)y(k-2), y(k-2)^2
  Wiener-Hammerstein
             Piroddi et al. (2009), IFAC SYSID, Table 6: QN-SEMP NARX, 15 terms
             Piroddi et al. (2012), Control Eng. Practice 20:1109, Table 5: MSP-SEMP NARX, 15 terms
  Silverbox  Khandelwal et al. (2019), ECC, Eq. (3): model M1, 6 terms (includes u(k))
  LANL       no explicit input-output equation published (Figueiredo et al. 2011 use output-only AR features)

    python paper/experiments/exp_literature.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse

import numpy as np

from common import calibrated_cost, examples, load, save

def y(l):
    return 1000 + l


def x(l):
    return 2000 + l


def terms(*rows):
    w = max(len(r) for r in rows)
    return [list(r) + [0] * (w - len(r)) for r in rows]


Y1, Y2, X1, X2 = y(1), y(2), x(1), x(2)
PUBLISHED = {
    "dc_motor": [{"source": "Lac20", "family": "NARMAX",
                  "terms": terms([Y1], [Y2], [X1], [X1, Y1], [X2], [X1, Y2], [X2, Y1], [X2, Y2], [Y2, Y2])}],
    "wiener_hammerstein": [
        {"source": "Pir09", "family": "NARX", "name": "QN-SEMP",
         "terms": terms([y(1)], [y(3)], [y(4)], [x(3)], [x(5)], [x(9)], [x(10)], [y(3), x(4)], [y(4), y(4)],
                        [x(3), x(9)], [x(3), x(10)], [x(4), x(6)], [x(6), x(7)], [y(4), y(4), y(4)], [x(5), x(5), x(5)])},
        {"source": "Pir12", "family": "NARX", "name": "MSP-SEMP",
         "terms": terms([y(1)], [y(2)], [y(3)], [y(4)], [x(3)], [x(6)], [x(9)], [x(4), x(4), x(4)], [x(3), x(5)],
                        [x(3), x(8)], [x(5), x(6)], [y(1), x(3)], [y(2), x(3)], [y(3), x(3)], [y(4), x(3)])}],
    "silverbox": [{"source": "Kha19", "family": "NARX", "name": "M1",
                   "terms": terms([y(1)], [y(2)], [y(3)], [x(1)], [x(0)], [y(1), y(1), y(1)])}],
}


def main():
    from greenbox.green import calibrated_cost_model, model_complexity, operation_count
    from greenbox.metrics import fit_metrics
    from greenbox.ols import orthreg
    from greenbox.pipeline import Validator
    from greenbox.terms import model_to_strings

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    c = calibrated_cost(machine=a.machine)
    cs = calibrated_cost_model(c["t_add_ns"], c["t_mult_ns"])
    bench = load(a.machine, "benchmarks")
    out = {"benchmarks": {}}
    for key, name, ex, data in examples():
        if key not in PUBLISHED:
            continue
        u_tr, y_tr, u_va, y_va, cont = data
        rows = []
        for p in PUBLISHED[key]:
            model = np.array(p["terms"], dtype=int)
            res = orthreg(model, u_tr, y_tr, len(model), 0, 0, False)
            val = Validator(u_tr, y_tr, u_va, y_va, cont, res.lag)
            yh = val.run(res.model, res.theta)
            r2 = fit_metrics(val.y_true, yh)["R2"] if np.all(np.isfinite(yh)) else None
            n_add, n_mult = operation_count(model)
            row = {"source": p["source"], "name": p.get("name"), "family": p["family"], "terms": model_to_strings(model),
                   "n_terms": len(model), "n_add": n_add, "n_mult": n_mult,
                   "complexity": float(model_complexity(model, cs)),
                   "val_r2": None if r2 is None or not np.isfinite(r2) else float(r2)}
            rows.append(row)
            print(f"{key} {p['source']}: {row['n_terms']} terms a={n_add} b={n_mult} C={row['complexity']:.1f} "
                  f"val R2 {row['val_r2']}", flush=True)
        ms = bench["benchmarks"][key]["runs"]["latency"]["models"]
        out["benchmarks"][key] = {"published": rows,
                                  "green": {str(m["method"]): {k: m[k] for k in ("n_terms", "n_add", "n_mult", "complexity", "val_r2")}
                                            for m in ms if m["kind"] == "green"}}
    save(a.machine, "literature", out)


if __name__ == "__main__":
    main()
