"""What the cost-based criterion adds: selection rules compared on the same Green candidate set.

For every benchmark the Green candidate set of the GreenBox identification (latency calibration) is built
once. Every candidate is re-estimated on the whole estimation record and simulated on the validation record
(for the report only). On this set the script records the choice of every decision method on the Pareto
set, with the calibrated complexity C = t+ (a + rho b). It also reports
  * candidates with the same number of terms but different numbers of operations, and the Green choices
    that have fewer operations than another admissible candidate with the same number of terms and a
    test error at least as low;
  * the Pareto front (test error vs complexity) and how many of its points the decision methods reach;
  * the rank correlation between test error and validation error over the admissible candidates.

    python paper/experiments/exp_selection.py --machine windows   (after exp_benchmarks.py)
"""

from __future__ import annotations

import argparse

import numpy as np

from common import METHODS, base_config, examples, save


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]) if ok.sum() > 2 else None


def main():
    from greenbox.green import choose_from_pool, operation_count, pareto_mask
    from greenbox.metrics import fit_metrics
    from greenbox.ols import orthreg
    from greenbox.pipeline import RunConfig, Validator, cost_model_from_config, green_candidates

    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    a = ap.parse_args()
    out = {"methods": METHODS, "benchmarks": {}, "families": {}}
    for key, name, ex, data in examples():
      for fam in ("ARX", "ARMAX", "FIR", "NARX", "NARMAX", "Volterra"):
          u_tr, y_tr, u_va, y_va, cont = data
          cfg = RunConfig.from_dict(base_config(fam))
          cs = cost_model_from_config(cfg)
          pool = green_candidates(cfg, u_tr, y_tr, cs, lambda *x: None)
          e_lim = float(np.sqrt(1 - cfg.green_min_r2))
          E, C = pool["error"], pool["complexity"]
          P = pool["n_terms"].astype(float)
          ops = np.array([sum(operation_count(np.array(k))) for k in pool["keys"]])
          adm = np.isfinite(E) & (E <= e_lim)
          if not adm.any():  # e.g. a linear family on a nonlinear system: no candidate reaches the floor
              out["families"].setdefault(fam, {})[key] = {"n_candidates": int(len(E)), "n_admissible": 0}
              print(f"{key:20s} {fam:8s} no admissible candidate", flush=True)
              continue
          # validation R^2 of every admissible candidate (report only)
          val = np.full(len(E), np.nan)
          for j in (np.flatnonzero(adm) if fam == "NARX" else []):
              model = np.array(pool["keys"][j])
              res = orthreg(model, u_tr, y_tr, len(model), 0, 0, cfg.drop_dependent)
              yh = Validator(u_tr, y_tr, u_va, y_va, cont, res.lag).run(res.model, res.theta)
              yt = Validator(u_tr, y_tr, u_va, y_va, cont, res.lag).y_true
              r2 = fit_metrics(yt, yh)["R2"] if np.all(np.isfinite(yh)) else np.nan
              val[j] = r2 if np.isfinite(r2) else np.nan

          def pick(score_c, method):
              return int(choose_from_pool(E, score_c, method, e_lim).index)

          rows = []
          for w in METHODS:
              jo = pick(C, w)
              rows.append({"method": w,
                           "ops": {"terms": int(P[jo]), "ops": int(ops[jo]), "C": float(C[jo]), "test_r2": float(1 - E[jo] ** 2),
                                   "val_r2": None if np.isnan(val[jo]) else float(val[jo])},
                           # admissible candidates with the same number of terms that are not more accurate on
                           # the test part: how many more operations the costliest of them needs
                           "same_terms_max_extra_ops": int(max(ops[j] for j in np.flatnonzero(adm & (P == P[jo]) & (E >= E[jo])))
                                                           - ops[jo])})
          # same number of terms, different operations, among admissible candidates
          groups = {}
          for j in np.flatnonzero(adm):
              groups.setdefault(int(P[j]), []).append(int(ops[j]))
          spread = {p: (min(v), max(v), len(v)) for p, v in sorted(groups.items()) if max(v) > min(v)}
          pareto = pareto_mask(C[adm], E[adm])
          reached = {pick(C, w) for w in METHODS}
          idx_adm = np.flatnonzero(adm)
          n_pareto = int(pareto.sum())
          n_reached = int(sum(1 for j in reached if j in set(idx_adm[pareto])))
          out["families"].setdefault(fam, {})[key] = entry = {
              "n_candidates": int(len(E)), "n_admissible": int(adm.sum()), "rules": rows,
              "same_terms_different_ops": {str(p): {"min_ops": lo, "max_ops": hi, "n": n} for p, (lo, hi, n) in spread.items()},
              "pareto_points": n_pareto, "pareto_reached_by_methods": n_reached,
              "spearman_test_val_error": spearman(E[adm], 1 - val[adm]),
          }
          if fam == "NARX":
              out["benchmarks"][key] = entry
          b = entry
          print(f"{key:20s} {fam:8s} candidates {b['n_candidates']}, admissible {b['n_admissible']}, Pareto {n_pareto} "
                f"(reached {n_reached}), Spearman test/val {b['spearman_test_val_error']}", flush=True)
          for r in rows:
              o = r["ops"]
              print(f"   {r['method']}: {o['terms']} terms {o['ops']} ops; same-size candidates up to "
                    f"{r['same_terms_max_extra_ops']} more ops", flush=True)
          print("   same terms, different ops:", {p: v for p, v in list(spread.items())[:8]}, flush=True)
    save(a.machine, "selection", out)


if __name__ == "__main__":
    main()
