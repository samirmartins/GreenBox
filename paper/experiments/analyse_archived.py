"""Reanalyse archived results without identification, simulation or timing runs.

Run from the repository root with Python 3.10 or later.
    python paper/experiments/analyse_archived.py

Only the standard library is used. Inputs are read from results/windows and
never overwritten. Derived JSON, CSV and LaTeX tables include source hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
SOURCE = PAPER / "results" / "windows"
OUTPUT = PAPER / "analysis"
NAMES = {"dc_motor": "DC motor", "silverbox": "Silverbox", "emps": "EMPS",
         "lanl_three_story": "LANL three-story", "wiener_hammerstein": "Wiener--Hammerstein"}


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for i in order[start:stop]:
            out[i] = (start + stop - 1) / 2
        start = stop
    return out


def correlation(x, y):
    xm, ym = statistics.mean(x), statistics.mean(y)
    xx = sum((v - xm) ** 2 for v in x)
    yy = sum((v - ym) ** 2 for v in y)
    return sum((a - xm) * (b - ym) for a, b in zip(x, y)) / math.sqrt(xx * yy) if xx * yy else None


def runtime_summary(rows):
    x = [r["pred_processor_ns"] for r in rows]
    y = [r["meas_c_ns"] for r in rows]
    xm, ym = statistics.mean(x), statistics.mean(y)
    slope = sum((a - xm) * (b - ym) for a, b in zip(x, y)) / sum((a - xm) ** 2 for a in x)
    return {"n": len(rows), "slope": slope, "intercept_ns": ym - slope * xm,
            "r2_affine": correlation(x, y) ** 2,
            "spearman_average_ranks": correlation(ranks(x), ranks(y)),
            "raw_median_absolute_percentage_error": statistics.median(100 * abs(a - b) / b for a, b in zip(x, y)),
            "median_prediction_to_measurement_ratio": statistics.median(a / b for a, b in zip(x, y))}


METHOD_LABELS = {"cheapest": "cheapest", "epsilon": r"$\varepsilon$-constraint", "weighted": "$p=1$",
                 "euclidean": "$p=2$", "tchebycheff": r"$p=\infty$", "accurate": "most accurate"}


def score(e, c, method, w=0.5, eps=0.5):
    """Decision score of greenbox.green.decision_score on the scaled error e and complexity c."""
    return {"cheapest": c, "accurate": e, "weighted": w * e + (1 - w) * c,
            "euclidean": math.hypot(w * e, (1 - w) * c), "tchebycheff": max(w * e, (1 - w) * c),
            "epsilon": c if e <= eps + 1e-12 else 1 + e}[method]


def choose(errors, costs, method):
    """Same admissibility, normalisation and numerical tie policy as choose_from_pool."""
    adm = [i for i, e in enumerate(errors) if math.isfinite(e) and e <= 0.5]
    emin = min(errors[i] for i in adm)
    cmin, cmax = min(costs[i] for i in adm), max(costs[i] for i in adm)
    es = lambda i: (errors[i] - emin) / (0.5 - emin) if 0.5 - emin > 1e-12 else 0.0
    cs = lambda i: (costs[i] - cmin) / (cmax - cmin) if cmax - cmin > 1e-12 else 0.0
    return min(adm, key=lambda i: (round(score(es(i), cs(i), method), 12), costs[i], errors[i]))


def fixed_pool(benchmark, costs, methods):
    pool = benchmark["runs"]["latency"]["pool"]
    terms = pool["n_terms"]
    errors = [math.sqrt(max(0, 1 - r)) if r is not None and math.isfinite(r) else math.inf
              for r in pool["holdout_r2"]]
    operations = []
    for p, c in zip(terms, pool["complexity"]):
        a = p - 1
        b = (c - costs["t_add_ns"] * a) / costs["t_mult_ns"]
        assert b >= -1e-7 and abs(b - round(b)) < 1e-7, "Non-integer reconstructed operation count"
        operations.append(a + round(b))
    assert [math.isfinite(e) and e <= 0.5 for e in errors] == pool["admissible"]
    rows = []
    for w in methods:
        io, it = choose(errors, operations, w), choose(errors, terms, w)
        rows.append({"method": w, "operation_index": io, "term_index": it,
                     "same_index": io == it,
                     "operation_choice_ops": operations[io], "term_choice_ops": operations[it],
                     "operation_choice_test_r2": pool["holdout_r2"][io],
                     "term_choice_test_r2": pool["holdout_r2"][it]})
    return {"n_candidates": len(terms), "n_admissible": sum(pool["admissible"]),
            "n_different": sum(not r["same_index"] for r in rows), "choices": rows}


def latex_table(name, columns, header, rows):
    s = "\\begin{tabular}{" + columns + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
    s += "\n".join(" & ".join(row) + " \\\\" for row in rows)
    s += "\n\\bottomrule\n\\end{tabular}\n"
    (PAPER / "tables" / name).write_text(s, encoding="utf-8")


def main():
    OUTPUT.mkdir(exist_ok=True)
    names = ("runtime", "platforms", "benchmarks", "rho")
    data = {n: json.loads((SOURCE / f"{n}.json").read_text()) for n in names}
    result = {"scope": "Archived-data reanalysis only. No new simulation, identification or measurement.",
              "source_sha256": {n: hashlib.sha256((SOURCE / f"{n}.json").read_bytes()).hexdigest() for n in names}}
    rt = {k: runtime_summary(b["models"]) for k, b in data["runtime"]["benchmarks"].items()}
    all_rows = [r for b in data["runtime"]["benchmarks"].values() for r in b["models"]]
    rt["pooled"] = runtime_summary(all_rows)
    result["runtime"] = rt
    latex_table("runtime_audit.tex", "lrrrrr", r"Benchmark & $n$ & $R^2$ & slope & Spearman & MedAPE (\%)",
                [[NAMES.get(k, "Pooled"), str(v["n"]), f"{v['r2_affine']:.3f}", f"{v['slope']:.3f}",
                  f"{v['spearman_average_ranks']:.3f}", f"{v['raw_median_absolute_percentage_error']:.1f}"] for k, v in rt.items()])

    pairs = []
    for k, arithmetics in data["platforms"]["benchmarks"].items():
        for arithmetic, rows in arithmetics.items():
            for r in rows:
                if "meas_ns" not in r:
                    continue
                assert not r["same_as_fp64"] and r["meas_ns"] > 0 and r["fp64_meas_ns"] > 0
                pairs.append({"benchmark": k, "arithmetic": arithmetic, "method": r["method"],
                              **{key: r[key] for key in ("meas_ns", "fp64_meas_ns", "val_r2", "fp64_val_r2", "pred_ns", "fp64_pred_ns")},
                              "time_saving_percent": 100 * (1 - r["meas_ns"] / r["fp64_meas_ns"]),
                              "delta_validation_r2": r["val_r2"] - r["fp64_val_r2"],
                              "direction_agrees": (r["pred_ns"] - r["fp64_pred_ns"]) * (r["meas_ns"] - r["fp64_meas_ns"]) > 0})
    with (OUTPUT / "calibration_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    result["calibration_pairs"] = {"n": len(pairs), "faster": sum(r["time_saving_percent"] > 0 for r in pairs),
                                   "direction_agrees": sum(r["direction_agrees"] for r in pairs),
                                   "median_time_saving_percent": statistics.median(r["time_saving_percent"] for r in pairs),
                                   "min_time_saving_percent": min(r["time_saving_percent"] for r in pairs),
                                   "max_time_saving_percent": max(r["time_saving_percent"] for r in pairs)}
    latex_table("calibration_pairs.tex", "llrrrrr", r"Benchmark & Digits & Method & $t_{\rm cal}$ & $t_{\rm ref}$ & saving (\%) & $\Delta R^2_{\rm val}$",
                [[NAMES[r["benchmark"]], r["arithmetic"].split(", ")[1].split()[0], METHOD_LABELS[r["method"]],
                  f"{r['meas_ns']/1000:.2f}", f"{r['fp64_meas_ns']/1000:.2f}",
                  f"{r['time_saving_percent']:.1f}", f"{r['delta_validation_r2']:+.4f}"] for r in pairs])

    bench = data["benchmarks"]
    pools = {k: fixed_pool(b, bench["cost_models"]["latency"], bench["methods"]) for k, b in bench["benchmarks"].items()}
    result["fixed_pool"] = pools

    def pair(c):  # operations of the operation-objective and term-objective choices, bold where they differ
        s = f"{c['operation_choice_ops']}/{c['term_choice_ops']}"
        return s if c["same_index"] else rf"\textbf{{{s}}}"
    head = {"cheapest": "Cheapest", "epsilon": r"$\varepsilon$", "weighted": "$p=1$", "euclidean": "$p=2$",
            "tchebycheff": r"$p=\infty$", "accurate": "Most acc."}
    latex_table("fixed_pool.tex", "lr" + "c" * len(bench["methods"]),
                "Benchmark & admissible & " + " & ".join(head[w] for w in bench["methods"]),
                [[NAMES[k], str(v["n_admissible"])] + [pair(c) for c in v["choices"]] for k, v in pools.items()])
    result["rho_grid"] = data["rho"]["rhos"]

    models = [m for m in bench["benchmarks"]["dc_motor"]["runs"]["latency"]["models"] if m["kind"] == "green"]
    eligible = [m for m in models if m["holdout_r2"] >= 0.995 and m["n_add"] + m["n_mult"] <= 25]
    chosen = min(eligible, key=lambda m: (m["n_add"] + m["n_mult"], bench["methods"].index(m["method"])))
    result["illustrative_decision"] = {"benchmark": "dc_motor", "test_r2_requirement": 0.995,
                                       "operation_budget": 25, "method": chosen["method"],
                                       "operations": chosen["n_add"] + chosen["n_mult"],
                                       "test_r2": chosen["holdout_r2"], "validation_r2": chosen["val_r2"],
                                       "scope": "Illustrative retrospective decision, not a prospectively validated deployment requirement."}
    (OUTPUT / "archived_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"runtime_pooled": rt["pooled"], "calibration_pairs": result["calibration_pairs"],
                      "fixed_pool_differences": {k: v["n_different"] for k, v in pools.items()},
                      "decision": result["illustrative_decision"]}, indent=2))


if __name__ == "__main__":
    main()
