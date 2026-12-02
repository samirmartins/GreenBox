"""LaTeX tables of the paper from results/<machine>/*.json (every machine found is included).

    python paper/experiments/make_tables.py
"""

from __future__ import annotations

import json

from common import BALANCED, METHODS, PAPER

TABLES = PAPER / "tables"
# decision methods on the Pareto set, as column heads
METHOD_HEAD = {"cheapest": "Cheapest", "epsilon": r"$\varepsilon$", "weighted": "$p=1$", "euclidean": "$p=2$",
               "tchebycheff": r"$p=\infty$", "accurate": "Most acc."}
METHOD_NAME = {"cheapest": "cheapest", "epsilon": r"$\varepsilon$-constraint", "weighted": "$p=1$",
               "euclidean": "$p=2$", "tchebycheff": r"$p=\infty$", "accurate": "most accurate"}
MACHINES = {"windows": "Intel x86 (Windows)", "mac": "Apple M2 (macOS)"}
SHORT = {"dc_motor": "DC motor", "cascaded_tanks": "Cascaded tanks", "silverbox": "Silverbox",
         "emps": "EMPS", "lanl_three_story": "LANL three-story", "wiener_hammerstein": "Wiener--Hammerstein"}


def available(name):
    out = {}
    for m in MACHINES:
        p = PAPER / "results" / m / f"{name}.json"
        if p.exists():
            out[m] = json.loads(p.read_text(encoding="utf-8"))
    return out


def r2(v):
    return "div." if v is None else f"{v:.3f}"


def write(name, body):
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body, encoding="utf-8", newline="\n")
    print(f"wrote tables/{name}.tex")


DESCRIPTION = {  # system, input -> output
    "dc_motor": ("DC motor", "voltage $\\rightarrow$ angular velocity"),
    "silverbox": ("electronic Duffing oscillator", "voltage $\\rightarrow$ voltage"),
    "emps": ("robot joint drive", "motor force $\\rightarrow$ position"),
    "lanl_three_story": ("three-story frame", "shaker force $\\rightarrow$ 3rd-floor acceleration"),
    "wiener_hammerstein": ("electronic circuit", "voltage $\\rightarrow$ voltage"),
}


def table_benchmarks():
    """Data of each benchmark: system, signals, number of estimation and validation samples."""
    from common import examples

    rows = []
    for key, name, ex, data in examples():
        sysname, sig = DESCRIPTION[key]
        rows.append(f"{SHORT[key]} & {sysname} & {sig} & {len(data[1])} & {len(data[3])} \\\\")
    write("benchmarks", r"""\begin{tabularx}{\linewidth}{@{}lLLrr@{}}
\toprule
\rowcolor{white}
Benchmark & System & Input $\rightarrow$ output & Estimation & Validation \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
""")


def table_calibration():
    """Cost models: measured instruction costs of each processor next to the theoretical ones."""
    cals = available("calibration")
    rows = []
    for m, c in cals.items():
        lat, thr = c["processor"]["latency"], c["processor"]["throughput"]
        cpu = c["machine"]["cpu"].replace("(R)", "").replace("(TM)", "").replace("  ", " ")
        rows.append(rf"{cpu}, latency & {lat['add']['median_ns']:.3f} & {lat['mult']['median_ns']:.3f} & {lat['rho']:.2f} \\")
        rows.append(rf"{cpu}, throughput & {thr['add']['median_ns']:.3f} & {thr['mult']['median_ns']:.3f} & {thr['rho']:.2f} \\")
    rows.append(r"\midrule")
    rows.append(r"Uniform operation count & 1 & 1 & 1.00 \\")
    rows.append(r"Toom-3, 64-bit words & $64$ & $64^{\log_3 5}$ & 6.92 \\")
    rows.append(r"Karatsuba, 64-bit words~\cite{Naz23} & $64$ & $64^{\log_2 3}$ & 11.39 \\")
    rows.append(r"Schoolbook, 64-bit words & $64$ & $64^{2}$ & 64.00 \\")
    write("calibration", r"""\begin{tabular}{lrrr}
\toprule
Cost model & $t_{+}$ & $t_{\times}$ & $\rho$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def pooled_energy(e, dom):
    """Energy per sample = pooled dynamic power x measured time per sample.

    The dynamic power of one busy core does not depend measurably on the model: the per-model medians
    scatter within the noise of the counters, so the median over all runs of all models is used, and
    its interquartile range gives the uncertainty band. Returns ({(key, model): nJ}, power stats)."""
    import numpy as np

    runs = {}  # methods that select the same model share its runs, which are counted once
    for bb in e["benchmarks"].values():
        for x in bb["models"]:
            for r in x["repeats"]:
                runs[(r["seconds"], r["samples"])] = r
    p = np.array([r["busy_w"][dom] - r["idle_w"][dom] for r in runs.values()])
    med, lo, hi = np.median(p), *np.percentile(p, [25, 75])
    out = {}
    for key, bb in e["benchmarks"].items():
        for x in bb["models"]:
            k = x["kind"] if x["kind"] == "standard" else x["method"]
            out[(key, k)] = med * x["ns_per_sample"]
    return out, {"median_w": med, "q1_w": lo, "q3_w": hi}


def table_energy():
    for m, e in available("energy").items():
        if not e.get("available"):
            continue
        if any("method" not in x for bb in e["benchmarks"].values() for x in bb["models"]):
            print(f"energy_{m}: results without decision methods, rerun exp_energy.py")
            continue
        dom = "rapl_package0_pp0" if m == "windows" else "cpu"
        nj, _ = pooled_energy(e, dom)
        rows = []
        for key, bb in e["benchmarks"].items():
            ref = nj[(key, "accurate")]
            cells = []
            for g in METHODS:
                v = nj[(key, g)]
                cells.append(f"{v:.1f}" if g == "accurate" else f"{v:.1f} ({100 * (v / ref - 1):+.0f}\\,\\%)")
            rows.append(f"{SHORT[key]} & " + " & ".join(cells) + r" \\")
        write(f"energy_{m}", r"\begin{tabular}{l" + "r" * len(METHODS) + r"""}
\toprule
Benchmark & """ + " & ".join(METHOD_HEAD[w] for w in METHODS) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def rho_points(r):
    """Named cost models on the rho grid: theoretical ones and every measured one."""
    pts = dict(r["theory"])
    pts.update(r["measured"])
    grid = r["rhos"]
    return {name: min(range(len(grid)), key=lambda i: abs(grid[i] - v)) for name, v in pts.items()}


HARDWARE = (0.5, 2.0)  # range of rho measured on current floating-point hardware (Table calibration)


def table_rho():
    """Stability of the Green choice in rho: for how many of the decision methods the chosen model is the same
    over the hardware range, over the whole sweep, and at the measured rho vs each theoretical model."""
    for m, r in available("rho").items():
        rhos = r["rhos"]
        pts = rho_points(r)
        meas = [i for n, i in pts.items() if n.endswith(": latency")]
        ref = meas[0] if meas else pts["uniform"]
        hw = [i for i, v in enumerate(rhos) if HARDWARE[0] <= v <= HARDWARE[1]]
        theories = ["uniform", "Toom-3", "Karatsuba", "schoolbook"]
        rows = []
        for key, b in r["benchmarks"].items():
            ch = {w: b["choice"][w] for w in r["methods"]}
            n = len(r["methods"])
            const_hw = sum(len({c[i] for i in hw}) == 1 for c in ch.values())
            const_all = sum(len(set(c)) == 1 for c in ch.values())
            same_theory = [sum(c[pts[t]] == c[ref] for c in ch.values()) for t in theories]
            rows.append(f"{SHORT[key]} & {const_hw}/{n} & {const_all}/{n} & " + " & ".join(f"{s}/{n}" for s in same_theory) + r" \\")
        write(f"rho_agreement_{m}", r"""\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Same model at sampled $\rho\in$} & \multicolumn{4}{c}{Same model as at the measured $\rho$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}
Benchmark & $[""" + f"{HARDWARE[0]:g}, {HARDWARE[1]:g}" + r"""]$ & $[""" + f"{rhos[0]:g}, {rhos[-1]:g}" + r"""]$ & uniform & Toom-3 & Karatsuba & schoolbook \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")




def table_platforms():
    """Software arithmetics: measured costs, rho, and the number of decision methods whose Green model changes
    with respect to the 64-bit floating-point calibration."""
    for m, d in available("platforms").items():
        names = list(d["arithmetics"])
        rows = []
        for n in names:
            c = d["arithmetics"][n]
            cells = [str(sum(not r["same_as_fp64"] for r in d["benchmarks"][k][n])) for k in d["benchmarks"]]
            rows.append(f"{n} & {c['t_add_ns']:.1f} & {c['t_mult_ns']:.1f} & {c['rho']:.2f} & " + " & ".join(cells) + r" \\")
        keys = list(d["benchmarks"])
        write(f"platforms_{m}", r"\begin{tabular}{lrrr" + "c" * len(keys) + r"""}
\toprule
 & & & & \multicolumn{""" + str(len(keys)) + r"""}{c}{Methods with a different Green model (of 6)} \\
\cmidrule(lr){5-""" + str(4 + len(keys)) + r"""}
Arithmetic & $t_+$ (ns) & $t_\times$ (ns) & $\rho$ & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_families():
    """Every family on every benchmark: the Green model of every decision method, as operations (a + b)
    and validation R^2; a dagger marks families with no candidate above the minimum test R^2."""
    sel = available("selection")
    for m, b in available("benchmarks").items():
        fams = b.get("families") or []
        rows = []
        for key, bb in b["benchmarks"].items():
            for i, fam in enumerate(fams):
                r = bb["families"][fam]
                ms = r["models"]
                g = {x["method"]: x for x in ms if x["kind"] == "green"}
                adm = sel.get(m, {}).get("families", {}).get(fam, {}).get(key, {}).get("n_admissible", 1)

                def cell(x):
                    v = x["val_r2"]
                    return f"{x['n_add'] + x['n_mult']} ({'div.' if v is None else ('$<0$' if v < 0 else f'{v:.3f}')})"
                label = SHORT[key] if i == 0 else ""
                mark = r"$^\dagger$" if adm == 0 else ""
                rows.append(f"{label} & {fam}{mark} & " + " & ".join(cell(g[w]) for w in METHODS) + r" \\")
            rows.append(r"\midrule")
        rows[-1] = r"\bottomrule"
        head = " & ".join(METHOD_HEAD[w] for w in METHODS)
        write(f"families_{m}", r"""\begin{tabular}{ll""" + "c" * len(METHODS) + r"""}
\toprule
Benchmark & Family & """ + head + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\end{tabular}
""")


def table_same_terms_families():
    """Per family: largest difference in operations among admissible candidates with the same number of terms."""
    for m, d in available("selection").items():
        if "families" not in d:
            continue
        keys = list(d["benchmarks"])
        rows = []
        for fam, per in d["families"].items():
            cells = []
            for k in keys:
                e = per.get(k, {})
                if not e.get("n_admissible"):
                    cells.append("--")
                    continue
                spread = max((v["max_ops"] - v["min_ops"] for v in e["same_terms_different_ops"].values()), default=0)
                cells.append(str(spread))
            rows.append(f"{fam} & " + " & ".join(cells) + r" \\")
        write(f"same_terms_families_{m}", r"\begin{tabular}{l" + "c" * len(keys) + r"""}
\toprule
Family & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_tools():
    """Compact comparison with the selection methods of other tools (NARX structure of the Standard
    identification): terms and validation R^2 of each method on each benchmark."""
    for m, b in available("baselines").items():
        keys = list(b["benchmarks"])
        ext = {}
        for file, field, label in (("external_tools", "NonSysId", "NonSysId"),
                                   ("external_tools", "SITB_nlarx", "MATLAB \\texttt{nlarx}"),
                                   ("external_narmax_r", None, "R narmax")):
            path = PAPER / "results" / m / f"{file}.json"
            if path.exists():
                d = json.loads(path.read_text(encoding="utf-8"))
                ext[label] = {k: (d.get(k, {}).get(field, {}) if field else d.get(k, {})) for k in keys}

        def cell(r):
            if not r:
                return "--"
            if "error" in r:
                return "failed"
            v = None if r.get("diverged") else r.get("val_r2")
            t = r.get("n_terms", r.get("terms"))
            size = f"{r['n_add'] + r['n_mult']}/{t}" if "n_add" in r else f"--/{t}"  # operations / terms
            return f"{size} ({'div.' if v is None else ('$<0$' if v < 0 else f'{v:.3f}')})"
        bench = available("benchmarks").get(m, {}).get("benchmarks", {})
        rows = []
        for w in METHODS:  # the Green menu of the latency-calibrated NARX identification
            green = {k: next((g for g in bench[k]["runs"]["latency"]["models"]
                              if g["kind"] == "green" and g["method"] == w), None) if k in bench else None
                     for k in keys}
            rows.append(f"GreenBox {METHOD_NAME[w]} & " + " & ".join(
                cell(green[k] and {**green[k], "diverged": False}) for k in keys) + r" \\")
        terms = available("terms").get(m, {}).get("benchmarks", {})
        if terms:  # the same Green identification with the number of terms as complexity
            rows.append(r"GreenBox $p=2$, terms & " + " & ".join(
                cell({**terms[k]["NARX"]["terms"][BALANCED], "diverged": False}) if k in terms else "--"
                for k in keys) + r" \\")
        rows.append(r"\midrule")
        for meth in ("Classical ERR + AIC", "Classical ERR + BIC", "SysIdentPy FROLS + AIC", "SysIdentPy FROLS + BIC"):
            rows.append(f"{meth} & " + " & ".join(cell(b["benchmarks"][k]["methods"].get(meth)) for k in keys) + r" \\")
        for label, per in ext.items():
            rows.append(f"{label} & " + " & ".join(cell(per[k]) for k in keys) + r" \\")
        write(f"tools_{m}", r"\begin{tabular}{l" + "c" * len(keys) + r"""}
\toprule
\rowcolor{white}
Method & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_mcu():
    """Emulated microcontrollers: instructions per addition and multiplication, rho, and the number of
    decision methods whose Green NARX model differs from the one selected at rho = 1."""
    for m, d in available("mcu").items():
        keys = list(d["benchmarks"])
        rows = []
        for tp, c in d["targets"].items():
            cells = []
            for k in keys:
                t = d["benchmarks"][k]["targets"].get(tp)
                cells.append("0" if t is None else str(t["n_changed"]))
            core, prec = tp.split(", ")
            rows.append(f"{core} & {prec} & {c['t_add']:.0f} & {c['t_mult']:.0f} & {c['rho']:.2f} & " + " & ".join(cells)
                        + r" \\")
        write(f"mcu_{m}", r"\begin{tabular}{llrrr" + "c" * len(keys) + r"""}
\toprule
 & & \multicolumn{2}{c}{Instructions} & & \multicolumn{""" + str(len(keys)) + r"""}{c}{Methods with a different Green model (of 6)} \\
\cmidrule(lr){3-4}\cmidrule(lr){6-""" + str(5 + len(keys)) + r"""}
Core & Precision & $+$ & $\times$ & $\rho$ & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_fpga():
    """Soft-core processor (MicroBlaze-V, cycle-exact simulation): cycles per addition and multiplication, rho,
    fit of the predicted complexity to the measured cycles per sample, and the number of decision methods whose Green
    NARX model differs from the one selected at rho = 1."""
    for m, d in available("fpga").items():
        keys = list(d["selection"]["benchmarks"])
        rows = []
        for cfg, per in d["targets"].items():
            for prec, c in per.items():
                tp = f"{cfg}, {prec}"
                f = d["fit"][tp]
                cells = [str(d["selection"]["benchmarks"][k][tp]["n_changed"]) for k in keys]
                rows.append(f"{cfg} & {prec} & {c['t_add']:.0f} & {c['t_mult']:.0f} & {c['rho']:.2f} & "
                            f"{f['r2']:.3f} & {f['slope']:.2f} & " + " & ".join(cells) + r" \\")
        write(f"fpga_{m}", r"\begin{tabular}{llrrrcc" + "c" * len(keys) + r"""}
\toprule
 & & \multicolumn{2}{c}{Cycles} & & \multicolumn{2}{c}{Fit} & \multicolumn{""" + str(len(keys)) + r"""}{c}{Methods with a different model (of 6)} \\
\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(lr){8-""" + str(7 + len(keys)) + r"""}
Core & Precision & $+$ & $\times$ & $\rho$ & $R^2$ & slope & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_terms():
    """Operations against terms as the complexity of the Green criterion: per benchmark and family, the number of
    decision methods (of 6) whose choice differs, and how many distinct models of each choice are dominated by a model of the
    other choice (no more operations and no lower test R^2)."""
    for m, d in available("terms").items():
        keys = list(d["benchmarks"])
        fams = list(next(iter(d["benchmarks"].values())))

        def dominated(S, T):
            return sum(any(t[0] <= s[0] and t[1] >= s[1] and t != s for t in T) for s in S - T)

        rows = []
        for fam in fams:
            cells = []
            for k in keys:
                r = d["benchmarks"][k][fam]
                o, t = r["operations"], r["terms"]
                diff = sum(o[w]["ops"] != t[w]["ops"] or o[w]["n_terms"] != t[w]["n_terms"] for w in o)
                O = {(v["ops"], v["test_r2"]) for v in o.values()}
                T = {(v["ops"], v["test_r2"]) for v in t.values()}
                cells.append(f"{diff} / {dominated(T, O)} / {dominated(O, T)}")
            rows.append(f"{fam} & " + " & ".join(cells) + r" \\")
        write(f"terms_{m}", r"\begin{tabular}{l" + "c" * len(keys) + r"""}
\toprule
Family & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")


def table_splits():
    """Green NARX models for three sizes of the test part: operations (validation R^2) for every decision method."""
    t = available("terms")
    b = available("benchmarks")
    for m, d in t.items():
        keys = list(d["splits"])
        rows = []
        for w in METHODS:
            for frac in ("0.2", "0.3", "0.4"):
                cells = []
                for k in keys:
                    if frac == "0.3":
                        g = next((g for g in b[m]["benchmarks"][k]["runs"]["latency"]["models"]
                                  if g["kind"] == "green" and g["method"] == w), None)
                        v = g and {"ops": g["n_add"] + g["n_mult"], "val_r2": g["val_r2"]}
                    else:
                        v = d["splits"][k][frac].get(w)
                    cells.append(f"{v['ops']} ({r2(v['val_r2'])})" if v else "--")
                lead = rf"\multirow{{3}}{{*}}{{{METHOD_NAME[w]}}}" if frac == "0.2" else ""
                rows.append(f"{lead} & {int(float(frac) * 100)}" + r"\,\% & " + " & ".join(cells) + r" \\")
            rows.append(r"\midrule")
        write(f"splits_{m}", r"\begin{tabular}{cc" + "c" * len(keys) + r"""}
\toprule
Method & Test part & """ + " & ".join(SHORT[k] for k in keys) + r""" \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
""")


def main():
    table_benchmarks()
    table_calibration()
    table_families()
    table_same_terms_families()
    table_mcu()
    table_fpga()
    table_platforms()
    table_rho()
    table_energy()
    table_tools()
    table_terms()
    table_splits()


if __name__ == "__main__":
    main()
