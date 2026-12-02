"""Figures of the paper (PDF, vector) from results/<machine>/*.json.

    python paper/experiments/make_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from make_tables import MACHINES, SHORT, available  # noqa: E402
from common import BALANCED, METHODS, PAPER  # noqa: E402

# SHORT holds LaTeX names for the tables; matplotlib prints "--" literally, so use an en dash
SHORT = {k: v.replace("--", "–") for k, v in SHORT.items()}

FIG = PAPER / "figures"
# Palette of the GreenBox software (web/style.css, assets/logo.svg); same values as paper/tikz/palette.tex
PALETTE = {"ink": "#1C0118", "muted": "#4F5450", "green": "#2A7F62", "green_dark": "#254D32", "sage": "#BDC4A7",
           "standard": "#D34E24", "blue": "#376996", "sand": "#5C4500", "grid": "#DBE2D8"}
plt.rcParams.update({
    "font.size": 9, "font.family": "serif", "figure.dpi": 150, "pdf.fonttype": 42,
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "text.color": PALETTE["ink"], "axes.labelcolor": PALETTE["ink"], "axes.edgecolor": PALETTE["ink"],
    "axes.linewidth": 0.9, "xtick.color": PALETTE["ink"], "ytick.color": PALETTE["ink"],
    "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=[PALETTE[k] for k in ("green", "blue", "standard", "green_dark", "sage", "sand")]),
})
MODEL_CMAP = None  # set below
COLORS = {"standard": PALETTE["standard"], "green": PALETTE["green"], "cal": PALETTE["green"], "kar": PALETTE["muted"]}


def _model_cmap():
    from matplotlib.colors import ListedColormap
    # distinct but harmonious colours from the app palette and their tints, for "which model" maps
    return ListedColormap(["#2A7F62", "#BDC4A7", "#376996", "#E8A58F", "#254D32", "#9BB8D3", "#D7DEC6",
                           "#D34E24", "#7FB7A2", "#5C4500", "#C9D7E6", "#F6EFD9"])


def green_ramp(t):
    """Sequential ramp of the GreenBox app for Green models: sage -> green -> dark green, t in [0, 1]."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("gb", [PALETTE["sage"], PALETTE["green"], PALETTE["green_dark"]])(t)


def out(fig, name):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    for ax in fig.axes:  # log axes: labels only at 1, 2, 5 x 10^k, in plain numbers (minor labels overlap)
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                lo, hi = sorted(ax.get_ylim() if axis is ax.yaxis else ax.get_xlim())
                subs = (1.0, 2.0, 5.0) if hi / lo < 300 else (1.0,)
                axis.set_major_locator(LogLocator(base=10, subs=subs))
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                axis.set_minor_formatter(NullFormatter())
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


MODEL_CMAP = _model_cmap()


def fig_calibration():
    cals = available("calibration")
    if not cals:
        return
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    names, vals = [], []
    for m, c in cals.items():
        for kind in ("latency", "throughput"):
            names.append(f"{MACHINES[m]}\n{kind}")
            vals.append(c["processor"][kind]["rho"])
    ax.bar(range(len(vals)), vals, 0.6, color=COLORS["cal"], edgecolor=PALETTE["ink"], linewidth=0.6)
    for name, v, ls in (("uniform", 1.0, "-"), ("Toom-3", 64 ** 0.465, ":"), ("Karatsuba", 64 ** 0.585, "--"),
                        ("schoolbook", 64.0, "-.")):
        ax.axhline(v, color=COLORS["kar"], lw=0.8, ls=ls)
        ax.text(len(vals) - 0.45, v, f" {name}", va="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(vals)), names, fontsize=7)
    ax.set_xlim(-0.6, len(vals) + 0.4)
    ax.set_ylabel(r"$\rho = t_\times / t_+$")
    ax.set_title("Measured instruction cost ratio vs. theoretical cost models", fontsize=9)
    out(fig, "calibration")


TOOL_MARKERS = {"Classical ERR + AIC": ("ERR + AIC", "#C48A1A", "s"), "Classical ERR + BIC": ("ERR + BIC", "#C48A1A", "D"),
                "SysIdentPy FROLS + AIC": ("SysIdentPy AIC", PALETTE["blue"], "^"),
                "SysIdentPy FROLS + BIC": ("SysIdentPy BIC", PALETTE["blue"], "v")}


# short labels of the decision methods on the Pareto set
METHOD_SHORT = {"cheapest": "min $C$", "epsilon": r"$\varepsilon$", "weighted": "$p{=}1$", "euclidean": "$p{=}2$",
                "tchebycheff": r"$p{=}\infty$", "accurate": "min $E$"}


def fig_tradeoff():
    """NARX: admissible candidates on the test part (test error against operations per sample), their Pareto
    front, and the candidate each decision method picks (labelled with the methods that pick it)."""
    for m, b in available("benchmarks").items():
        keys = list(b["benchmarks"])
        t_add = b["cost_models"]["latency"]["t_add_ns"]
        fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.4))
        axes = list(np.ravel(axs))
        handles, labels = {}, []
        for ax, key in zip(axes, keys):
            run = b["benchmarks"][key]["runs"]["latency"]
            pool = run["pool"]
            adm = np.array(pool["admissible"], dtype=bool)
            ops = np.round(np.array(pool["complexity"], dtype=float)[adm] / t_add)  # a + rho b, rho = 1.00
            err = np.sqrt(np.clip(1 - np.array(pool["holdout_r2"], dtype=float)[adm], 1e-8, None))
            h = ax.scatter(ops, err, s=4, color=PALETTE["sage"], alpha=0.45, lw=0, zorder=1)
            handles.setdefault("admissible candidates", h)
            order = np.lexsort((err, ops))
            fx, fy = [], []
            for i in order:
                if not fy or err[i] < fy[-1] - 1e-12:
                    fx.append(ops[i])
                    fy.append(err[i])
            h, = ax.step(fx, fy, where="post", color=PALETTE["ink"], lw=0.8, ls=":", zorder=2)
            handles.setdefault("Pareto front", h)
            pts = {}
            for g in (g for g in run["models"] if g["kind"] == "green"):
                k = (g["n_add"] + g["n_mult"], float(np.sqrt(max(1 - g["holdout_r2"], 1e-8))))
                pts.setdefault(k, []).append(g["method"])
            xs, ys = [k[0] for k in pts], [k[1] for k in pts]
            shade = [0.25 + 0.75 * max(METHODS.index(w) for w in ws) / (len(METHODS) - 1) for ws in pts.values()]
            h = ax.scatter(xs, ys, s=30, c=[green_ramp(s) for s in shade], edgecolors=PALETTE["ink"], linewidths=0.5,
                           zorder=3)
            handles.setdefault("Green models (methods labelled)", h)
            labels.append((ax, [(x, y, ", ".join(METHOD_SHORT[w] for w in ws)) for (x, y), ws in pts.items()]))
            ax.set_xscale("log")
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo / 1.8, hi * 1.3)  # room for the labels below the front
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0 / 1.6, x1 * 1.3)
            ax.set_title(SHORT[key], fontsize=8)
            ax.set_xlabel("operations per sample", fontsize=8)
        for i in (0, 3):
            axes[i].set_ylabel(r"test error $E=\sqrt{1-R^2_{\mathrm{test}}}$", fontsize=8)
        axes[-1].axis("off")
        axes[-1].legend(list(handles.values()), list(handles.keys()), loc="center", frameon=False, fontsize=8)
        fig.tight_layout()
        below = [(-4, -3, "right", "top"), (0, -7, "center", "top"), (-6, 0, "right", "center"), (4, -4, "left", "top"),
                 (-4, 3, "right", "bottom"), (6, 0, "left", "center"), (4, 3, "left", "bottom"), (0, 7, "center", "bottom")]
        for ax, items in labels:  # the region below and left of the Pareto front holds no candidate
            _place_labels(fig, ax, items, fontsize=8, offs=below)
        out(fig, f"tradeoff_{m}")


def _place_labels(fig, ax, items, fontsize=7, offs=None, max_points=200):
    """Label points without overlapping other labels, the points, or the axes edges (greedy over 8 positions).
    Point clouds with more than max_points markers (the candidates) are not obstacles."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform([(x, y) for x, y, _ in items])
    h = 3.5 * fig.dpi / 72  # half-size of a marker
    taken = []
    for coll in ax.collections:  # Green points and markers of the other tools
        if len(coll.get_offsets()) > max_points:
            continue
        for px, py in coll.get_offset_transform().transform(coll.get_offsets()):
            taken.append((px - h, py - h, px + h, py + h))
    for line in ax.lines:  # the Green path, sampled along each segment
        xy = line.get_transform().transform(line.get_xydata())
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            for t in np.linspace(0.2, 0.8, 4):
                px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                taken.append((px - 1, py - 1, px + 1, py + 1))
    box = ax.get_window_extent()
    offs = offs or [(4, 3, "left", "bottom"), (4, -3, "left", "top"), (-4, 3, "right", "bottom"), (-4, -3, "right", "top"),
            (0, 6, "center", "bottom"), (0, -6, "center", "top"), (6, 0, "left", "center"), (-6, 0, "right", "center")]
    for (x, y, lab), (px, py) in zip(items, pts):
        best = None
        for dx, dy, ha, va in offs:
            t = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=PALETTE["ink"])
            e = t.get_window_extent(r)
            bb = (e.x0, e.y0, e.x1, e.y1)
            hits = sum(not (bb[2] < o[0] or bb[0] > o[2] or bb[3] < o[1] or bb[1] > o[3]) for o in taken)
            inside = bb[0] >= box.x0 and bb[2] <= box.x1 and bb[1] >= box.y0 and bb[3] <= box.y1
            score = hits + (0 if inside else 5)
            if best is None or score < best[0]:
                if best:
                    best[1].remove()
                best = (score, t, bb)
            else:
                t.remove()
            if score == 0:
                break
        taken.append(best[2])


def fig_terms_ops():
    """Operations against number of terms for every admissible Green NARX candidate (two benchmarks), coloured by
    test error, with the Green model of every decision method and the ERR/SysIdentPy (BIC) models marked."""
    from matplotlib.colors import LogNorm

    base = available("baselines")
    for m, b in available("benchmarks").items():
        t_add = b["cost_models"]["latency"]["t_add_ns"]
        t_mul = b["cost_models"]["latency"]["t_mult_ns"]
        rho = t_mul / t_add
        keys = ["dc_motor", "wiener_hammerstein"]
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
        items = []
        for ax, key in zip(axes, keys):
            run = b["benchmarks"][key]["runs"]["latency"]
            pool = run["pool"]
            adm = np.array(pool["admissible"], dtype=bool)
            terms = np.array(pool["n_terms"], dtype=float)[adm]
            ops = np.round(np.array(pool["complexity"], dtype=float)[adm] / t_add)  # a + rho b, rho = 1.00
            err = np.sqrt(np.clip(1 - np.array(pool["holdout_r2"], dtype=float)[adm], 1e-6, None))
            jit = (np.random.default_rng(0).random(len(terms)) - 0.5) * 0.35
            sc = ax.scatter(terms + jit, ops, c=err, cmap="viridis_r", norm=LogNorm(), s=5, alpha=0.6, lw=0, zorder=1)
            pts = {}  # every decision method, grouped by the model it selects
            for g in (g for g in run["models"] if g["kind"] == "green"):
                pts.setdefault((g["n_terms"], g["n_add"] + g["n_mult"]), []).append(g["method"])
            for (x, y), ws in pts.items():
                ax.scatter([x], [y], marker="*", s=110, edgecolors=PALETTE["ink"], lw=0.5, zorder=3,
                           color=green_ramp(0.25 + 0.75 * max(METHODS.index(w) for w in ws) / (len(METHODS) - 1)))
            items.append((ax, [(x, y, ", ".join(METHOD_SHORT[w] for w in ws)) for (x, y), ws in pts.items()]))
            for meth, (lab, col, mk) in TOOL_MARKERS.items():
                if "BIC" not in meth:
                    continue
                r = base.get(m, {}).get("benchmarks", {}).get(key, {}).get("methods", {}).get(meth)
                if r:
                    ax.scatter([r["n_terms"]], [r["n_add"] + r["n_mult"]], marker=mk, s=40, facecolors="none",
                               edgecolors=col, linewidths=1.2, zorder=3, label=lab)
            lo = np.arange(1, terms.max() + 1)
            ax.plot(lo, 2 * lo - 1, color=PALETTE["ink"], lw=1.0, ls="--", zorder=0,
                    label="minimum: all terms linear\n($p$ terms, $2p-1$ operations)")
            ax.set_title(SHORT[key], fontsize=9)
            ax.set_xlabel("number of terms $p$", fontsize=9)
            ax.set_ylabel("operations per sample", fontsize=9)
            ax.tick_params(labelsize=8)
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
        cb = fig.colorbar(sc, ax=list(axes), pad=0.01, fraction=0.04)
        cb.set_label("test error $E=\\sqrt{1-R^2}$ (lower is better)", fontsize=8.5)
        cb.ax.tick_params(labelsize=8)
        right = [(6, -4, "left", "top"), (8, 0, "left", "center"), (2, -9, "left", "top"), (6, 4, "left", "bottom"),
                 (-6, 4, "right", "bottom"), (-8, 0, "right", "center"), (0, 9, "center", "bottom"), (-6, -4, "right", "top")]
        for ax, its in items:  # no candidate lies below the dashed line, so labels go to the lower right
            _place_labels(fig, ax, its, fontsize=8, offs=right)
        out(fig, f"terms_ops_{m}")


def fig_runtime():
    for m, r in available("runtime").items():
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
        for ax, (pk, mk, title, fit) in zip(axes, (("pred_processor_ns", "meas_c_ns", "C -O2, latency calibration",
                                                    "C -O2 vs processor prediction"),
                                                   ("pred_python_ns", "meas_python_ns", "Python", "Python vs Python calibration"))):
            for key, bb in r["benchmarks"].items():
                ax.plot([x[pk] for x in bb["models"]], [x[mk] for x in bb["models"]], "o", ms=4, mec=PALETTE["ink"],
                        mew=0.4, label=SHORT[key])
            f = r["fit"][fit]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("predicted cost (ns/sample)")
            ax.set_ylabel("measured time (ns/sample)")
            ax.set_title(f"{title}: $R^2$ = {f['r2']:.3f}", fontsize=9)
        axes[0].legend(frameon=False, fontsize=6.5)
        fig.tight_layout()
        out(fig, f"runtime_{m}")


def fig_energy():
    for m, e in available("energy").items():
        if not e.get("available"):
            continue
        dom = "rapl_package0_pp0" if m == "windows" else "cpu"
        from make_tables import pooled_energy

        nj, pw = pooled_energy(e, dom)
        keys = list(e["benchmarks"])
        fig, ax = plt.subplots(figsize=(6.5, 2.4))
        w = 0.8 / len(METHODS)
        for j, kind in enumerate(METHODS):  # one bar per decision method, cheapest (light) to most accurate (dark)
            lab, col = METHOD_SHORT[kind], green_ramp(j / (len(METHODS) - 1))
            vals = [nj[(key, kind)] for key in keys]
            # band of the pooled dynamic power (interquartile range over all runs)
            err = [[v * (1 - pw["q1_w"] / pw["median_w"]), v * (pw["q3_w"] / pw["median_w"] - 1)] for v in vals]
            ax.bar(np.arange(len(keys)) + (j - (len(METHODS) - 1) / 2) * w, vals, w, yerr=np.array(err).T, capsize=1.5, color=col, label=lab,
                   edgecolor=PALETTE["ink"], linewidth=0.5, error_kw={"ecolor": PALETTE["ink"], "lw": 0.8})
        ax.set_xticks(np.arange(len(keys)), [SHORT[k] for k in keys], fontsize=8)
        ax.set_ylabel("energy (nJ/sample)")
        ax.legend(frameon=False, fontsize=8, ncol=len(METHODS))
        out(fig, f"energy_{m}")


HARDWARE_RHO = (0.5, 2.0)
RHO_LINE = "#D35400"  # orange: measured and theoretical cost ratios


def fig_rho(keys_sel=None, fname="rho"):
    """Display equal-operation groups at sampled rho values, not certified intervals.

    Bar edges are display midpoints in log rho. Small ticks show sampled values.
    A group can contain different models, each shaded by its validation error E.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm, to_rgb
    from matplotlib.patches import FancyBboxPatch, Rectangle

    from make_tables import rho_points

    cmap = plt.get_cmap("viridis_r")  # as the test error of Fig. terms-ops
    for m, r in available("rho").items():
        keys = [k for k in (keys_sel or r["benchmarks"]) if k in r["benchmarks"]]
        rhos = np.array(r["rhos"])
        lr = np.log10(rhos)
        # bar edges halfway (in log rho) between computed values
        edges = np.concatenate([[lr[0] - 0.08], (lr[1:] + lr[:-1]) / 2, [lr[-1] + 0.08]])
        nW = len(METHODS)
        operation_counts = {key: {model["id"]: model["n_add"] + model["n_mult"]
                                  for model in r["benchmarks"][key]["models"]} for key in keys}
        groups = {}
        # Reserve a label lane only above rows containing narrow operation groups.
        row_positions = {}
        heights = []
        for key in keys:
            positions = []
            offset = 0
            for row, method in enumerate(METHODS):
                positions.append(row + offset)
                ids = r["benchmarks"][key]["choice"][method]
                counts = operation_counts[key]
                starts = [0] + [j for j in range(1, len(ids))
                                if counts[ids[j]] != counts[ids[j - 1]]]
                groups[key, method] = list(zip(starts, starts[1:] + [len(ids)]))
                if any(edges[end] - edges[start] - 0.02 <= 0.07
                       for start, end in groups[key, method]):
                    offset += 0.8
            row_positions[key] = positions
            heights.append(nW + offset)
        fig, axes = plt.subplots(len(keys), 1,
                                 figsize=(6.6, 1.4 * sum(heights) / nW + 0.7),
                                 sharex=True, gridspec_kw={"height_ratios": heights})
        pts = rho_points(r)
        # validation NRMSE of every selected model, on one log scale for all benchmarks
        err = {k: {mm["id"]: np.sqrt(max(1 - mm["val_r2"], 1e-12)) for mm in r["benchmarks"][k]["models"]} for k in keys}
        allE = [e for d in err.values() for e in d.values()]
        norm = LogNorm(min(allE), max(allE))
        for ax, key in zip(axes, keys):
            b = r["benchmarks"][key]
            ops = operation_counts[key]
            ax.patch.set_alpha(0)  # the hardware band is drawn behind all panels, on the figure
            for row, w in zip(row_positions[key], METHODS):
                labels_outside = []
                ids = b["choice"][w]
                for start, end in groups[key, w]:
                    padding = min(0.01, (edges[end] - edges[start]) * 0.12)
                    x0, x1 = edges[start] + padding, edges[end] - padding
                    rounding = min(0.05, (x1 - x0) / 2)
                    outline = FancyBboxPatch((x0, row - 0.36), x1 - x0, 0.72,
                                             boxstyle=f"round,pad=0,rounding_size={rounding}",
                                             fc="none", ec=PALETTE["ink"], lw=0.4, zorder=2.1)
                    ax.add_patch(outline)
                    # Preserve each model's error colour inside the joined outline.
                    changes = [start] + [j for j in range(start + 1, end) if ids[j] != ids[j - 1]]
                    segments = []
                    for left, right in zip(changes, changes[1:] + [end]):
                        lo, hi = max(x0, edges[left]), min(x1, edges[right])
                        fc = cmap(norm(err[key][ids[left]]))
                        fill = Rectangle((lo, row - 0.36), hi - lo, 0.72,
                                         fc=fc, ec="none", zorder=2)
                        ax.add_patch(fill)
                        fill.set_clip_path(outline)
                        segments.append((lo, hi, fc))
                    # Keep one count in the widest existing segment of the group.
                    lo, hi, fc = max(segments, key=lambda segment: segment[1] - segment[0])
                    o = ops[ids[start]]
                    if x1 - x0 > 0.07:
                        lum = np.dot(to_rgb(fc), (0.299, 0.587, 0.114))
                        ax.text((lo + hi) / 2, row, f"{o}", ha="center", va="center", fontsize=8.5, zorder=3,
                                color="white" if lum < 0.5 else PALETTE["ink"])
                    else:
                        labels_outside.append(((x0 + x1) / 2, o))
                if labels_outside:
                    # Spread neighbouring callouts while retaining their exact targets.
                    centres = np.array([x for x, _ in labels_outside])
                    label_x = centres.copy()
                    for j in range(1, len(label_x)):
                        label_x[j] = max(label_x[j], label_x[j - 1] + 0.14)
                    label_x += centres.mean() - label_x.mean()
                    for (target, count), xpos in zip(labels_outside, label_x):
                        ax.annotate(str(count), xy=(target, row + 0.34),
                                    xytext=(xpos, row + 0.95), ha="center", va="center",
                                    fontsize=8.5, color=PALETTE["ink"], zorder=5,
                                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
                                    arrowprops={"arrowstyle": "-", "color": PALETTE["ink"],
                                                "lw": 0.6, "shrinkA": 1, "shrinkB": 0})
                ax.plot(lr, np.full_like(lr, row - 0.46), linestyle="none", marker="|",
                        markersize=3, markeredgewidth=0.5, color=PALETTE["ink"], zorder=4)
            ax.set_yticks(row_positions[key], [METHOD_SHORT[w] for w in METHODS], fontsize=8)
            ax.set_ylim(-0.6, heights[keys.index(key)] - 0.4)
            ax.set_ylabel(SHORT[key], fontsize=10, labelpad=6)
            for name, j in pts.items():
                if ":" in name and not name.endswith(": latency"):
                    continue
                ax.axvline(lr[j], color=RHO_LINE, lw=1.1, ls="--" if ":" in name else ":", zorder=2.5)
            ax.grid(False)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
        ticks = [0.5, 1, 2, 5, 10, 20, 50]
        axes[-1].set_xticks(np.log10(ticks), [f"{t:g}" for t in ticks], fontsize=8.5)
        axes[-1].xaxis.set_minor_locator(plt.NullLocator())
        axes[-1].set_xlim(edges[0], edges[-1])
        axes[-1].set_xlabel(r"$\rho = t_\times / t_+$ (weight of a multiplication relative to an addition)", fontsize=9.5)
        for name, j in pts.items():
            if ":" in name and not name.endswith(": latency"):
                continue
            if ":" not in name and abs(rhos[j] - 1) < 0.05:
                continue
            axes[0].text(lr[j], nW - 0.2, "measured" if ":" in name else name, fontsize=8, ha="center", va="bottom",
                         color=RHO_LINE)
        fig.tight_layout()
        cb = fig.colorbar(ScalarMappable(norm, cmap), ax=list(axes), pad=0.015, fraction=0.025, aspect=50)
        cb.set_label(r"validation error $E_{\mathrm{val}}=\sqrt{1-R^2_{\mathrm{val}}}$", fontsize=9)
        cb.ax.tick_params(labelsize=8)
        cb.outline.set_linewidth(0.4)
        # one hardware band through all panels
        x0 = fig.transFigure.inverted().transform(axes[-1].transData.transform((np.log10(HARDWARE_RHO[0]), 0)))[0]
        x1 = fig.transFigure.inverted().transform(axes[-1].transData.transform((np.log10(HARDWARE_RHO[1]), 0)))[0]
        y0 = axes[-1].get_position().y0
        y1 = axes[0].get_position().y1
        t = axes[0].text(np.log10(HARDWARE_RHO).mean(), nW + 0.45, "hardware range", fontsize=8, ha="center",
                         va="bottom", color="#6E531C")
        fig.canvas.draw()
        y1 = fig.transFigure.inverted().transform((0, t.get_window_extent().y1 + 2))[1]
        fig.patches.append(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, color="#E6CF99",
                                     zorder=-1, lw=0))
        out(fig, f"{fname}_{m}")


# segment of the validation record shown for each benchmark (start, length)
TS_WINDOW = {"dc_motor": (0, 250), "silverbox": (2000, 400), "emps": (0, 2485), "lanl_three_story": (2000, 300),
             "wiener_hammerstein": (5000, 400)}
TS_GREEN = [  # the Green menu in time
    ("GreenBox Green cheapest", "Green cheapest", "#8FBF94", "-", 1.1),
    (f"GreenBox Green {BALANCED}", r"Green $p=2$", PALETTE["green"], "-", 1.3),
    ("GreenBox Green accurate", "Green most accurate", "#0B2A1C", "--", 1.1),
]
TS_TOOLS = [  # other tools (EMPS)
    (f"GreenBox Green {BALANCED}", r"Green $p=2$", PALETTE["green"], "-", 2.0),
    ("GreenBox Green accurate", "Green most accurate", "#0B2A1C", "--", 1.6),
    ("SysIdentPy FROLS + AIC", "SysIdentPy AIC", PALETTE["blue"], ":", 1.7),
    ("SysIdentPy FROLS + BIC", "SysIdentPy BIC", PALETTE["blue"], "-.", 1.6),
    ("NonSysId", "NonSysId", "#7B4FA0", "-", 1.5),
    ("R_narmax", "R narmax", "#9C5B3B", "-", 1.5),
    ("Classical ERR + AIC", "ERR + AIC", "#C48A1A", ":", 1.5),
    ("Classical ERR + BIC", "ERR + BIC", "#C48A1A", "-.", 1.5),
    ("SITB_nlarx", "MATLAB nlarx", "#7A7A7A", "-", 1.4),
]


def _series(d, m, key, mk, n):
    """Simulated validation output of a method, aligned on the validation samples (NaN where not simulated)."""
    if f"{key}|{mk}" in d:
        return d[f"{key}|{mk}"]
    ext = PAPER / "results" / m / "external_sim" / f"{key}_{mk}.csv"
    if not ext.exists():
        return None
    v = np.genfromtxt(ext, delimiter=",", skip_header=1 if mk == "R_narmax" else 0).ravel()
    out = np.full(n, np.nan)
    out[n - len(v):] = v
    return out


def _ts_panel(ax, d, m, key, methods, handles, fit_all=False):
    y = d[f"{key}|measured"]
    a, n = TS_WINDOW[key]
    a = min(a, max(0, len(y) - n))
    idx = np.arange(a, min(len(y), a + n))
    lo, hi = np.nanmin(y[idx]), np.nanmax(y[idx])
    pad = 0.25 * (hi - lo)
    handles.setdefault("measured", ax.plot(idx, y[idx], color="#B8B8B8", lw=3.2, label="measured", zorder=1)[0])
    off, shown = [], [y[idx]]
    for mk, lab, col, ls, lw in methods:
        series = _series(d, m, key, mk, len(y))
        if series is None:
            continue
        seg = series[idx]
        known = seg[~np.isnan(seg)]  # samples before the model's initial lag are empty, not diverged
        if (not len(known) or not np.all(np.isfinite(known))
                or np.max(np.abs(known - (lo + hi) / 2)) > 3 * (hi - lo)):
            off.append(lab)
            continue
        handles.setdefault(lab, ax.plot(idx, seg, color=col, ls=ls, lw=lw, label=lab, zorder=2)[0])
        shown.append(seg)
    if fit_all:  # whole amplitude of every model shown
        lo, hi = np.nanmin(np.concatenate(shown)), np.nanmax(np.concatenate(shown))
        pad = 0.06 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    return off


def fig_timeseries():
    """(a) The Green menu in time on every benchmark; (b) the methods of other tools on EMPS."""
    for m in MACHINES:
        f = PAPER / "results" / m / "timeseries.npz"
        if not f.exists():
            continue
        d = np.load(f)
        keys = [k for k in TS_WINDOW if f"{k}|measured" in d]
        fig, axes = plt.subplots(len(keys), 1, figsize=(6.6, 1.45 * len(keys) + 0.5))
        handles = {}
        for ax, key in zip(np.atleast_1d(axes), keys):
            _ts_panel(ax, d, m, key, TS_GREEN, handles)
            ax.set_title(SHORT[key], fontsize=8, loc="left")
            ax.set_ylabel("output", fontsize=8)
        np.atleast_1d(axes)[-1].set_xlabel("validation sample")
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=4, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / (1.45 * len(keys) + 0.5)))
        out(fig, f"timeseries_green_{m}")

        if "emps|measured" in d:
            fig, ax = plt.subplots(figsize=(6.6, 3.4))
            handles = {}
            off = _ts_panel(ax, d, m, "emps", TS_TOOLS, handles, fit_all=True)
            ax.set_xlabel("validation sample", fontsize=10)
            ax.set_ylabel("position (normalised)", fontsize=10)
            ax.tick_params(labelsize=9)
            if off:
                ax.set_title("not shown (diverged or off scale): " + ", ".join(off), fontsize=9, loc="left")
            ax.legend(list(handles.values()), list(handles.keys()), ncol=4, frameon=False, fontsize=8.5,
                      loc="upper center", bbox_to_anchor=(0.5, -0.2))
            fig.tight_layout()
            out(fig, f"timeseries_tools_{m}")


def main():
    fig_rho(["dc_motor", "wiener_hammerstein"], "rho")
    fig_rho(None, "rho_all")
    fig_tradeoff()
    fig_terms_ops()
    fig_runtime()
    fig_energy()
    fig_timeseries()


if __name__ == "__main__":
    main()
