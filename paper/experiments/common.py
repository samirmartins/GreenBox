"""Shared helpers for the paper experiments: paths, machine tag, example data, compiler, JSON I/O."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT / "teste_multiplicacao")]

from greenbox.green import DECISION_METHODS  # noqa: E402

METHODS = list(DECISION_METHODS)  # decision methods on the Pareto set, cheapest to most accurate
BALANCED = "euclidean"           # compromise model shown in the comparisons: closest to the ideal point (p = 2)


def machine_info():
    cpu = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
        elif os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip()
            cpu = out or cpu
    except OSError:
        pass
    return {"system": f"{platform.system()} {platform.release()}", "cpu": cpu, "machine": platform.machine(),
            "python": platform.python_version(), "numpy": __import__("numpy").__version__}


def results_dir(machine: str) -> Path:
    d = PAPER / "results" / machine
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(machine: str, name: str, data):
    path = results_dir(machine) / f"{name}.json"
    path.write_text(json.dumps({"machine": machine_info(), **data}, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def load(machine: str, name: str):
    return json.loads((PAPER / "results" / machine / f"{name}.json").read_text(encoding="utf-8"))


def c_compiler():
    """cc / clang / gcc; on Windows also the WinLibs MinGW installed by winget."""
    if os.name == "nt" and not shutil.which("gcc"):
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        for gcc in base.glob("BrechtSanders.WinLibs*/mingw64/bin/gcc.exe"):
            os.environ["PATH"] = str(gcc.parent) + os.pathsep + os.environ["PATH"]
            break
    for cc in ("cc", "clang", "gcc"):
        if shutil.which(cc):
            return cc
    raise RuntimeError("no C compiler found (install Xcode command line tools on macOS, MinGW gcc on Windows)")


def current_machine():
    """Machine tag of the running experiment (--machine argument), else from the platform."""
    if "--machine" in sys.argv:
        os.environ["GREENBOX_MACHINE"] = sys.argv[sys.argv.index("--machine") + 1]  # inherited by worker processes
    return os.environ.get("GREENBOX_MACHINE") or ("mac" if sys.platform == "darwin" else "windows")


def examples():
    """The six bundled benchmarks: (key, name, setup dict, data tuple u_tr, y_tr, u_va, y_va, continuation).
    Only the data are taken from the example; the structure is always identified on estimation data."""
    import build_web
    from battery import _example

    return [(key, ex["name"], ex, _example(key, ex["file"], ex["setup"])) for key, ex in build_web.EXAMPLES.items()]


def output_gain(key):
    """Factor that converts the (normalised) output of an example back to physical units."""
    import build_web
    from greenbox import webapi

    ex = build_web.EXAMPLES[key]
    s = ex["setup"]
    webapi.load_text(key, ex["file"], (ROOT / "examples" / ex["file"]).read_text(encoding="utf-8"))
    spec = {"mode": s["mode"], "u": {"file": key, "col": s["u"]}, "y": {"file": key, "col": s["y"]},
            "continuation": s.get("continuation", False), "normalise": s["normalise"],
            "n_train": s.get("n_train"), "start": 0, "stop": None, "step": 1}
    if s["mode"] == "separate":
        spec["u_val"] = {"file": key, "col": s["uv"]}
        spec["y_val"] = {"file": key, "col": s["yv"]}
    return float(webapi._datasets(spec)[5]["y"][1])


CALIBRATIONS = ("latency", "throughput")  # the two calibrations of the processor arithmetic


def calibrated_cost(use="latency", machine=None):
    """Cost model of this machine: instruction latencies or throughputs measured by exp_calibration.py."""
    c = load(machine or current_machine(), "calibration")["processor"][use]
    return {"cost_model": "calibrated", "t_add_ns": c["add"]["median_ns"], "t_mult_ns": c["mult"]["median_ns"]}


def base_config(family="NARX", use="latency", **structure):
    """The GreenBox identification every experiment runs: GUI defaults, automatic structure search on the
    estimation data (separately for the Standard and the Green models), calibrated cost of this machine.
    Passing a structure (degree, lag_y, lag_u) fixes it instead (used only for methods of other tools)."""
    from battery import gui_defaults

    cfg = gui_defaults(family, **structure)
    cfg["structure_search"] = not structure
    cfg["run_standard"] = False  # GreenBox offers the Green sweep only; classical methods are run separately
    cfg["green_methods"] = METHODS
    cfg.update(calibrated_cost(use))
    return cfg
