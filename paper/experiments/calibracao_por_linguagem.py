"""Mesmo procedimento de calibração em várias linguagens / motores, na mesma máquina.

Para cada motor:
  1. avalia 40 polinômios de teste com (a, b) conhecidos, a = adições, b = multiplicações
     (as mesmas estruturas e os mesmos coeficientes em todos os motores);
  2. mede o tempo por amostra t (ns) de cada polinômio;
  3. ajusta por mínimos quadrados  t = t0 + t_add * a + t_mult * b;
  4. rho = t_mult / t_add, com intervalo de confiança de 95 % por bootstrap.

Uso:  ../.venv/bin/python calibracao_por_linguagem.py [--sem-navegador]
Grava resultados_<sistema>_<processador>.json e imprime a tabela.
"""

from __future__ import annotations

import json
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_VARS, N_SAMPLES, MIN_SECONDS, REPEATS = 4, 2000, 0.05, 5


# ----------------------------------------------------------------- test polynomials
def structures(max_terms=10, extra_mults=(0, 2, 5, 9), seed=0):
    """a = 1..max_terms additions, b = a + extra multiplications (a and b vary independently)."""
    rng = random.Random(seed)
    out = []
    for a in range(1, max_terms + 1):
        for extra in extra_mults:
            degs = [1] * a
            for _ in range(extra):
                degs[rng.randrange(a)] += 1
            # each term: coefficient * product of factors (x0..x3)
            terms = [(round(rng.uniform(-1, 1), 6), [rng.randrange(N_VARS) for _ in range(d)]) for d in degs]
            out.append({"a": a, "b": sum(degs), "c0": round(rng.uniform(-1, 1), 6), "terms": terms})
    return out


def expr(st, coef=lambda i, c: repr(c), var=lambda j: f"x{j}", c0=None):
    parts = [c0 if c0 is not None else repr(st["c0"])]
    parts += [coef(i, c) + "*" + "*".join(var(j) for j in fs) for i, (c, fs) in enumerate(st["terms"])]
    return " + ".join(parts)


def inputs(n=N_SAMPLES):
    rng = np.random.default_rng(1)
    return [rng.uniform(0.5, 1.5, n) for _ in range(N_VARS)]


def time_call(f, n):
    f()
    reps = []
    for _ in range(REPEATS):
        loops, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < MIN_SECONDS:
            f(); loops += 1
        reps.append((time.perf_counter() - t0) / (loops * n) * 1e9)
    return statistics.median(reps)


# ----------------------------------------------------------------- engines
def engine_python(sts, as_list=False):
    X = [list(x) for x in inputs()]
    rows = []
    for st in sts:
        coefs = [st["c0"]] + [c for c, _ in st["terms"]]
        e = (expr(st, coef=lambda i, c: f"c[{i + 1}]", c0="c[0]") if as_list else expr(st))
        src = (f"def f(X0, X1, X2, X3, c, n):\n    s = 0.0\n    for k in range(n):\n"
               f"        x0 = X0[k]; x1 = X1[k]; x2 = X2[k]; x3 = X3[k]\n        s += {e}\n    return s\n")
        ns = {}; exec(src, ns); f = ns["f"]
        rows.append((st["a"], st["b"], time_call(lambda: f(*X, coefs, N_SAMPLES), N_SAMPLES)))
    return rows


def engine_numpy(sts):
    X0, X1, X2, X3 = inputs()
    rows = []
    for st in sts:
        f = eval("lambda X0, X1, X2, X3: " + expr(st, var=lambda j: f"X{j}"))
        rows.append((st["a"], st["b"], time_call(lambda: f(X0, X1, X2, X3), N_SAMPLES)))
    return rows


def engine_c(sts, opt):
    funcs = []
    for i, st in enumerate(sts):
        funcs.append(f"static double f{i}(const double*X0,const double*X1,const double*X2,const double*X3,int n)"
                     f"{{double s=0;for(int k=0;k<n;k++){{double x0=X0[k],x1=X1[k],x2=X2[k],x3=X3[k];"
                     f"s+={expr(st)};}}return s;}}")
    calls = ",".join(f"f{i}" for i in range(len(sts)))
    src = r"""#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef double (*F)(const double*,const double*,const double*,const double*,int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
""" + "\n".join(funcs) + r"""
int main(void){ F fs[]={""" + calls + r"""}; int n=""" + str(N_SAMPLES) + r""";
 double *X[4]; srand(1); for(int j=0;j<4;j++){X[j]=malloc(n*sizeof(double)); for(int k=0;k<n;k++) X[j][k]=0.5+rand()/(double)RAND_MAX;}
 volatile double sink=0;
 for(unsigned i=0;i<sizeof fs/sizeof fs[0];i++){ double best[""" + str(REPEATS) + r"""];
  sink+=fs[i](X[0],X[1],X[2],X[3],n);
  for(int r=0;r<""" + str(REPEATS) + r""";r++){ long loops=0; double t0=now(), el;
   do{ sink+=fs[i](X[0],X[1],X[2],X[3],n); loops++; el=now()-t0; }while(el<""" + str(MIN_SECONDS * 1e9) + r""");
   best[r]=el/(loops*(double)n);}
  for(int p=0;p<""" + str(REPEATS) + r""";p++)for(int q=p+1;q<""" + str(REPEATS) + r""";q++) if(best[q]<best[p]){double t=best[p];best[p]=best[q];best[q]=t;}
  printf("%.6f\n", best[""" + str(REPEATS // 2) + r"""]); }
 return sink==42.0; }
"""
    with tempfile.TemporaryDirectory() as d:
        c, exe = Path(d) / "cal.c", Path(d) / "cal"
        c.write_text(src)
        cc = next((x for x in ("cc", "clang", "gcc") if shutil.which(x)), "cc")  # Windows/MinGW has no cc
        subprocess.run([cc, opt, str(c), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    return [(st["a"], st["b"], float(t)) for st, t in zip(sts, out)]


BROWSER_PY = r"""
import statistics, time, json
def run(sts, n, min_s, repeats):
    import random
    rng = random.Random(1)
    X = [[0.5 + rng.random() for _ in range(n)] for _ in range(4)]
    rows = []
    for st in sts:
        e = " + ".join([repr(st["c0"])] + [repr(c) + "*" + "*".join(f"x{j}" for j in fs) for c, fs in st["terms"]])
        src = ("def f(X0, X1, X2, X3, n):\n    s = 0.0\n    for k in range(n):\n"
               "        x0 = X0[k]; x1 = X1[k]; x2 = X2[k]; x3 = X3[k]\n        s += " + e + "\n    return s\n")
        ns = {}; exec(src, ns); f = ns["f"]; f(*X, 50)
        reps = []
        for _ in range(repeats):
            loops, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < min_s:
                f(*X, n); loops += 1
            reps.append((time.perf_counter() - t0) / (loops * n) * 1e9)
        rows.append((st["a"], st["b"], statistics.median(reps)))
    return json.dumps(rows)
"""

BROWSER_JS = r"""
([sts, n, minMs, repeats]) => {
  const X = [0,1,2,3].map(() => Float64Array.from({length: n}, () => 0.5 + Math.random()));
  const rows = []; let sink = 0;
  for (const st of sts) {
    const e = [String(st.c0)].concat(st.terms.map(([c, fs]) => String(c) + "*" + fs.map((j) => "x" + j).join("*"))).join(" + ");
    const f = new Function("X0","X1","X2","X3","n",
      "let s = 0; for (let k = 0; k < n; k++) { const x0 = X0[k], x1 = X1[k], x2 = X2[k], x3 = X3[k]; s += " + e + "; } return s;");
    for (let w = 0; w < 30; w++) sink += f(X[0], X[1], X[2], X[3], n);
    const reps = [];
    for (let r = 0; r < repeats; r++) { let loops = 0, el = 0; const t0 = performance.now();
      do { sink += f(X[0], X[1], X[2], X[3], n); loops++; el = performance.now() - t0; } while (el < minMs);
      reps.push(el * 1e6 / (loops * n)); }
    reps.sort((p, q) => p - q); rows.push([st.a, st.b, reps[Math.floor(repeats / 2)]]);
  }
  return sink === 42 ? null : rows;
}
"""


def engines_browser(sts):
    from playwright.sync_api import sync_playwright
    out = {}
    with sync_playwright() as p:
        for name, launch in (("Edge (Chromium)", lambda: p.chromium.launch(channel="msedge")),
                             ("WebKit (Safari)", lambda: p.webkit.launch())):
            b = launch(); pg = b.new_page()
            pg.set_content("<script src='https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js'></script>")
            pg.wait_for_function("typeof loadPyodide === 'function'", timeout=60000)
            out[f"JavaScript JIT · {name}"] = [tuple(r) for r in pg.evaluate(BROWSER_JS, [sts, N_SAMPLES, MIN_SECONDS * 1000, REPEATS])]
            res = pg.evaluate("""async ([code, sts, n, s, r]) => { const py = await loadPyodide();
                py.runPython(code); return py.globals.get('run')(py.toPy(sts), n, s, r); }""",
                              [BROWSER_PY, sts, N_SAMPLES, MIN_SECONDS, REPEATS])
            out[f"Python via Pyodide (GreenBox online) · {name}"] = [tuple(r) for r in json.loads(res)]
            b.close()
    return out


# ----------------------------------------------------------------- fit
def fit(rows, n_boot=2000, seed=0):
    R = np.asarray(rows, dtype=float)
    A = np.column_stack([np.ones(len(R)), R[:, 0], R[:, 1]])
    t = R[:, 2]
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    res = t - A @ coef
    r2 = 1 - res @ res / np.sum((t - t.mean()) ** 2)
    s2 = res @ res / (len(t) - 3)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        c, *_ = np.linalg.lstsq(A[i], t[i], rcond=None)
        rhos.append(c[2] / c[1])
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return {"t0_ns": coef[0], "t_add_ns": coef[1], "t_mult_ns": coef[2], "se_add_ns": se[1], "se_mult_ns": se[2],
            "rho": coef[2] / coef[1], "rho_ci95": [lo, hi], "r2": r2, "points": R.tolist()}


def main():
    sts = structures()
    results = {}
    steps = [("Python (CPython) · coeficientes como constantes", lambda: engine_python(sts)),
             ("Python (CPython) · coeficientes numa lista c[i] (calibração atual)", lambda: engine_python(sts, True)),
             ("NumPy (vetorizado nas amostras)", lambda: engine_numpy(sts)),
             ("C compilado · sem otimização (-O0)", lambda: engine_c(sts, "-O0")),
             ("C compilado · otimizado (-O2)", lambda: engine_c(sts, "-O2"))]
    for name, f in steps:
        print("medindo:", name, flush=True)
        results[name] = fit(f())
    if "--sem-navegador" not in sys.argv:
        print("medindo: navegadores (Pyodide e JavaScript)", flush=True)
        for name, rows in engines_browser(sts).items():
            results[name] = fit(rows)
    machine = {"sistema": f"{platform.system()} {platform.release()}", "processador": platform.processor() or platform.machine(),
               "python": platform.python_version()}
    try:
        machine["processador"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or machine["processador"]
    except OSError:
        pass
    tag = f"{platform.system()}_{machine['processador']}".replace(" ", "_").replace("(", "").replace(")", "")
    out = HERE / f"resultados_{tag}.json"
    out.write_text(json.dumps({"maquina": machine, "resultados": results}, indent=1))
    print(f"\nmáquina: {machine}\n")
    print(f"{'motor':70s} {'t_add':>8s} {'t_mult':>8s} {'rho':>6s} {'IC 95% de rho':>15s} {'R²':>6s}")
    for name, r in results.items():
        print(f"{name:70s} {r['t_add_ns']:8.3f} {r['t_mult_ns']:8.3f} {r['rho']:6.2f} "
              f"[{r['rho_ci95'][0]:5.2f}, {r['rho_ci95'][1]:5.2f}] {r['r2']:6.3f}")
    print(f"\ngravado em {out.name}")


if __name__ == "__main__":
    main()
