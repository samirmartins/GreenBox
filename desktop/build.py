"""Build the GreenBox desktop application with PyInstaller.

    python desktop/build.py

macOS   -> desktop/dist/GreenBox.app (+ GreenBox-macOS.zip)
Windows -> desktop/dist/GreenBox/ (+ GreenBox-Windows.zip)
Linux   -> desktop/dist/GreenBox-<arch>.AppImage only: a single file that runs on most distributions
           (appimagetool is downloaded once into tools/.cache when it is not installed).
Run this script on each system.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD, DIST = HERE / "build", HERE / "dist"
LIBS = {  # bundled so the application works offline
    "plotly.min.js": "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js",
    "jspdf.umd.min.js": "https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js",
    "svg2pdf.umd.min.js": "https://cdn.jsdelivr.net/npm/svg2pdf.js@2.2.3/dist/svg2pdf.umd.min.js",
}
APPIMAGETOOL = "https://github.com/AppImage/appimagetool/releases/download/1.9.0/appimagetool-{arch}.AppImage"
DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=GreenBox
Comment=Polynomial model identification with a Green (accuracy vs. complexity) criterion
Exec=GreenBox
Icon=GreenBox
Categories=Science;Education;
Terminal=false
"""
APPRUN = """#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/GreenBox/GreenBox" "$@"
"""

sys.path.insert(0, str(ROOT / "tools"))
import build_web  # noqa: E402

T0 = time.time()


def log(msg):
    """Progress line with the time elapsed since the build started."""
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def step(n, total, msg):
    print(f"\n=== [{n}/{total}] {msg} ===", flush=True)


def check_requirements():
    """Stop early, with the command to fix it, when a Python package needed by the build is missing."""
    needed = {"PyInstaller": "pyinstaller", "webview": "pywebview", "numpy": "numpy", "scipy": "scipy"}
    missing = [pkg for mod, pkg in needed.items() if importlib.util.find_spec(mod) is None]
    for mod, pkg in needed.items():
        log(f"{pkg}: {'MISSING' if pkg in missing else 'ok'}")
    if missing:
        extra = "\n(on Linux the window needs GTK: use 'pywebview[gtk]', or the Qt backend 'pywebview[qt]')" \
            if platform.system() == "Linux" else ""
        sys.exit(f"\nerror: missing Python packages for {sys.executable}: {', '.join(missing)}\n"
                 f"install them with:\n    {sys.executable} -m pip install {' '.join(missing)}{extra}")


def qt_excludes():
    """PyInstaller refuses to freeze more than one Qt binding (common in conda environments with
    PyQt5, PyQt6 and PySide6 side by side). Keep the one qtpy, used by pywebview, would load and
    return `--exclude-module` options for the others."""
    present = [b for b in ("PyQt5", "PyQt6", "PySide2", "PySide6") if importlib.util.find_spec(b)]
    if len(present) < 2:
        return []
    try:
        import qtpy
        keep = qtpy.API_NAME if qtpy.API_NAME in present else present[0]
    except Exception:
        keep = present[0]
    drop = [b for b in present if b != keep]
    log(f"several Qt bindings installed ({', '.join(present)}): keeping {keep}, excluding {', '.join(drop)}")
    return [arg for b in drop for arg in ("--exclude-module", b)]


def fetch(url, dest):
    """Download with certifi's certificates when available, falling back to curl."""
    log(f"downloading {url}")
    try:
        import ssl

        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx) as r:
            dest.write_bytes(r.read())
    except Exception:
        subprocess.run(["curl", "-sSfL", url, "-o", str(dest)], check=True)


def interface():
    """The browser page, switched to native mode and with its JavaScript libraries bundled."""
    BUILD.mkdir(exist_ok=True)
    log("generating the web interface")
    html = build_web.build(BUILD / "GreenBox.html").read_text(encoding="utf-8")  # leaves dist/ untouched
    cache = ROOT / "tools" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in LIBS.items():
        tag = f'<script src="{url}"></script>'
        assert tag in html, f"{name} tag not found"
        html = html.replace(tag, f'<script src="{name}"></script>')
        if (cache / name).exists():
            log(f"{name}: from cache")
        else:
            fetch(url, cache / name)
        shutil.copy(cache / name, BUILD / name)
    html = html.replace('<script src="svg2pdf.umd.min.js"></script>',
                        '<script src="svg2pdf.umd.min.js"></script>\n<script>window.GB_NATIVE = true;</script>')
    (BUILD / "GreenBox.html").write_text(html, encoding="utf-8", newline="\n")


def arithmetic_benchmark():
    """Compile the processor-arithmetic calibration into native code for the bundle, so the
    application measures its own machine code offline. None when no C compiler is found
    (the application then falls back to the WebAssembly measurement of its window)."""
    from greenbox.calibration import compile_pure

    exe = BUILD / ("gb_arith.exe" if platform.system() == "Windows" else "gb_arith")
    for compiler in ("cc", "clang", "gcc"):
        if shutil.which(compiler):
            try:
                log(f"compiling with {compiler}")
                return compile_pure(exe, compiler)
            except RuntimeError as exc:
                print(f"warning: {exc}")
    print("warning: no C compiler found; the calibration will use WebAssembly")
    return None


def appimage(bundle):
    """Package the PyInstaller folder `bundle` as desktop/dist/GreenBox-<arch>.AppImage (Linux only)."""
    arch = platform.machine()
    tool = shutil.which("appimagetool")
    if tool:
        log(f"appimagetool: {tool}")
    else:  # not installed: fetch the pinned release once and cache it
        cache = ROOT / "tools" / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        tool = cache / f"appimagetool-{arch}.AppImage"
        if tool.exists():
            log(f"appimagetool: from cache ({tool.name})")
        else:
            fetch(APPIMAGETOOL.format(arch=arch), tool)
        tool.chmod(0o755)

    appdir = BUILD / "AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    log(f"assembling {appdir}")
    shutil.copytree(bundle, appdir / "usr" / "lib" / "GreenBox", symlinks=True)
    (appdir / "GreenBox.desktop").write_text(DESKTOP_ENTRY, encoding="utf-8")
    (appdir / "AppRun").write_text(APPRUN, encoding="utf-8")
    (appdir / "AppRun").chmod(0o755)
    shutil.copy(HERE / "assets" / "GreenBox.png", appdir / "GreenBox.png")
    (appdir / ".DirIcon").symlink_to("GreenBox.png")

    DIST.mkdir(exist_ok=True)
    out = DIST / f"GreenBox-{arch}.AppImage"
    log(f"running appimagetool -> {out.name}")
    # APPIMAGE_EXTRACT_AND_RUN lets appimagetool itself run where FUSE is missing (containers, CI)
    subprocess.run([str(tool), str(appdir), str(out)], check=True,
                   env={**os.environ, "ARCH": arch, "APPIMAGE_EXTRACT_AND_RUN": "1"})
    return out


def main():
    parser = argparse.ArgumentParser(description="Build the GreenBox desktop application with PyInstaller.")
    parser.add_argument("--appimage", action="store_true",
                        help="build the AppImage (Linux only; this is already what Linux builds, kept as an alias)")
    args = parser.parse_args()
    system = platform.system()
    if args.appimage and system != "Linux":
        parser.error("--appimage is only available on Linux")

    linux = system == "Linux"
    total = 5
    log(f"GreenBox desktop build on {system} {platform.machine()}, Python {platform.python_version()}")
    step(1, total, "Checking requirements")
    check_requirements()
    step(2, total, "Preparing the interface")
    interface()
    sys.path.insert(0, str(ROOT))
    step(3, total, "Compiling the arithmetic calibration benchmark")
    arith = arithmetic_benchmark()
    log(f"benchmark: {arith or 'not built (WebAssembly fallback)'}")
    icon = HERE / "assets" / {"Darwin": "GreenBox.icns", "Windows": "GreenBox.ico"}.get(system, "GreenBox.png")
    sep = ";" if system == "Windows" else ":"
    # On Linux the PyInstaller folder is only an intermediate step: dist/ keeps just the AppImage
    out_dir = BUILD / "bundle" if linux else DIST
    if linux and out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "GreenBox",
           "--icon", str(icon), "--distpath", str(out_dir), "--workpath", str(BUILD / "pyinstaller"),
           "--specpath", str(BUILD), "--paths", str(ROOT),
           *[arg for f in ["GreenBox.html", *LIBS] for arg in ("--add-data", f"{BUILD / f}{sep}.")],
           "--hidden-import", "scipy.io", "--collect-submodules", "greenbox", *qt_excludes()]
    if arith:
        cmd += ["--add-binary", f"{arith}{sep}."]
    if system == "Darwin":
        cmd += ["--osx-bundle-identifier", "ie.mu.greenbox"]
    step(4, total, "Running PyInstaller (this takes a few minutes; its own log follows)")
    subprocess.run(cmd + [str(HERE / "greenbox_desktop.py")], check=True)
    target = out_dir / ("GreenBox.app" if system == "Darwin" else "GreenBox")
    if linux:
        step(5, total, "Building the AppImage")
        print(f"\nappimage {appimage(target)}")
    else:
        step(5, total, "Creating the zip archive")
        archive = shutil.make_archive(str(DIST / f"GreenBox-{ {'Darwin': 'macOS'}.get(system, system) }"), "zip",
                                      DIST, target.name)
        log(f"archive: {archive}")
        print(f"\nbuilt {target}\narchive {archive}")
    log("done")


if __name__ == "__main__":
    main()
