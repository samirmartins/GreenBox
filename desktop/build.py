"""Build the GreenBox desktop application with PyInstaller.

    python desktop/build.py [--appimage]

macOS -> desktop/dist/GreenBox.app (+ GreenBox-macOS.zip)
Windows / Linux -> desktop/dist/GreenBox/ (+ zip); run this script on each system.
Linux with --appimage -> also desktop/dist/GreenBox-<arch>.AppImage (a single file that runs
on most distributions; appimagetool is downloaded once into tools/.cache when it is not installed).
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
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


def fetch(url, dest):
    """Download with certifi's certificates when available, falling back to curl."""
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
    html = build_web.build(BUILD / "GreenBox.html").read_text(encoding="utf-8")  # leaves dist/ untouched
    cache = ROOT / "tools" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in LIBS.items():
        tag = f'<script src="{url}"></script>'
        assert tag in html, f"{name} tag not found"
        html = html.replace(tag, f'<script src="{name}"></script>')
        if not (cache / name).exists():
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
                return compile_pure(exe, compiler)
            except RuntimeError as exc:
                print(f"warning: {exc}")
    print("warning: no C compiler found; the calibration will use WebAssembly")
    return None


def appimage(bundle):
    """Package the PyInstaller folder `bundle` as desktop/dist/GreenBox-<arch>.AppImage (Linux only)."""
    arch = platform.machine()
    tool = shutil.which("appimagetool")
    if not tool:  # not installed: fetch the pinned release once and cache it
        cache = ROOT / "tools" / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        tool = cache / f"appimagetool-{arch}.AppImage"
        if not tool.exists():
            fetch(APPIMAGETOOL.format(arch=arch), tool)
        tool.chmod(0o755)

    appdir = BUILD / "AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    shutil.copytree(bundle, appdir / "usr" / "lib" / "GreenBox", symlinks=True)
    (appdir / "GreenBox.desktop").write_text(DESKTOP_ENTRY, encoding="utf-8")
    (appdir / "AppRun").write_text(APPRUN, encoding="utf-8")
    (appdir / "AppRun").chmod(0o755)
    shutil.copy(HERE / "assets" / "GreenBox.png", appdir / "GreenBox.png")
    (appdir / ".DirIcon").symlink_to("GreenBox.png")

    out = DIST / f"GreenBox-{arch}.AppImage"
    # APPIMAGE_EXTRACT_AND_RUN lets appimagetool itself run where FUSE is missing (containers, CI)
    subprocess.run([str(tool), str(appdir), str(out)], check=True,
                   env={**os.environ, "ARCH": arch, "APPIMAGE_EXTRACT_AND_RUN": "1"})
    return out


def main():
    parser = argparse.ArgumentParser(description="Build the GreenBox desktop application with PyInstaller.")
    parser.add_argument("--appimage", action="store_true",
                        help="also build a portable AppImage (Linux only)")
    args = parser.parse_args()
    if args.appimage and platform.system() != "Linux":
        parser.error("--appimage is only available on Linux")

    interface()
    sys.path.insert(0, str(ROOT))
    arith = arithmetic_benchmark()
    system = platform.system()
    icon = HERE / "assets" / {"Darwin": "GreenBox.icns", "Windows": "GreenBox.ico"}.get(system, "GreenBox.png")
    sep = ";" if system == "Windows" else ":"
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "GreenBox",
           "--icon", str(icon), "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"),
           "--specpath", str(BUILD), "--paths", str(ROOT),
           *[arg for f in ["GreenBox.html", *LIBS] for arg in ("--add-data", f"{BUILD / f}{sep}.")],
           "--hidden-import", "scipy.io", "--collect-submodules", "greenbox"]
    if arith:
        cmd += ["--add-binary", f"{arith}{sep}."]
    if system == "Darwin":
        cmd += ["--osx-bundle-identifier", "ie.mu.greenbox"]
    subprocess.run(cmd + [str(HERE / "greenbox_desktop.py")], check=True)
    target = DIST / ("GreenBox.app" if system == "Darwin" else "GreenBox")
    archive = shutil.make_archive(str(DIST / f"GreenBox-{ {'Darwin': 'macOS'}.get(system, system) }"), "zip",
                                  DIST, target.name)
    print(f"\nbuilt {target}\narchive {archive}")
    if args.appimage:
        print(f"appimage {appimage(target)}")


if __name__ == "__main__":
    main()
