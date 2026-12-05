"""Screenshots of the GreenBox desktop interface for the paper (paper/figures/gui/*.png).

The page of the desktop application (desktop/build/GreenBox.html, desktop look) is opened in
Microsoft Edge driven by Playwright, and its JavaScript-to-Python bridge is connected to the same
Api class the desktop application uses, so the interface and the computations are those of the
executable. Works without a visible desktop (headless).

    pip install playwright
    python paper/experiments/gui_screenshots.py            # Edge (Windows) or Chrome/Chromium
"""

from __future__ import annotations

import sys
import time

from common import PAPER, ROOT

OUT = PAPER / "figures" / "gui"
VIEW = {"width": 1600, "height": 1000}  # wide enough for the whole Summary table


DESKTOP = next(d for d in (ROOT / "GreenBox-release" / "desktop", ROOT / "desktop") if d.exists())


def build_page():
    sys.path.insert(0, str(DESKTOP))
    import build as desktop_build  # desktop/build.py

    desktop_build.interface()
    return desktop_build.BUILD / "GreenBox.html"


def main():
    from playwright.sync_api import sync_playwright

    page_file = build_page()
    import greenbox_desktop as desk

    class Window:  # progress messages are not needed for screenshots
        def evaluate_js(self, _):
            return None

    api = desk.Api()
    api._window = Window()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = None
        for channel in ("msedge", "chrome", None):
            try:
                browser = p.chromium.launch(channel=channel, args=["--lang=en-US"])  # decimal points in number fields
                break
            except Exception:
                if channel is None:
                    raise
                continue
        page = browser.new_page(viewport=VIEW, device_scale_factor=2, locale="en-US")  # decimal points
        page.expose_function("gbcall", lambda cid, cmd, args: api.call(cid, cmd, args))
        page.add_init_script("window.pywebview = {api: {call: (i, c, a) => window.gbcall(i, c, a)}};"
                             "window.addEventListener('DOMContentLoaded', () => window.dispatchEvent(new Event('pywebviewready')));")
        page.goto(page_file.as_uri())
        page.wait_for_function("typeof S !== 'undefined' && S.ready", timeout=120000)
        # the first start calibrates this computer; wait for it, the paper example then uses uniform weights
        page.wait_for_function("!document.querySelector('#cal-run').disabled", timeout=300000)
        for _ in range(6):  # as the interface advises, calibrate again while repeated timings disagree
            if not page.evaluate("S.calibration && S.calibration.spread > 0.1"):
                break
            page.click("[data-step=complexity]")
            page.click("#cal-run")
            page.wait_for_function("!document.querySelector('#cal-run').disabled", timeout=300000)
        print("calibration spread:", page.evaluate("S.calibration && S.calibration.spread"))

        def shot(name):
            time.sleep(1.5)
            page.screenshot(path=str(OUT / f"{name}.png"))
            print("wrote", OUT / f"{name}.png")

        shot("01_home")
        page.click("[data-step=data]")
        page.click("[data-example=dc_motor]")
        page.wait_for_function("(document.querySelector('#data-summary').textContent || '').includes('validation samples')")
        shot("02_data")
        page.click("[data-step=structure]")
        page.evaluate("""() => {  // automatic structure search, as in the paper
            const r = document.querySelector('input[name=struct-mode][value=search]');
            r.checked = true; r.dispatchEvent(new Event('change', {bubbles: true}));
        }""")
        shot("03_structure")
        page.click("[data-step=complexity]")
        page.evaluate("""() => {  // uniform operation count (rho = 1), as in the paper
            const r = document.querySelector('input[name=cost][value=uniform]');
            r.checked = true; r.dispatchEvent(new Event('change', {bubbles: true}));
        }""")
        shot("04_complexity")
        page.click("[data-step=identify]")  # all six decision methods are selected by default
        shot("05_identify")
        page.click("#run-btn")
        page.wait_for_function("S.results !== null", timeout=300000)
        page.click("[data-step=results]")
        page.evaluate("window.scrollTo(0, 0)")
        page.set_viewport_size({"width": VIEW["width"], "height": 720})  # paper figure: up to the Summary table
        shot("06_results")
        page.set_viewport_size(VIEW)
        page.evaluate("document.querySelector('#model-stats').scrollIntoView()")
        shot("07_results_models")
        browser.close()


if __name__ == "__main__":
    main()
