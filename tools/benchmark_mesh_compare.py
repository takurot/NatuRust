"""Measure legacy and experimental viewer export and browser draw separately."""

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright

VIEWER = Path(__file__).with_name("mesh_viewer.py")
PROBE = r"""
(() => {
  let clears = 0;
  const clear = WebGLRenderingContext.prototype.clear;
  WebGLRenderingContext.prototype.clear = function (...args) {
    clears++;
    return clear.apply(this, args);
  };
  const stores = new Map();
  const bufferData = WebGLRenderingContext.prototype.bufferData;
  WebGLRenderingContext.prototype.bufferData = function (target, data, usage) {
    const binding = target === this.ARRAY_BUFFER ? this.ARRAY_BUFFER_BINDING : this.ELEMENT_ARRAY_BUFFER_BINDING;
    stores.set(this.getParameter(binding), typeof data === "number" ? data : data.byteLength);
    return bufferData.call(this, target, data, usage);
  };
  window.viewerBufferBytes = () => Array.from(stores.values()).reduce((sum, size) => sum + size, 0);
  const raf = window.requestAnimationFrame;
  window.drawSamples = [];
  window.requestAnimationFrame = callback => raf.call(window, now => {
    const before = clears;
    const start = performance.now();
    callback(now);
    if (clears > before) window.drawSamples.push([now, performance.now() - start]);
  });
})();
"""


def export(path, people, comparison):
    args = ["--compare", "--scenario", "synthetic", "--profile"] if comparison else []
    start = perf_counter()
    done = subprocess.run([sys.executable, str(VIEWER), "--adult", "--people", str(people),
                           "-o", str(path), *args], check=True, capture_output=True, text=True, timeout=120)
    result = json.loads(done.stdout) if comparison else {"bytes": path.stat().st_size}
    result["subprocess_s"] = perf_counter() - start
    return result


def browser_draw(browser, path, comparison):
    with browser.new_context(offline=True, viewport={"width": 1200, "height": 800}) as context:
        page = context.new_page()
        page.add_init_script(PROBE)
        failures = []
        page.on("pageerror", lambda error: failures.append(str(error)))
        page.goto(path.as_uri())
        if comparison:
            page.get_by_role("button", name="Play", exact=True).click()
            page.wait_for_function("window.drawSamples.length >= 2", polling=25)
            page.evaluate("""() => {
                const play = document.getElementById('play');
                if (play.textContent === 'Pause') play.click();
                const frame = document.getElementById('frame');
                frame.value = 0;
                frame.dispatchEvent(new Event('input'));
                window.drawSamples = [];
                play.click();
            }""")
        else:
            page.wait_for_function("window.drawSamples.length >= 5", polling=25)
            page.evaluate("window.drawSamples = []")
        page.wait_for_function("window.drawSamples.length >= 1", polling=25)
        page.wait_for_timeout(1050)
        samples = page.evaluate("window.drawSamples")
        if failures or len(samples) < 2:
            raise RuntimeError(f"Browser run produced {len(samples)} frames, errors {failures}")
        if not page.locator(".pane canvas" if comparison else "#view").evaluate_all(
            "canvases => canvases.every(canvas => canvas.getContext('webgl').getError() === 0)"
        ):
            raise RuntimeError("Browser run produced a WebGL error")
        draw_ms = [elapsed for _, elapsed in samples]
        return {
            "frames": len(samples),
            "fps": (len(samples) - 1) * 1000 / (samples[-1][0] - samples[0][0]),
            "callback_p50_ms": statistics.median(draw_ms),
            "callback_p95_ms": sorted(draw_ms)[math.ceil(.95 * len(draw_ms)) - 1],
            "webgl_buffer_bytes": page.evaluate("window.viewerBufferBytes()"),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    results = []
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        for run in range(args.repeats):
            for people in (1, 100):
                for comparison in ([False, True] if run % 2 == 0 else [True, False]):
                    path = Path(directory) / "viewer.html"
                    results.append({
                        "run": run + 1, "people": people, "mode": "comparison" if comparison else "legacy",
                        "export": export(path, people, comparison), "draw": browser_draw(browser, path, comparison),
                    })
        chromium = browser.version
        browser.close()
    print(json.dumps({
        "platform": platform.platform(), "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "chromium": chromium, "renderer": "SwiftShader", "samples": results,
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
