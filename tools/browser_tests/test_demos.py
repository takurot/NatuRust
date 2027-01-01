"""Exercise the generated HTML offline in Chromium."""

import base64
import re
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CROWD_FRAMES = 90


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    with browser.new_context(offline=True, viewport={"width": 1000, "height": 720}) as context:
        page = context.new_page()
        errors, network = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        def record_request(request):
            if request.url.startswith(("http:", "https:")):
                network.append(request.url)

        page.on("request", record_request)
        page.on("websocket", lambda websocket: network.append(websocket.url))
        yield page
        assert not errors
        assert not network


def generate(tmp_path, demo, *args):
    output = tmp_path / f"{demo}.html"
    subprocess.run([sys.executable, str(ROOT / "tools" / f"{demo}.py"), "--adult", *args, "-o", str(output)],
                   cwd=ROOT, check=True, timeout=60)
    return output.as_uri()


def after_browser_frames(page):
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def test_experimental_v2_plays_the_same_archived_time_offline(page, tmp_path):
    page.goto(generate(tmp_path, "mesh_viewer", "--compare", "--experimental-v2", "--scenario", "run-unseen"))
    expect(page.locator("#status")).to_contain_text("1 person")
    page.get_by_label("Comparison B", exact=True).select_option("physics")
    expect(page.locator("#pane-b")).to_have_attribute("data-variant", "physics")
    expect(page.locator("#detail")).to_contain_text("same chest drive and Gaussian mesh as A")
    expect(page.locator("#detail")).to_contain_text("independent validation is pending")
    page.get_by_role("button", name="Next frame").click()
    expect(page.locator("#pane-a")).to_have_attribute("data-frame", "1")
    expect(page.locator("#pane-b")).to_have_attribute("data-frame", "1")
    assert page.locator("#view-a").get_attribute("data-time-s") == page.locator("#view-b").get_attribute("data-time-s")
    for canvas in page.locator(".pane canvas").all():
        assert canvas.evaluate("c => c.getContext('webgl').getError()") == 0


def test_tracked_mesh_uses_shared_input_and_labels_partial_following(page, tmp_path):
    page.goto(generate(tmp_path, "mesh_viewer", "--compare", "--mesh-repair", "--scenario", "run-unseen"))
    expect(page.locator("#pane-a")).to_have_attribute("data-variant", "mesh")
    expect(page.locator("#pane-b")).to_have_attribute("data-variant", "repair")
    expect(page.locator("#trace-title")).to_have_text("Displayed surface N3 displacement by axis")
    expect(page.locator("#detail")).to_contain_text("A and B use the same landmarks")
    expect(page.locator("#metrics-b")).to_contain_text("Live landmarks · FEM RMSE")
    frame = page.evaluate("data.scenarios['run-unseen'].variants.repair.first_partials.findIndex(row => row.some(Boolean))")
    assert frame >= 0
    page.locator("#frame").fill(str(frame))
    expect(page.locator("#metrics-b")).to_contain_text("partial mesh update")
    expect(page.locator("#pane-a")).to_have_attribute("data-frame", str(frame))
    expect(page.locator("#pane-b")).to_have_attribute("data-frame", str(frame))
    assert page.locator("#view-a").get_attribute("data-time-s") == page.locator("#view-b").get_attribute("data-time-s")

    held = page.evaluate("data.scenarios['run-unseen'].variants.mesh.first_rejections.findIndex(row => row[0])")
    assert held >= 0
    page.locator("#frame").fill(str(held))
    expect(page.locator("#metrics-a")).to_contain_text("Rejected candidate (L)")

    page.get_by_label("Comparison B", exact=True).select_option("mesh")
    expect(page.locator("#pane-a")).to_have_attribute("data-variant", "v1")
    expect(page.locator("#pane-b")).to_have_attribute("data-variant", "mesh")
    expect(page.locator("#trace-title")).to_have_text("N3 displacement by axis")


def test_crowd_can_play_stop_and_play_again(page, tmp_path):
    page.goto(generate(tmp_path, "crowd_demo", "--people", "8", "--frames", str(CROWD_FRAMES)))
    for side in ("python", "rust"):
        expect(page.locator(f"#{side}-frame")).to_have_text(f"1 / {CROWD_FRAMES}")
        assert page.locator(f"canvas#{side}").evaluate(
            "canvas => canvas.getContext('2d').getImageData(2, 2, 1, 1).data[3]") == 255

    play = page.get_by_role("button", name="Play")
    play.click()
    page.wait_for_function("""() => ['python', 'rust'].every(
        side => Number(document.getElementById(side + '-frame').textContent.split(' / ')[0]) > 1)""")
    page.get_by_role("button", name="Stop").click()
    frames = page.locator("#python-frame, #rust-frame")
    paused = frames.all_text_contents()
    assert paused != [f"{CROWD_FRAMES} / {CROWD_FRAMES}"] * 2
    after_browser_frames(page)
    assert frames.all_text_contents() == paused

    play.click()
    for side in ("python", "rust"):
        expect(page.locator(f"#{side}-frame")).to_have_text(f"{CROWD_FRAMES} / {CROWD_FRAMES}", timeout=15_000)


@pytest.mark.parametrize("people", [1, 20])
def test_mesh_can_play_stop_and_change_view(page, tmp_path, people):
    page.add_init_script("""(() => {
        window.meshDraws = 0;
        const draw = WebGLRenderingContext.prototype.drawElements;
        WebGLRenderingContext.prototype.drawElements = function (...args) {
            draw.apply(this, args);
            window.meshDraws++;
        };
    })()""")
    page.goto(generate(tmp_path, "mesh_viewer", "--people", str(people)))
    status = page.locator("#status")
    expect(status).to_have_text(re.compile(rf"^{people} (person|people) · frame \d+/24"))
    page.wait_for_function("() => window.meshDraws > 0")

    canvas = page.locator("#view")
    page.get_by_role("button", name="Stop").click()
    after_browser_frames(page)
    paused = status.inner_text().split(" · ")[1]
    draws = page.evaluate("window.meshDraws")
    after_browser_frames(page)
    assert paused in status.inner_text()
    assert page.evaluate("window.meshDraws") == draws
    reset = page.get_by_role("button", name="Reset view")
    reset.click()
    after_browser_frames(page)
    assert page.evaluate("window.meshDraws") == draws

    initial_view = canvas.screenshot()
    box = canvas.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 70, y + 40)
    page.mouse.up()
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    dragged_view = canvas.screenshot()
    assert dragged_view != initial_view
    assert paused in status.inner_text()

    draws = page.evaluate("window.meshDraws")
    reset.click()
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    reset_view = canvas.screenshot()
    one_draw = page.evaluate("window.meshDraws") - draws
    assert reset_view != dragged_view
    assert paused in status.inner_text()

    draws = page.evaluate("window.meshDraws")
    width = canvas.evaluate("canvas => canvas.width")
    page.set_viewport_size({"width": 820, "height": 620})
    page.wait_for_function("draws => window.meshDraws > draws", arg=draws)
    assert canvas.evaluate("canvas => canvas.width") != width
    assert paused in status.inner_text()

    play = page.get_by_role("button", name="Play")
    play.click()
    play.click()
    expect(status).not_to_contain_text(paused)
    draws_per_frame = page.evaluate("""() => new Promise(done => requestAnimationFrame(() => {
        const before = window.meshDraws;
        requestAnimationFrame(() => done(window.meshDraws - before));
    }))""")
    assert draws_per_frame == one_draw
    assert canvas.evaluate("canvas => canvas.getContext('webgl').getError()") == 0


@pytest.mark.parametrize("people", [1, 100])
def test_comparison_is_offline_and_shares_playback_and_camera(page, tmp_path, people):
    page.add_init_script("""(() => {
        window.comparisonDraws = 0;
        const draw = WebGLRenderingContext.prototype.drawElements;
        WebGLRenderingContext.prototype.drawElements = function (...args) {
            draw.apply(this, args);
            window.comparisonDraws++;
        };
    })()""")
    scenarios = ("synthetic", "stop", "run-unseen") if people == 1 else ("synthetic",)
    args = [part for scenario in scenarios for part in ("--scenario", scenario)]
    page.goto(generate(tmp_path, "mesh_viewer", "--compare", "--people", str(people), *args))
    expect(page.locator("#status")).to_contain_text(f"{people} {'person' if people == 1 else 'people'}")
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible()
    page.wait_for_function("() => window.comparisonDraws > 0")
    a = page.locator("#view-a")
    b = page.locator("#view-b")
    initial = [canvas.screenshot() for canvas in (a, b)]
    before = page.evaluate("window.comparisonDraws")
    after_browser_frames(page)
    assert page.evaluate("window.comparisonDraws") == before

    page.get_by_role("button", name="Next frame").click()
    expect(page.locator("#frame")).to_have_value("1")
    expect(page.locator("#pane-a")).to_have_attribute("data-frame", "1")
    expect(page.locator("#pane-b")).to_have_attribute("data-frame", "1")
    page.get_by_role("button", name="Previous frame").click()
    expect(page.locator("#pane-b")).to_have_attribute("data-frame", "0")

    box = a.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 65, y + 20)
    page.mouse.up()
    after_browser_frames(page)
    assert b.screenshot() != initial[1]
    page.get_by_role("button", name="Reset view").click()
    after_browser_frames(page)
    assert [canvas.screenshot() for canvas in (a, b)] == initial

    page.get_by_label("Playback speed").select_option("0.5")
    page.get_by_role("button", name="Play", exact=True).click()
    page.wait_for_function("() => Number(document.getElementById('frame').value) > 0")
    page.get_by_role("button", name="Pause", exact=True).click()
    after_browser_frames(page)
    before = page.evaluate("window.comparisonDraws")
    after_browser_frames(page)
    assert page.evaluate("window.comparisonDraws") == before
    assert a.get_attribute("data-time-s") == b.get_attribute("data-time-s")
    for canvas in (a, b):
        assert canvas.evaluate("canvas => canvas.getContext('webgl').getError()") == 0

    if people == 1:
        page.get_by_label("Scenario", exact=True).select_option("stop")
        expect(page.locator("#frame")).to_have_value("0")
        expect(page.locator("#provenance")).to_have_text("Synthetic pose")
        expect(page.locator("#trace-title")).to_contain_text("Stop response")
        expect(page.locator("#metrics-a")).to_contain_text("N3 settling")
        page.get_by_label("Comparison B", exact=True).select_option("input")
        expect(page.locator("#pane-b")).to_have_attribute("data-variant", "input")
        page.get_by_label("Scenario", exact=True).select_option("run-unseen")
        expect(page.locator("#provenance")).to_have_text("Archived FEM and chest drive")
        expect(page.get_by_label("FEM landmarks")).to_be_checked()
        expect(page.get_by_label("Comparison B", exact=True).locator("option")).to_have_count(1)
        expect(page.locator("#metrics-a")).to_contain_text("FEM RMSE")


def test_comparison_holds_mesh_and_keeps_live_model_landmarks(page, tmp_path):
    page.goto(generate(tmp_path, "mesh_viewer", "--compare", "--scenario", "run-unseen"))
    expect(page.locator("#status")).to_contain_text("1 person")
    frame = page.evaluate("""() => JSON.parse(document.getElementById('data').textContent)
        .scenarios['run-unseen'].variants.mesh.diagnostics.findIndex(row => row.rejection)""")
    assert frame >= 0
    page.get_by_label("Frame", exact=True).fill(str(frame))
    expect(page.locator("#pane-b")).to_have_attribute("data-frame", str(frame))
    expect(page.locator("#metrics-b")).to_contain_text(re.compile("Rejected|held"))
    screenshots = [base64.b64encode(page.locator(f"#view-{side}").screenshot()).decode() for side in "ab"]
    masks = page.evaluate("""async images => Promise.all(images.map(async encoded => {
        const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
        const image = await createImageBitmap(new Blob([bytes], {type: "image/png"}));
        const canvas = new OffscreenCanvas(image.width, image.height);
        const ctx = canvas.getContext("2d");
        ctx.drawImage(image, 0, 0);
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        const mask = [];
        for (let p = 0; p < data.length; p += 4)
            if (data[p] === 255 && data[p+1] === 255 && data[p+2] === 255) mask.push(p / 4);
        return mask;
    }))""", screenshots)
    assert len(masks[0]) > 19 and masks[0] == masks[1]
    right_only = page.evaluate("""() => JSON.parse(document.getElementById('data').textContent)
        .scenarios['run-unseen'].variants.mesh.first_rejections.findIndex(([left,right]) => !left && right)""")
    assert right_only >= 0
    page.get_by_label("Frame", exact=True).fill(str(right_only))
    expect(page.locator("#metrics-b")).to_contain_text("R mesh held")


def test_comparison_waits_for_new_scene_buffers_and_reports_context_loss(page, tmp_path):
    page.goto(generate(tmp_path, "mesh_viewer", "--compare", "--scenario", "synthetic", "--scenario", "stop"))
    expect(page.locator("#status")).to_contain_text("1 person")
    page.evaluate("""() => {
        const read = Response.prototype.arrayBuffer;
        const gate = new Promise(resolve => { window.releaseFrameData = resolve; });
        Response.prototype.arrayBuffer = async function (...args) {
            await gate;
            return read.apply(this, args);
        };
    }""")
    page.get_by_label("Scenario", exact=True).select_option("stop")
    page.get_by_label("Wireframe", exact=True).uncheck()
    after_browser_frames(page)
    expect(page.locator("#status")).to_have_text("Loading…")
    page.evaluate("window.releaseFrameData()")
    expect(page.locator("#trace-title")).to_have_text("Stop response · N3")
    expect(page.locator("#status")).to_contain_text("1 person")
    page.locator("#view-b").evaluate("""canvas => {
        const gl = canvas.getContext('webgl');
        gl.getExtension('WEBGL_lose_context').loseContext();
    }""")
    expect(page.locator("#status")).to_contain_text("WebGL context lost")
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_disabled()
