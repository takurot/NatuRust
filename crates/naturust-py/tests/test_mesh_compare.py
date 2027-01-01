"""Drive the experimental comparison through the viewer's command line."""

import base64
import csv
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "mesh_viewer.py"
sys.path.insert(0, str(ROOT))


def generate(tmp_path, *args):
    output = tmp_path / "comparison.html"
    done = subprocess.run(
        [sys.executable, str(TOOL), "--compare", *args, "-o", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    return done, output


def payloads(output):
    html = output.read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1])
    return html, data


def test_comparison_keeps_adult_guard(tmp_path):
    done, output = generate(tmp_path)
    assert done.returncode == 2
    assert "--adult is required" in done.stderr
    assert not output.exists()


def test_synthetic_comparison_preserves_landmarks_and_uses_common_times(tmp_path):
    done, output = generate(tmp_path, "--adult", "--scenario", "synthetic")
    assert done.returncode == 0, done.stderr
    html, data = payloads(output)
    assert not re.search(r"https?:|<iframe|<link|\bsrc=", html, flags=re.I)
    assert len(data["people"]) == 1
    case = data["scenarios"]["synthetic"]
    assert case["provenance"] == "Synthetic pose"
    assert case["reference"] is None
    assert set(case["variants"]) == {"v1", "input", "mesh", "combined"}
    assert case["time_s"][0] == 0
    assert np.all(np.diff(case["time_s"]) > 0)
    assert case["variants"]["mesh"]["landmarks_m"] == case["variants"]["v1"]["landmarks_m"]
    assert case["variants"]["combined"]["landmarks_m"] == case["variants"]["input"]["landmarks_m"]
    assert case["variants"]["input"]["landmarks_m"] != case["variants"]["v1"]["landmarks_m"]
    scale = data["scale_m"]
    for variant in case["variants"].values():
        raw = gzip.decompress(base64.b64decode(variant["displacement"]))
        mesh = np.frombuffer(raw, dtype="<i2").reshape(len(data["models"]), len(case["time_s"]), 2, -1, 3)
        assert abs(mesh[0, 0]).max() == 0
        good = [i for i, diagnostic in enumerate(variant["diagnostics"]) if not diagnostic["rejection"]]
        assert good
        assert np.max(np.abs(mesh[0, good, 0][:, data["points"]] * scale -
                             np.asarray(variant["landmarks_m"])[good])) <= scale / 2 + 1e-10


def test_archived_reference_agrees_with_r1(tmp_path):
    done, output = generate(tmp_path, "--adult", "--scenario", "run-unseen")
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    case = data["scenarios"]["run-unseen"]
    reference = case["reference"]
    assert reference["case_id"] == "400_none_run_unseen"
    assert reference["quality"] == "ok"
    assert "input" not in case["variants"]
    from validation.realism_metrics import compare_trajectories

    metrics = compare_trajectories(
        case["score_time_s"], case["variants"]["v1"]["score_landmarks_m"], reference["landmarks_m"],
        driver_mps2=case["score_driver_mps2"], period_s=reference["period_s"],
    )
    actual = case["variants"]["v1"]["metrics"]["rmse_m"]
    assert actual == pytest.approx(metrics["rmse_m"], abs=1e-12)
    report = json.loads((ROOT / "validation" / "realism_baseline.json").read_text(encoding="utf-8"))
    archived = next(row for row in report["fem"]["cases"] if row["id"] == reference["case_id"])
    assert actual == pytest.approx(archived["metrics"]["rmse_m"], abs=1e-10)
    mesh = case["variants"]["mesh"]
    stored = np.frombuffer(gzip.decompress(base64.b64decode(mesh["displacement"])), dtype="<i2")
    left = stored.reshape(len(case["time_s"]), 2, -1, 3)[:, 0]
    last = np.zeros_like(left[0])
    assert any(frame["rejection"] for frame in mesh["diagnostics"])
    live = np.frombuffer(gzip.decompress(base64.b64decode(case["landmark_displacement"]["v1"])), dtype="<i2")
    live_left = live.reshape(len(case["time_s"]), 2, 19, 3)[:, 0]
    assert live_left * data["scale_m"] == pytest.approx(
        np.asarray(mesh["landmarks_m"]), abs=data["scale_m"] / 2 + 1e-10)
    assert any(right and not left for left, right in mesh["first_rejections"])
    for offsets, diagnostic in zip(left, mesh["diagnostics"]):
        if diagnostic["rejection"]:
            assert np.array_equal(offsets, last)
        else:
            last = offsets



def test_archived_crowd_landmarks_fit_the_thorax_proxy(tmp_path):
    done, output = generate(tmp_path, "--adult", "--people", "100", "--scenario", "run-unseen", "--profile")
    assert done.returncode == 0, done.stderr
    profile = json.loads(done.stdout)
    assert profile["people"] == 100
    assert profile["unique_models"] == 36
    assert profile["landmark_proxy_conflict_side_frames"]["run-unseen"] == {"v1": 0, "mesh": 0}
    assert all("collision plane" not in reason
               for reason in profile["rejected_side_frames_by_reason"]["run-unseen"]["mesh"])
    _, data = payloads(output)
    assert data["collision_planes"] == [[0.2, 0, 1, 0], [-0.2, 0, 1, 0]]
    case = data["scenarios"]["run-unseen"]["variants"]["mesh"]
    holds = sum(case["rejections"])
    assert 0 < holds <= 1160
    conflicts = case["pin_strain_conflicts"]
    assert sum(conflicts) == 208
    assert all(impossible <= held for impossible, held in zip(conflicts, case["rejections"]))
    assert profile["pin_strain_conflict_side_frames"]["run-unseen"]["mesh"] == sum(conflicts)
    assert profile["max_consecutive_held_frames"]["run-unseen"]["mesh"] <= 11


def test_pin_strain_bound_uses_edge_paths():
    from tools.mesh_constraints import pin_strain_bounds

    vertices = np.array([[0, 0, 0], [.01, 0, 0], [.01, .01, 0]])
    bounds = pin_strain_bounds(vertices, np.array([[0, 1], [1, 2]]), np.array([2]),
                               np.array([0]), max_strain=.5)
    assert bounds.conflicts(np.array([[[.025, 0, 0]], [[.031, 0, 0]]])).tolist() == [0, 1]


def test_local_attachment_export_uses_45_mm_from_u4_through_u5(tmp_path):
    done, output = generate(tmp_path, "--adult", "--scenario", "synthetic",
                            "--local-attachment", "--profile")
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    columns = data["shape"][1]
    stride = (columns - 1) // 4
    vertices = np.frombuffer(base64.b64decode(data["models"][0]["rest"][0]), dtype="<f4").reshape(-1, 3)
    widths = np.linalg.norm(vertices[:columns] - vertices[columns:2 * columns], axis=1)
    assert widths[[0, 2 * stride, 2 * stride + 1, 3 * stride, columns - 1]] == pytest.approx(
        [.035, .035, .035 + .01 / stride, .045, .045]
    )
    assert json.loads(done.stdout)["attachment_max_m"] == pytest.approx(.045)


@pytest.mark.parametrize("tier", ["FINE", "COARSE"])
@pytest.mark.parametrize("local_attachment", [False, True])
def test_wide_attachment_builds_all_comparison_configurations(tier, local_attachment):
    import naturust
    from tools import mesh_compare as compare

    for volume in naturust.VOLUMES_ML:
        for condition in naturust.CONDITIONS:
            for side in ("L", "R"):
                rig = compare.setup(volume, condition, side, getattr(compare, tier),
                                    local_attachment=local_attachment)
                offsets, diagnostics = compare.constrained(rig, np.zeros((1, 19, 3)))
                assert diagnostics[0]["rejection"] is None
                assert not offsets.any()


@pytest.mark.parametrize("side, sign", [("L", 1), ("R", -1)])
def test_outside_proxy_targets_are_still_rejected(side, sign):
    from tools import mesh_compare as compare

    rig = compare.setup(400, "none", side, compare.FINE)
    nx, _, nz, offset = rig.collision_plane
    assert nx == pytest.approx(sign * 0.2)
    assert nz == 1 and offset == 0
    landmarks = np.zeros((1, 19, 3))
    x, _, z = rig.vertices[rig.points[0]]
    landmarks[0, 0, 2] = -nx * x - z - 0.001
    targets = rig.vertices[rig.points] + landmarks[0]
    assert np.count_nonzero(compare.proxy_penetration(targets, rig.collision_plane)) == 1
    offsets, diagnostics = compare.constrained(rig, landmarks)
    assert "collision plane penetration" in diagnostics[0]["rejection"]
    assert np.count_nonzero(offsets) == 0


def test_comparison_works_as_a_module(tmp_path):
    output = tmp_path / "module-comparison.html"
    done = subprocess.run(
        [sys.executable, "-m", "tools.mesh_viewer", "--compare", "--adult",
         "--scenario", "synthetic", "-o", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    assert list(data["scenarios"]) == ["synthetic"]


def test_comparison_template_is_protected(tmp_path):
    template = TOOL.with_name("mesh_compare.html")
    before = template.read_bytes()
    done = subprocess.run(
        [sys.executable, str(TOOL), "--adult", "--compare", "-o", str(template)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert done.returncode == 2
    assert template.read_bytes() == before


@pytest.mark.skipif(not os.environ.get("NATURUST_TEST_CLI"), reason="set NATURUST_TEST_CLI to the built Rust CLI")
def test_rust_cli_and_python_viewer_agree_on_the_same_drive(tmp_path):
    from validation.realism_cases import load_case

    case = load_case("400_none_run_unseen")
    drive_csv = tmp_path / "drive.csv"
    output_csv = tmp_path / "rust.csv"
    np.savetxt(drive_csv, np.column_stack((case.timestamps_s, case.drives, case.arms)),
               header="t,fx,fy,fz,wx,wy,wz,ax,ay,az,p", comments="", delimiter=",")
    subprocess.run([os.environ["NATURUST_TEST_CLI"], str(drive_csv), "--adult", "--volume", "400",
                    "-o", str(output_csv)], cwd=ROOT, check=True, timeout=30)
    with output_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    cli_frames = np.asarray(rows[1:], dtype=float)[case.score_from:]
    assert cli_frames[:, 0] == pytest.approx(case.timestamps_s[case.score_from:], abs=5e-9)
    done, output = generate(tmp_path, "--adult", "--scenario", "run-unseen")
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    python_m = data["scenarios"]["run-unseen"]["variants"]["v1"]["score_landmarks_m"]
    assert cli_frames[:, 1:].reshape(-1, 19, 3) == pytest.approx(np.asarray(python_m) * 1000, abs=5.01e-7)


def test_experimental_v2_viewer_runs_the_same_archived_drive(tmp_path):
    done, output = generate(tmp_path, "--adult", "--experimental-v2", "--scenario", "run-unseen")
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    case = data["scenarios"]["run-unseen"]
    physics = case["variants"]["physics"]
    assert "experimental" in data["variants"]["physics"].lower()
    from naturust import BiomechanicsV2
    from validation.realism_cases import load_case

    archive = load_case("400_none_run_unseen")
    model = BiomechanicsV2(400, "none", adult=True)
    expected = model.run(archive.dt_s, archive.drives, archive.arms)[archive.score_from:]
    assert np.asarray(physics["score_landmarks_m"]) == pytest.approx(expected, abs=1e-12)
    assert physics["score_landmarks_m"] != case["variants"]["v1"]["score_landmarks_m"]
    assert physics["rejections"] == case["variants"]["v1"]["rejections"]


def test_repair_comparison_reports_display_holds_and_full_target_misses(tmp_path):
    done, output = generate(tmp_path, "--adult", "--mesh-repair", "--mesh-recovery-step-mm", "60",
                            "--scenario", "run-unseen", "--profile")
    assert done.returncode == 0, done.stderr
    _, data = payloads(output)
    case = data["scenarios"]["run-unseen"]
    repair = case["variants"]["repair"]
    assert repair["source"] == case["variants"]["mesh"]["source"]
    assert repair["landmarks_m"] == case["variants"]["mesh"]["landmarks_m"]
    encoded = gzip.decompress(base64.b64decode(repair["statuses"]))
    statuses = np.frombuffer(encoded, dtype="<i2").reshape(len(data["models"]), len(case["time_s"]), 2)
    recovery = np.frombuffer(gzip.decompress(base64.b64decode(repair["recovery_limited"])), dtype="<i2")
    assert len(recovery) == statuses.size
    assert set(recovery) <= {0, 1}
    holds = int(np.count_nonzero(statuses == 2))
    partial = int(np.count_nonzero(statuses == 1))
    assert partial > 0
    profile = json.loads(done.stdout)
    assert profile["rejected_side_frames"]["run-unseen"]["repair"] == holds
    assert profile["partial_side_frames"]["run-unseen"]["repair"] == partial
    assert profile["full_target_missed_side_frames"]["run-unseen"]["repair"] == holds + partial
    interval = profile["longest_full_target_missed_intervals"]["run-unseen"]["repair"]
    assert interval["frames"] == profile["max_consecutive_full_target_missed_frames"]["run-unseen"]["repair"]
    assert interval["last_display_frame"] - interval["first_display_frame"] + 1 == interval["frames"]
    assert interval["side"] in ("L", "R")
    categories = profile["pin_conflict_side_frames_by_category"]["run-unseen"]["repair"]
    assert set(categories) == {"stretch", "compression", "plane_vertex"}
    incompatible = profile["tracked_incompatible_side_frames"]["run-unseen"]
    assert incompatible["mesh"] == incompatible["repair"]


def test_repair_archived_run_recovers_left_run_but_right_run_is_incompatible():
    from tools import mesh_compare as compare

    data = compare.motion("run-unseen")
    shown = compare.shown_frames(data.timestamps_s, data.score_from)
    left = compare.setup(984.55, "none", "L", compare.COARSE)
    right = compare.setup(984.55, "none", "R", compare.COARSE)
    left_motion = compare.simulate(left, data, "v1")[shown]
    _, original = compare.constrained(left, left_motion)
    assert all(frame["rejection"] for frame in original[9:20])
    _, repaired = compare.tracked(left, left_motion, None)
    assert compare.longest_hold(frame["status"] != "exact" for frame in repaired[9:20]) <= 4

    right_motion = compare.simulate(right, data, "v1")[shown]
    _, right_frames = compare.tracked(right, right_motion, None)
    assert all(frame["status"] != "exact" and frame["incompatible_pins"] for frame in right_frames[10:17])
    assert any(frame["pin_conflicts"]["compression"] is not None for frame in right_frames[10:17])


def test_mesh_recovery_limit_requires_repair_mode(tmp_path):
    done, output = generate(tmp_path, "--adult", "--mesh-recovery-step-mm", "60")
    assert done.returncode == 2
    assert "--mesh-recovery-step-mm requires --mesh-repair" in done.stderr
    assert not output.exists()
