"""Contracts for the ACCAD validation workflow without external test data."""
import os
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from validation.realism_accad import fit_pose, make_motion


def fixture():
    chest = np.array([[0., .25, -.10], [0., .05, -.10],
                      [0., .25, .10], [0., .05, .10]])
    arms = np.array([[.16, .24, 0.], [.16, .05, .04],
                     [-.16, .24, 0.], [-.16, .05, -.04]])
    markers = np.concatenate((chest, arms))
    theta = np.arange(14) * .015
    cs, sn = np.cos(theta), np.sin(theta)
    rotation = np.array([[cs, cs*0, sn], [cs*0, cs*0+1, cs*0], [-sn, cs*0, cs]]).transpose(2, 0, 1)
    translation = np.column_stack((theta, theta*0, theta*0))
    return markers @ rotation.transpose(0, 2, 1) + translation[:, None], chest, rotation


def test_thorax_rigid_fit_recovers_rotation_and_arm_channel():
    marker_frames, chest, expected_rotation = fixture()
    position, rotation, arm, error = fit_pose(marker_frames, chest)
    np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
    np.testing.assert_allclose(position, marker_frames[:, :4].mean(axis=1))
    np.testing.assert_allclose(error, 0., atol=1e-12)
    np.testing.assert_allclose(arm, arm[0], atol=1e-12)
    assert 0 < arm[0] < 1


def test_motion_uses_same_60_hz_clock_and_initial_drive():
    marker_frames, chest, _ = fixture()
    motion, summary = make_motion("accad-turn", marker_frames, 120., chest)
    np.testing.assert_allclose(motion.timestamps_s, np.arange(7) / 60)
    assert motion.arms.shape == (7,)
    np.testing.assert_array_equal(motion.drives["v1"][0], motion.drives["input"][0])
    assert motion.drives["input"].shape == motion.drives["v1"].shape == (7, 9)
    assert summary["capture_frames"] == 14
    with pytest.raises(ValueError, match="120 Hz"):
        make_motion("accad-turn", marker_frames, 100., chest)


def test_visual_metrics_compare_same_held_frames_and_measure_exact_reentry():
    import json

    from tools.mesh_compare import pack_int16
    from validation.realism_accad import visual_metrics

    shape = (1, 3, 2, 1, 3)
    live = np.zeros(shape, dtype=np.int16)
    live[0, 1, 0, 0, 0] = 10
    live[0, 2, 0, 0, 0] = 15
    legacy = live.copy()
    legacy[:, 1] = 0
    tracked = live.copy()
    tracked[0, 1, 0, 0, 0] = 6
    legacy_status = [[[0, 0], [2, 0], [0, 0]]]
    tracked_status = [[[0, 0], [1, 0], [0, 0]]]
    data = {
        "people": [0, 0],
        "models": [{"label": "400 mL, none"}],
        "shape": [1, 1],
        "points": [0],
        "scale_m": .001,
        "scenarios": {
            "stop": {
                "time_s": [0, 1, 2],
                "landmark_displacement": {"input": pack_int16(live)},
                "variants": {
                    key: {"source": "input", "displacement": pack_int16(frames),
                          "statuses": pack_int16(status)}
                    for key, frames, status in (("mesh", legacy, legacy_status),
                                                ("combined", legacy, legacy_status),
                                                ("repair", tracked, tracked_status),
                                                ("repair-combined", tracked, tracked_status))
                },
            },
        },
    }
    data["scenarios"]["stop"]["variants"]["repair"]["recovery_limited"] = pack_int16(
        [[[0, 0], [1, 0], [0, 0]]]
    )
    html = '<script id="data" type="application/json">' + json.dumps(data) + '</script>'
    results = visual_metrics(html)["stop"]
    assert results["mesh"]["baseline_held_gap_p95_mm"] == 10
    assert results["repair"]["baseline_held_gap_p95_mm"] == 4
    assert results["mesh"]["max_recovery_step_mm"] == 15
    assert results["repair"]["max_recovery_step_mm"] == 9
    assert results["repair"]["max_step_into_exact_mm"] == 9
    assert results["repair"]["recovery_count"] == 4
    assert results["repair"]["recovery_limited_side_frames"] == 2
    assert results["repair"]["worst_held_runs"] == []
    assert results["repair"]["worst_full_target_missed_runs"] == [
        {"model": "400 mL, none", "side": "L", "frames": 1, "start_s": 1, "end_s": 1},
    ]

    assert results["repair"]["gap_over_30_mm_side_frames"] == 0
    data["scale_m"] = .01
    html = '<script id="data" type="application/json">' + json.dumps(data) + '</script>'
    assert visual_metrics(html)["stop"]["repair"]["gap_over_30_mm_side_frames"] == 2


def test_cli_rejects_aliased_outputs_before_opening_archive(tmp_path, capsys):
    from validation.realism_accad import main

    output = tmp_path / "compare.html"
    report = tmp_path / "report.json"
    output.write_text("original", encoding="utf-8")
    os.link(output, report)
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing.zip"), "-o", str(output), "--report", str(report)])
    assert error.value.code == 2
    assert "must be distinct" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "original"


def test_cli_rejects_writing_html_over_input_archive(tmp_path, capsys):
    from validation.realism_accad import main

    archive = tmp_path / "capture.zip"
    archive.write_bytes(b"original")
    output = tmp_path / "." / "capture.zip"
    with pytest.raises(SystemExit) as error:
        main([str(archive), "-o", str(output), "--report", str(tmp_path / "report.json")])
    assert error.value.code == 2
    assert "must be distinct" in capsys.readouterr().err
    assert archive.read_bytes() == b"original"


def test_cli_checks_case_aliases_after_creating_output(tmp_path, monkeypatch, capsys):
    from validation import realism_accad as accad

    probe = tmp_path / "CaseProbe"
    probe.touch()
    if not (tmp_path / "caseprobe").exists():
        pytest.skip("requires a case-insensitive filesystem")
    monkeypatch.setattr(accad, "load_motions", lambda archive: ({}, {}))
    monkeypatch.setattr(accad.viewer, "page", lambda *args, **kwargs: ("<body></body>", {}))
    monkeypatch.setattr(accad, "visual_metrics", lambda html: {})
    output, report = tmp_path / "compare.html", tmp_path / "COMPARE.html"
    with pytest.raises(SystemExit) as error:
        accad.main([str(tmp_path / "capture.zip"), "-o", str(output), "--report", str(report)])
    assert error.value.code == 2
    assert "must be distinct" in capsys.readouterr().err
    assert not output.exists() and not report.exists()


def test_cli_writes_to_distinct_target_of_a_dangling_output_symlink(tmp_path, monkeypatch):
    from validation import realism_accad as accad

    target, report = tmp_path / "compare.html", tmp_path / "audit.json"
    output = tmp_path / "link.html"
    try:
        output.symlink_to(target)
    except OSError:
        pytest.skip("symlinks require OS permission")
    report.write_text("old report", encoding="utf-8")
    monkeypatch.setattr(accad, "load_motions", lambda archive: ({}, {}))
    monkeypatch.setattr(accad.viewer, "page", lambda *args, **kwargs: ("<body></body>", {}))
    monkeypatch.setattr(accad, "visual_metrics", lambda html: {})
    accad.main([str(tmp_path / "capture.zip"), "-o", str(output), "--report", str(report)])
    assert output.is_symlink()
    assert "Open Motion Project" in target.read_text(encoding="utf-8")
    assert '"visual_metrics": {}' in report.read_text(encoding="utf-8")


def test_cli_preserves_existing_destination_of_unresolvable_symlink(tmp_path, monkeypatch, capsys):
    from validation import realism_accad as accad

    keep = tmp_path / "keep.html"
    keep.write_text("keep me", encoding="utf-8")
    output = tmp_path / "link.html"
    try:
        output.symlink_to("missing/../keep.html")
    except OSError:
        pytest.skip("symlinks require OS permission")
    if output.exists():
        pytest.skip("filesystem resolves the intermediate missing component")
    monkeypatch.setattr(accad, "load_motions", lambda archive: ({}, {}))
    monkeypatch.setattr(accad.viewer, "page", lambda *args, **kwargs: ("<body></body>", {}))
    monkeypatch.setattr(accad, "visual_metrics", lambda html: {})
    report = tmp_path / "audit.json"
    with pytest.raises(SystemExit) as error:
        accad.main([str(tmp_path / "capture.zip"), "-o", str(output), "--report", str(report)])
    assert error.value.code == 2
    assert "cannot resolve" in capsys.readouterr().err
    assert output.is_symlink() and not report.exists()
    assert keep.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("folder_is_html", [False, True])
def test_cli_rejects_directory_before_changing_either_output(tmp_path, monkeypatch, capsys, folder_is_html):
    from validation import realism_accad as accad

    folder = tmp_path / "folder"
    folder.mkdir()
    other = tmp_path / "other"
    if not folder_is_html:
        other.write_text("original", encoding="utf-8")
    output, report = (folder, other) if folder_is_html else (other, folder)
    monkeypatch.setattr(accad, "load_motions", lambda archive: ({}, {}))
    monkeypatch.setattr(accad.viewer, "page", lambda *args, **kwargs: ("<body></body>", {}))
    monkeypatch.setattr(accad, "visual_metrics", lambda html: {})
    with pytest.raises(SystemExit) as error:
        accad.main([str(tmp_path / "input.zip"), "-o", str(output), "--report", str(report)])
    assert error.value.code == 2
    assert "regular file" in capsys.readouterr().err
    if folder_is_html:
        assert not other.exists()
    else:
        assert other.read_text(encoding="utf-8") == "original"
