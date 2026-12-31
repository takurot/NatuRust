import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import naturust


def test_timed_poses_feed_the_python_model():
    t = np.array([2, 2.012, 2.034, 2.049, 2.067])
    positions = np.column_stack([(t - t[0]) ** 2, np.ones_like(t), np.zeros_like(t)])
    timestamps, drives = naturust.drive_from_timed_poses(t, positions, [np.eye(3)] * len(t), 60)
    np.testing.assert_allclose(timestamps, 2 + np.arange(5) / 60)
    np.testing.assert_allclose(np.array(drives)[:, :3], np.tile([-2, -naturust.GRAVITY, 0], (5, 1)))
    model = naturust.SwayModel(400, "none", adult=True)
    assert np.isfinite(model.run(1 / 60, drives)).all()


def test_causal_filter_reports_a_gap_and_can_reset():
    stream = naturust.CausalDriveFilter(cutoff_hz=6, max_gap_s=0.05)
    matrix = np.eye(3)
    position = [0, 1, 0]
    assert stream.push(0, position, matrix) is None
    assert stream.push(0.01, position, matrix) is None
    assert stream.push(0.02, position, matrix) == (0.02, list(naturust.AT_REST))
    with pytest.raises(ValueError, match="gap"):
        stream.push(0.5, position, matrix)
    assert stream.push(0.03, position, matrix) == (0.03, list(naturust.AT_REST))
    stream.reset()
    assert stream.push(0.5, position, matrix) is None


@pytest.mark.parametrize("times,positions", [
    ([0, 0.01], [[0, 0, 0]] * 3),
    ([0, 0.01, 0.02], [[0, 0, 0, 0]] * 3),
])
def test_offline_wrappers_reject_shape_errors(times, positions):
    with pytest.raises(ValueError):
        naturust.drive_from_timed_poses(times, positions, [np.eye(3)] * 3, 60)


def test_offline_stops_at_the_first_excess_item():
    def rotations():
        for _ in range(4):
            yield np.eye(3)
        pytest.fail("read beyond the first excess rotation")

    with pytest.raises(ValueError, match="equal lengths"):
        naturust.drive_from_timed_poses([0.0, 0.01, 0.02], [[0, 0, 0]] * 3, rotations(), 100)


def test_motion_benchmark_runs_with_only_the_wheel_on_path(tmp_path):
    script = Path(__file__).resolve().parents[3] / "validation" / "realism_motion.py"
    environment = {**os.environ, "PATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-O", str(script), "--samples", "1"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["timing"]["local_rustc"] is None
    assert report["timing"]["samples"] == 1
    assert len(report["archived_drive_replay"]) == 4
