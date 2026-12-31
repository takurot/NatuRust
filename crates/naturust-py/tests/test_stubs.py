"""The .pyi stubs match the installed extension, and the package says it is typed."""
import subprocess
import sys
from importlib import resources

import pytest


def test_package_is_marked_typed():
    assert resources.files("naturust").joinpath("py.typed").is_file()
    assert resources.files("naturust").joinpath("_naturust.pyi").is_file()


def test_stubtest_finds_no_difference():
    pytest.importorskip("mypy")
    done = subprocess.run([sys.executable, "-m", "mypy.stubtest", "naturust"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


USAGE = """
from decimal import Decimal
from typing import Any

import numpy as np
import naturust

m = naturust.SwayModel(Decimal("400"), "none", adult=True, softness=Decimal("1.5"))
moved = m.step(1 / 60, ["0"] * 9, "0")
m.step(np.float32(1 / 60), naturust.AT_REST)
naturust.drive_from_poses(np.zeros((3, 3)), np.stack([np.eye(3)] * 3), 60)
m.positions(moved)
clock, drives = naturust.drive_from_timed_poses([0.0, 0.02, 0.04], np.zeros((3, 3)), [np.eye(3)] * 3, 60)
stream = naturust.CausalDriveFilter(cutoff_hz=8)
stream.push(clock[0], [0.0, 0.0, 0.0], np.eye(3))
m.step(1 / 60, drives[0])
frames = m.run(1 / 60, np.zeros((3, 9)), [0.0, 0.0, 0.0])
vmap = naturust.VertexMap([(0.0, 1.0, 0.1)], (0.0, 1.0, 0.1), m.rest, size=1.1)
world: np.ndarray[Any, np.dtype[np.float64]] = vmap.apply(frames[0], np.eye(3))
weights: dict[str, float] = vmap.weights(0)
"""


def test_mypy_accepts_calls_the_bindings_accept(tmp_path):
    pytest.importorskip("mypy")
    script = tmp_path / "usage.py"
    script.write_text(USAGE)
    done = subprocess.run([sys.executable, "-m", "mypy", "--strict", "--no-incremental", str(script)],
                          capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
