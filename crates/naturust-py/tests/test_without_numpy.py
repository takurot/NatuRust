"""C6: without NumPy, naturust imports and steps, and run() and VertexMap raise ImportError.

CI also runs this file in an environment where NumPy is not installed; here NumPy is hidden in a child process.
"""
import subprocess
import sys

SCRIPT = r"""
import sys
sys.modules["numpy"] = None  # import numpy now raises ImportError, as if it were not installed

import naturust

m = naturust.SwayModel(400, "none", adult=True)
moved = m.step(1 / 60, naturust.AT_REST)
assert list(moved) == list(naturust.POINTS)

def fails(call):
    try:
        call()
    except ImportError as e:
        return "numpy" in str(e)
    return False

assert fails(lambda: m.run(1 / 60, [naturust.AT_REST])), "run"
assert fails(lambda: m.run(1 / 60, [])), "run of no frames"
assert fails(lambda: naturust.VertexMap([(0.0, 0.0, 0.0)], (0.0, 0.0, 0.0), m.rest)), "VertexMap"
v2 = naturust.BiomechanicsV2(400, "none", adult=True)
assert v2.positions(v2.step(1 / 60, naturust.AT_REST)) == v2.rest
assert fails(lambda: v2.run(1 / 60, [naturust.AT_REST])), "BiomechanicsV2.run"
print("ok")
"""


def test_without_numpy_only_run_and_vertex_map_need_it():
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
