import subprocess
import sys

import naturust
import numpy as np
import pytest


DT = 1 / 60
DRIVES = np.tile(naturust.AT_REST, (16, 1))
DRIVES[1:, :3] = [0.6, -8.0, 0.5]


def test_profile_identity_and_adult_gate():
    spec = naturust.BodyProfile(467.105, "bra", side="R", softness=1.2)
    assert spec.version == 1
    assert spec.model_id == "v1-output-space"
    assert spec.volume_ml == 467.105
    assert spec.volume_bounds_ml == (400, 534.21)
    assert spec.condition == "bra" and spec.side == "R" and spec.softness == 1.2
    assert spec.experimental
    for value in [None, False, 1]:
        with pytest.raises(naturust.NotAdultError):
            naturust.ProfileModel(spec, adult=value)


@pytest.mark.parametrize("volume", [99.0, 985.0, float("inf"), float("nan")])
def test_invalid_volume_is_rejected(volume):
    with pytest.raises(ValueError, match="volume_ml"):
        naturust.BodyProfile(volume, "none")


def test_interior_matches_independently_advanced_endpoints():
    spec = naturust.BodyProfile(467.105, "bra", side="R")
    model = naturust.ProfileModel(spec, adult=True)
    models = [naturust.SwayModel(v, "bra", adult=True, side="R") for v in (400, 534.21)]
    arms = np.linspace(-0.6, 0.8, len(DRIVES))
    expected = (models[0].run(DT, DRIVES, arms) + models[1].run(DT, DRIVES, arms)) / 2
    np.testing.assert_allclose(model.run(DT, DRIVES, arms), expected, atol=1e-14, rtol=0)
    positions = model.positions(expected[-1])
    for point, value in model.rest.items():
        expected_rest = (np.array(models[0].rest[point]) + models[1].rest[point]) / 2
        np.testing.assert_allclose(value, expected_rest, atol=1e-14, rtol=0)
        np.testing.assert_allclose(positions[point], expected_rest + expected[-1, naturust.POINTS.index(point)],
                                   atol=1e-14, rtol=0)


def test_independently_configured_sides_and_arms():
    left = naturust.ProfileModel(naturust.BodyProfile(510, "none"), adult=True)
    right_spec = naturust.BodyProfile(730, "sports", side="R")
    right = naturust.ProfileModel(right_spec, adult=True)
    left_expected = naturust.ProfileModel(left.profile, adult=True).run(DT, DRIVES)
    right_arms = np.linspace(-0.5, 0.5, len(DRIVES))
    different_arms = naturust.ProfileModel(right_spec, adult=True).run(DT, DRIVES, -right_arms)
    right_frames = np.asarray([list(right.step(DT, d, arm).values()) for d, arm in zip(DRIVES, right_arms)])
    np.testing.assert_array_equal(left.run(DT, DRIVES), left_expected)
    assert not np.allclose(right_frames, different_arms)


def test_invalid_batch_does_not_advance_profile():
    spec = naturust.BodyProfile(510, "none")
    model = naturust.ProfileModel(spec, adult=True)
    invalid = np.zeros(len(DRIVES))
    invalid[-1] = 2.0
    with pytest.raises(ValueError):
        model.run(DT, DRIVES, invalid)
    expected = naturust.ProfileModel(spec, adult=True).run(DT, DRIVES)
    np.testing.assert_array_equal(model.run(DT, DRIVES), expected)


def test_overflow_drive_is_rejected_before_advancing_profile():
    spec = naturust.BodyProfile(475, "bra")
    model = naturust.ProfileModel(spec, adult=True)
    model.step(DT, naturust.AT_REST)
    extreme = np.array(naturust.AT_REST)
    extreme[3] = 1e200
    with pytest.raises(ValueError, match="drive"):
        model.step(DT, extreme)
    with pytest.raises(ValueError, match=r"frame 1.*drive"):
        model.run(DT, [DRIVES[1], extreme], [0.5, 0.0])

    control = naturust.ProfileModel(spec, adult=True)
    control.step(DT, naturust.AT_REST)
    np.testing.assert_array_equal(model.run(DT, DRIVES), control.run(DT, DRIVES))


def test_profile_constructs_and_steps_without_numpy():
    script = """
import sys
sys.modules['numpy'] = None
import naturust

profile = naturust.BodyProfile(500, 'none')
model = naturust.ProfileModel(profile, adult=True)
assert list(model.step(1 / 60, naturust.AT_REST)) == list(naturust.POINTS)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
