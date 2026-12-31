import copy

import naturust
import numpy as np
import pytest


def test_v2_adult_guard_and_maxwell_inputs():
    with pytest.raises(naturust.NotAdultError):
        naturust.BiomechanicsV2(400, "bra", adult=1)
    for knobs in ({}, {"relaxation_seconds": -1, "stiffness_fraction": .25},
                  {"relaxation_seconds": .04, "stiffness_fraction": float("nan")}):
        with pytest.raises(ValueError):
            naturust.BiomechanicsV2(400, "bra", adult=True, residual="maxwell", **knobs)
    with pytest.raises(ValueError):
        naturust.BiomechanicsV2(400, "bra", adult=True, relaxation_seconds=.04)


def test_reference_has_same_batch_output_as_v1():
    options = dict(adult=True, side="R", softness=1.5, damping=.8)
    baseline = naturust.SwayModel(400, "bra", **options)
    comparison = naturust.BiomechanicsV2(400, "bra", residual="v1", **options)
    drive = np.tile(naturust.AT_REST, (10, 1))
    drive[:, 1] += np.linspace(-4, 5, len(drive))
    arms = np.linspace(-1, 1, len(drive))
    assert comparison.rest == baseline.rest
    np.testing.assert_array_equal(comparison.run(1/60, drive, arms), baseline.run(1/60, drive, arms))


def test_v2_trial_rejects_a_bad_batch_and_copy_advances_independently():
    model = naturust.BiomechanicsV2(400, "bra", adult=True, residual="maxwell",
                                    relaxation_seconds=.04, stiffness_fraction=.25)
    original = model.step(.01, naturust.AT_REST)
    assert original == dict.fromkeys(naturust.POINTS, (0.0, 0.0, 0.0))
    assert model.positions(original) == model.rest
    twin = copy.copy(model)
    drive = [naturust.AT_REST, (1e300, *naturust.AT_REST[1:])]
    with pytest.raises(ValueError, match="frame 1"):
        model.run(.01, drive)
    assert model.step(.01, (5, *naturust.AT_REST[1:])) == twin.step(.01, (5, *naturust.AT_REST[1:]))
    model.reset()
    assert model.step(.01, naturust.AT_REST) == original
