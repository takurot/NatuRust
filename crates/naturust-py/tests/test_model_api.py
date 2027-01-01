"""SPEC 6.1 and the Python rows of SPEC 9 for SwayModel."""
import copy
import math
import pickle
import subprocess
import sys
from decimal import Decimal

import pytest

import natupy
import naturust
from motion import DT, synthetic

CONSTANTS = ["AT_REST", "CONDITIONS", "DAMPING_RANGE", "GRAVITY", "MAX_VOLUME_ML", "POINTS", "SOFTNESS_RANGE",
             "VOLUMES_ML"]


def outcome(call):
    try:
        return "ok", call()
    except Exception as e:  # noqa: BLE001 - the type and text are what is compared
        return type(e).__name__, str(e)


def both(make):
    return outcome(lambda: make(natupy)), outcome(lambda: make(naturust))


def test_exports_every_name_of_natupy():
    assert naturust.__all__ == natupy.__all__ + [
        "VertexMap", "drive_from_timed_poses", "CausalDriveFilter", "VertexMapAdvanced", "MeshFrameError", "MeshTracker",
        "BodyProfile", "ProfileModel", "BiomechanicsV2",
    ]
    assert all(hasattr(naturust, name) for name in natupy.__all__)


@pytest.mark.parametrize("name", CONSTANTS)
def test_constants_equal_natupy(name):
    ours, theirs = getattr(naturust, name), getattr(natupy, name)
    assert ours == theirs and type(ours) is type(theirs)


def test_not_adult_error_is_a_value_error():
    assert issubclass(naturust.NotAdultError, ValueError)


@pytest.mark.parametrize("adult", [False, 1, 1.0, "yes", None])
def test_only_true_itself_confirms_an_adult(adult):
    with pytest.raises(naturust.NotAdultError) as e:
        naturust.SwayModel(400, "none", adult=adult)
    assert str(e.value) == str(pytest.raises(natupy.NotAdultError, natupy.SwayModel, 400, "none", adult=adult).value)


@pytest.mark.parametrize("args,kwargs", [
    ((400, "none"), {}),
    ((400, "nope"), {"adult": True}),
    ((400, ["none"]), {"adult": True}),
    ((401, "none"), {"adult": True}),
    (("400", "none"), {"adult": True}),
    ((None, "none"), {"adult": True}),
    ((400, "none"), {"adult": True, "side": "X"}),
    ((400, "none"), {"adult": True, "softness": 0.9}),
    ((400, "none"), {"adult": True, "softness": 2.1}),
    ((400, "none"), {"adult": True, "softness": math.nan}),
    ((400, "none"), {"adult": True, "damping": 0.2}),
    ((400, "none"), {"adult": True, "damping": 1.1}),
    ((400, "none"), {"adult": True, "damping": "1"}),
])
def test_construction_errors_match_natupy(args, kwargs):
    reference, ours = both(lambda m: m.SwayModel(*args, **kwargs))
    assert reference[0] != "ok"
    assert ours == reference


@pytest.mark.parametrize("volume", [400, 400.0, Decimal("400"), True * 400, 984.55])
@pytest.mark.parametrize("condition", ["none", "ブラ", "スポブラ", "ビキニ", "なし"])
def test_accepts_volumes_equal_to_the_list_and_japanese_aliases(volume, condition):
    model, reference = naturust.SwayModel(volume, condition, adult=True), natupy.SwayModel(volume, condition, adult=True)
    assert (model.volume_ml, model.condition, model.side) == (reference.volume_ml, reference.condition, reference.side)
    assert type(model.volume_ml) is float and type(model.condition) is str


@pytest.mark.parametrize("dt,drive,arm", [
    (0, natupy.AT_REST, 0.0),
    (-DT, natupy.AT_REST, 0.0),
    (math.inf, natupy.AT_REST, 0.0),
    (math.nan, natupy.AT_REST, 0.0),
    (DT, natupy.AT_REST[:8], 0.0),
    (DT, list(natupy.AT_REST) + [0.0], 0.0),
    (DT, [math.nan] + list(natupy.AT_REST[1:]), 0.0),
    (DT, natupy.AT_REST, math.inf),
    (DT, natupy.AT_REST, 1.01),
    (DT, natupy.AT_REST, -2),
    (DT, [None] * 9, 0.0),
    (DT, ["x"] * 9, 0.0),
    (DT, natupy.AT_REST, None),
    ("0.1", natupy.AT_REST, 0.0),
    (DT, 5, 0.0),
])
def test_step_errors_match_natupy(dt, drive, arm):
    reference, ours = both(lambda m: m.SwayModel(400, "none", adult=True).step(dt, drive, arm))
    assert reference[0] != "ok"
    assert ours == reference


def test_step_returns_a_dict_of_tuples_in_point_order():
    moved = naturust.SwayModel(400, "none", adult=True).step(DT, natupy.AT_REST)
    assert list(moved) == list(natupy.POINTS)
    assert all(type(v) is tuple and len(v) == 3 and all(type(x) is float for x in v) for v in moved.values())


@pytest.mark.parametrize("convert", [
    tuple, list, iter, lambda d: (x for x in d), lambda d: [str(x) for x in d], lambda d: [Decimal(x) for x in d],
    lambda d: [int(x) for x in d],
])
def test_drive_can_be_any_iterable_of_float_convertibles(convert):
    # Against naturust with float lists: natupy's sum() rounds differently from Python 3.12 on.
    a, b = naturust.SwayModel(300, "bra", adult=True), naturust.SwayModel(300, "bra", adult=True)
    for i in range(10):
        d, p = synthetic(i * DT)
        expected = b.step(DT, [float(x) for x in convert(d)], float(str(p)))
        assert a.step(DT, convert(d), str(p)) == expected


def test_dt_above_an_hour_is_rejected():
    model = naturust.SwayModel(400, "none", adult=True)
    model.step(DT, natupy.AT_REST)
    with pytest.raises(ValueError):
        model.step(3600.5, natupy.AT_REST)
    model.step(3600, natupy.AT_REST)


def test_overflowing_input_gives_nan_not_an_exception():
    model = naturust.SwayModel(400, "none", adult=True)
    model.step(DT, natupy.AT_REST)
    moved = model.step(DT, [1e200] * 9, 0.0)
    assert any(math.isnan(x) for v in moved.values() for x in v)
    model.reset()
    assert model.step(DT, natupy.AT_REST) == naturust.SwayModel(400, "none", adult=True).step(DT, natupy.AT_REST)


def test_readable_attributes_match_natupy():
    model = naturust.SwayModel(635.07, "sports", adult=True, side="R", softness=1.5, damping=0.5)
    reference = natupy.SwayModel(635.07, "sports", adult=True, side="R", softness=1.5, damping=0.5)
    for name in ["rest", "volume_ml", "condition", "side", "softness", "damping"]:
        assert getattr(model, name) == getattr(reference, name)


@pytest.mark.parametrize("name", ["softness", "damping", "rest", "volume_ml", "condition", "side"])
def test_attributes_are_read_only(name):
    model = naturust.SwayModel(400, "none", adult=True)
    with pytest.raises(AttributeError):
        setattr(model, name, getattr(model, name))


def test_rest_is_a_new_dict_on_each_read():
    model = naturust.SwayModel(400, "none", adult=True)
    rest = model.rest
    rest["N3"] = (0.0, 0.0, 0.0)
    assert model.rest["N3"] != (0.0, 0.0, 0.0) and model.rest is not model.rest


def test_tune_keeps_the_value_not_given_and_rejects_like_natupy():
    model = naturust.SwayModel(400, "none", adult=True)
    model.tune(softness=1.5)
    model.tune(damping=0.5)
    assert (model.softness, model.damping) == (1.5, 0.5)
    for knobs in [{"softness": 3}, {"damping": 0.1}, {"softness": math.nan}]:
        reference, ours = both(lambda m: m.SwayModel(400, "none", adult=True).tune(**knobs))
        assert ours == reference and reference[0] == "ValueError"
    with pytest.raises(ValueError):
        model.tune(softness=1.2, damping=5)
    assert (model.softness, model.damping) == (1.5, 0.5)
    with pytest.raises(TypeError):
        model.tune(1.2)


def test_positions_match_natupy():
    model, reference = naturust.SwayModel(400, "bra", adult=True, side="R"), natupy.SwayModel(400, "bra", adult=True, side="R")
    moved = reference.step(DT, *synthetic(0.3))
    assert model.positions(moved) == reference.positions(moved)


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy])
def test_copies_carry_the_state_and_are_independent(duplicate):
    original = naturust.SwayModel(400, "bra", adult=True)
    reference = naturust.SwayModel(400, "bra", adult=True)
    for i in range(30):
        original.step(DT, *synthetic(i * DT)), reference.step(DT, *synthetic(i * DT))
    twin = duplicate(original)
    assert type(twin) is naturust.SwayModel
    assert twin.step(DT, *synthetic(30 * DT)) == duplicate(reference).step(DT, *synthetic(30 * DT))
    for _ in range(20):
        twin.step(DT, [5.0] * 9, 1.0)
    twin.tune(softness=2)
    for i in range(30, 50):
        assert original.step(DT, *synthetic(i * DT)) == reference.step(DT, *synthetic(i * DT))
    assert original.softness == 1.0


def test_cannot_be_pickled_or_subclassed():
    with pytest.raises((TypeError, pickle.PicklingError)):
        pickle.dumps(naturust.SwayModel(400, "none", adult=True))
    with pytest.raises(TypeError):
        type("Child", (naturust.SwayModel,), {})


def test_import_and_step_work_without_numpy():
    code = ("import sys; sys.modules['numpy'] = None\n"
            "import naturust\n"
            "m = naturust.SwayModel(400, 'none', adult=True)\n"
            "m.step(1 / 120, naturust.AT_REST); print(len(m.step(1 / 120, naturust.AT_REST)))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "19"


def test_explicit_none_side_is_rejected_like_natupy():
    reference, ours = both(lambda m: m.SwayModel(400, "none", adult=True, side=None))
    assert ours == reference and reference[0] == "ValueError"


def test_drive_generator_may_read_the_model_during_step():
    model, reference = naturust.SwayModel(400, "none", adult=True), naturust.SwayModel(400, "none", adult=True)
    for m in (model, reference):
        m.step(DT, natupy.AT_REST)
    got = model.step(DT, (x * model.softness for x in synthetic(0.2)[0]))
    assert got == reference.step(DT, synthetic(0.2)[0])


def test_tune_values_may_read_the_model():
    model = naturust.SwayModel(400, "none", adult=True)

    class Softer(float):
        def __float__(self):
            return model.softness + 0.5

    model.tune(softness=Softer(1.0))
    assert model.softness == 1.5
