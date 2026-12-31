import json
import struct
import zipfile

import numpy as np
import pytest

from validation.realism_eval import (
    FRAME_RATE_GATE_RUNS,
    build_report,
    compare_trajectories,
    load_case,
    synthetic_cases,
)
from validation.realism_perf import summarise_samples


def trajectory(values, axis):
    out = np.zeros((len(values), 19, 3))
    out[:, :, axis] = np.asarray(values)[:, None]
    return out


def test_axis_and_amplitude_errors_are_separate():
    t = np.arange(120) / 120
    wave = np.sin(2 * np.pi * t)
    reference = trajectory(0.01 * wave, 1)
    shifted_axis = compare_trajectories(t, trajectory(0.01 * wave, 0), reference)
    point = shifted_axis["points"]["N3"]
    assert point["axis_rmse_m"] == pytest.approx([0.01 / np.sqrt(2), 0.01 / np.sqrt(2), 0])
    assert point["vector_rmse_m"] == pytest.approx(0.01)
    assert point["relative_peak_to_peak_error"] == [None] * 3

    doubled = compare_trajectories(t, 2 * reference, reference, period_s=1)["points"]["N3"]
    assert doubled["candidate"]["peak_to_peak_m"] == pytest.approx([0, 0.04, 0])
    assert doubled["relative_peak_to_peak_error"] == [None, 1, None]
    assert doubled["candidate"]["peak_time_s"] == [None, 0.25, None]


def test_phase_is_signed_and_uses_the_declared_drive_period():
    t = np.arange(120) / 120
    wave = np.sin(2 * np.pi * t)
    driver = np.stack([0 * t, wave, 0 * t], axis=-1)
    reference = trajectory(0.01 * wave, 1)
    late = trajectory(0.01 * np.sin(2 * np.pi * (t - 0.125)), 1)
    points = compare_trajectories(t, late, reference, period_s=1, driver_mps2=driver)["points"]
    assert points["N3"]["candidate"]["phase_lag_rad"] == [None, pytest.approx(np.pi / 4), None]
    assert points["N3"]["reference"]["phase_lag_rad"] == [None, pytest.approx(0), None]
    no_period = compare_trajectories(t, late, reference, driver_mps2=driver)["points"]["N3"]
    assert no_period["candidate"]["phase_lag_rad"] == [None] * 3


def test_phase_uses_the_driver_harmonic_that_dominates_the_axis():
    t = np.arange(120) / 120
    wave = np.sin(4 * np.pi * t)
    driver = np.stack([0 * t, wave, 0 * t], axis=-1)
    reference = trajectory(0.01 * wave, 1)
    late = trajectory(0.01 * np.sin(4 * np.pi * (t - 0.0625)), 1)
    metrics = compare_trajectories(t, late, reference, period_s=1, driver_mps2=driver)
    assert metrics["phase_driver_hz"] == [None, 2.0, None]
    assert metrics["points"]["N3"]["candidate"]["phase_lag_rad"][1] == pytest.approx(np.pi / 4)
    assert metrics["points"]["N3"]["reference"]["phase_lag_rad"][1] == pytest.approx(0.0)


def test_same_derivative_convention_exposes_velocity_and_acceleration_errors():
    t = np.linspace(0, 1, 51) ** 1.2
    reference = trajectory(t**2, 1)
    result = compare_trajectories(t, 2 * reference, reference)["points"]["N3"]
    assert result["reference"]["peak_abs_velocity_mps"] == pytest.approx([0, 2, 0])
    assert result["axis_acceleration_rmse_mps2"] == pytest.approx([0, 2, 0])


def test_slow_ring_down_is_visible_and_unsettled_response_is_null():
    t = np.arange(241) / 120
    reference = trajectory(0.01 * np.exp(-8 * t), 1)
    candidate = trajectory(0.01 * np.exp(-t), 1)
    point = compare_trajectories(t, candidate, reference, stop_s=0)["points"]["N3"]
    assert point["reference"]["stop"]["settling_s"] == pytest.approx(0.375)
    assert point["candidate"]["stop"]["settling_s"] is None
    assert point["candidate"]["stop"]["residual_ratio"] > 0.1


@pytest.mark.parametrize("fault", ["nan", "missing", "duplicate", "backward", "nan_time", "missing_driver"])
def test_bad_samples_are_rejected(fault):
    t = np.arange(5) / 30
    valid = np.zeros((5, 19, 3))
    candidate = valid.copy()
    driver = np.zeros((5, 3))
    if fault == "nan":
        candidate[2, 0, 1] = np.nan
    if fault == "missing":
        candidate = candidate[:-1]
    if fault == "duplicate":
        t[2] = t[1]
    if fault == "backward":
        t[2] = t[0]
    if fault == "nan_time":
        t[2] = np.nan
    if fault == "missing_driver":
        driver = driver[:-1]
    with pytest.raises(ValueError):
        compare_trajectories(t, candidate, valid, driver_mps2=driver)


def test_archived_fem_and_warm_up_share_a_timeline():
    case = load_case("400_none_run_unseen")
    assert case.reference_m.shape == (111, 19, 3)
    assert case.score_from == 333
    assert case.timestamps_s[case.score_from] == pytest.approx(2)
    assert case.timestamps_s[-1] == pytest.approx(8 / 3 - 1 / 166.5)
    assert case.reference_m[0, 0, 0] == pytest.approx(0.0077472)
    assert case.split == "unseen"
    assert case.quality == "ok"


def test_archive_roles_and_good_unseen_run_reproduction():
    report = build_report(include_synthetic=False)
    rows = {case["id"]: case for case in report["fem"]["cases"]}
    assert len(rows) == 52
    assert {row["split"] for row in rows.values()} == {"fitted", "development", "unseen"}
    assert sum(row["quality"] == "doubtful" for row in rows.values()) == 6
    assert {row["id"] for row in rows.values() if row["quality"] == "doubtful"} == {
        row["id"] for row in rows.values() if row["exclusion_reason"]
    }
    expected = {
        "400_none_run_unseen": (57.366, 61.083, 2.891),
        "400_bra_run_unseen": (37.123, 33.307, 1.226),
        "400_bikini_run_unseen": (49.410, 42.919, 1.794),
        "743.54_bra_run_unseen": (73.695, 60.302, 2.433),
    }
    assert set(expected) == set(FRAME_RATE_GATE_RUNS)
    for case_id, targets in expected.items():
        assert case_id in report["fem"]["primary_case_ids"]
        metrics = rows[case_id]["metrics"]
        tip = metrics["points"]["N3"]
        assert metrics["phase_driver_hz"][1] == pytest.approx(3)
        assert all(tip[k]["phase_lag_rad"][1] is not None for k in ("candidate", "reference"))
        values = [tip[k]["peak_to_peak_m"][1] for k in ("reference", "candidate")]
        assert 1000 * np.array([*values, metrics["rmse_m"]]) == pytest.approx(targets, abs=0.00051)
    assert all(rows[case_id]["quality"] == "ok" for case_id in report["fem"]["primary_case_ids"])
    assert report["human"]["status"] == "unavailable"
    json.dumps(report, allow_nan=False)


def test_synthetic_rates_share_high_frequency_sources():
    source = synthetic_cases(240)
    assert set(source) == {"rest", "sine", "multi_axis", "angular_velocity", "stop", "direction_change"}
    for rate in (30, 60, 120):
        candidates = synthetic_cases(rate)
        for name, case in candidates.items():
            high = source[name]
            np.testing.assert_array_equal(case.timestamps_s, high.timestamps_s[::240 // rate])
            np.testing.assert_array_equal(case.drives, high.drives[::240 // rate])
            np.testing.assert_array_equal(case.arms, high.arms[::240 // rate])
    assert source["stop"].stop_s == 2
    assert source["angular_velocity"].drives[:, 4].max() > 0
    assert source["direction_change"].drives[:, 0].min() < 0


def test_bench_percentiles_normalise_each_observed_batch():
    stats = summarise_samples({"iters": [1, 2, 10, 4, 100], "times": [10, 40, 300, 160, 5000]})
    assert stats == {"samples": 5, "median_ns": 30.0, "p95_ns": 50.0}
    with pytest.raises(ValueError):
        summarise_samples({"iters": [1, 0], "times": [5, 10]})


@pytest.mark.parametrize("fault", ["missing_row", "wrong_time", "wrong_column", "nan_fem"])
def test_archive_loader_rejects_corrupt_input(tmp_path, monkeypatch, fault):
    from validation import realism_cases

    source = realism_cases.HERE
    case_id = "400_none_run_unseen"
    drive_lines = (source / "run_unseen.csv").read_text().splitlines()
    fem_lines = (source / "fem" / f"{case_id}.csv").read_text().splitlines()
    if fault == "missing_row":
        del drive_lines[3]
    if fault == "wrong_time":
        drive_lines[3] = "0.05," + drive_lines[3].partition(",")[2]
    if fault == "wrong_column":
        fem_lines[0] = fem_lines[0].replace("T1_x_mm", "T1_y_mm")
    if fault == "nan_fem":
        fem_lines[1] = "nan," + fem_lines[1].partition(",")[2]
    (tmp_path / "fem").mkdir()
    (tmp_path / "run_unseen.csv").write_text("\n".join(drive_lines))
    (tmp_path / "fem" / f"{case_id}.csv").write_text("\n".join(fem_lines))
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    with pytest.raises(ValueError):
        load_case(case_id)


def test_incomplete_cycle_leaves_phase_and_relative_range_unavailable():
    t = np.arange(30) / 120
    wave = np.sin(2 * np.pi * t)
    reference = trajectory(0.01 * wave, 1)
    driver = np.stack([0 * t, wave, 0 * t], axis=-1)
    point = compare_trajectories(t, 2 * reference, reference, driver_mps2=driver, period_s=1)["points"]["N3"]
    assert point["candidate"]["phase_lag_rad"] == [None] * 3
    assert point["relative_peak_to_peak_error"] == [None] * 3


def test_peak_time_is_relative_to_the_start_of_the_scored_window():
    t = np.arange(5) / 4
    values = trajectory([0, 0, 0.01, 0, 0], 1)
    result = compare_trajectories(t + 5, values, values)
    assert result["points"]["N3"]["candidate"]["peak_time_s"] == [None, 0.5, None]


def test_stop_window_includes_samples_at_the_quarter_second_boundary():
    t = np.arange(8) / 20
    values = trajectory([0.01, 0.01, 0.0004, 0, 0, 0, 0, 0], 1)
    stop = compare_trajectories(t, values, values, stop_s=0)["points"]["N3"]["candidate"]["stop"]
    assert stop["settling_s"] == pytest.approx(0.1)
    assert stop["residual_ratio"] == pytest.approx(0.04 / np.sqrt(6))

    values = trajectory([0.01, 0, 0, 0, 0, 0], 1)
    stop = compare_trajectories(t[2:], values, values, stop_s=t[2])["points"]["N3"]["candidate"]["stop"]
    assert stop["residual_ratio"] == pytest.approx(1 / np.sqrt(6))


def test_equal_power_prefers_lower_harmonic_and_returns_json_numbers():
    t = np.arange(120) / 120
    wave = np.sin(2 * np.pi * t) + np.sin(4 * np.pi * t)
    driver = np.column_stack((0 * t, wave, 0 * t))
    values = trajectory(0.01 * wave, 1)
    result = compare_trajectories(t, values, values, period_s=np.float32(1), driver_mps2=driver)
    assert result["phase_driver_hz"] == [None, 1.0, None]
    assert result["points"]["N3"]["candidate"]["phase_lag_rad"] == [None, pytest.approx(0), None]
    json.dumps(result, allow_nan=False)


def test_numpy_period_returns_json_safe_driver_frequency():
    t = np.arange(120) / 120
    wave = np.sin(2 * np.pi * t)
    driver = np.column_stack((0 * t, wave, 0 * t))
    values = trajectory(0.01 * wave, 1)
    result = compare_trajectories(t, values, values, period_s=np.float32(1), driver_mps2=driver)
    assert result["phase_driver_hz"] == [None, 1.0, None]
    json.dumps(result, allow_nan=False)


def test_archive_provenance_does_not_depend_on_checkout_line_endings(tmp_path, monkeypatch):
    from validation import realism_cases

    case_id = "400_none_run_unseen"
    original = load_case(case_id)
    (tmp_path / "fem").mkdir()
    for path in ("run_unseen.csv", f"fem/{case_id}.csv"):
        data = (realism_cases.HERE / path).read_text().replace("\n", "\r\n")
        (tmp_path / path).write_bytes(data.encode())
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    assert load_case(case_id).provenance == original.provenance


def test_duplicate_dance_role_is_rejected(tmp_path, monkeypatch):
    from validation import realism_cases

    source = realism_cases.HERE
    roles = (source / "dance_roles.csv").read_text()
    (tmp_path / "dance_roles.csv").write_text(roles + "400,none,unseen\n")
    (tmp_path / "dance.csv").write_bytes((source / "dance.csv").read_bytes())
    (tmp_path / "fem").mkdir()
    (tmp_path / "fem/dance.zip").write_bytes((source / "fem/dance.zip").read_bytes())
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    with pytest.raises(ValueError):
        load_case("400_none_dance")


@pytest.mark.parametrize("archive_contents", [b"not a ZIP", b"PK\x05\x06" + b"\0" * 18])
def test_bad_dance_archive_is_a_validation_error(tmp_path, monkeypatch, archive_contents):
    from validation import realism_cases

    source = realism_cases.HERE
    for path in ("dance_roles.csv", "dance.csv"):
        (tmp_path / path).write_bytes((source / path).read_bytes())
    (tmp_path / "fem").mkdir()
    (tmp_path / "fem/dance.zip").write_bytes(archive_contents)
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    with pytest.raises(ValueError, match=r"dance\.zip.*400_none_dance"):
        load_case("400_none_dance")


@pytest.mark.parametrize("sample", [
    {"iters": [True], "times": [2]},
    {"iters": [1], "times": [None]},
    {"iters": ["1"], "times": [2]},
    {"iters": None, "times": [2]},
])
def test_bench_collector_rejects_non_numeric_or_missing_samples(sample):
    with pytest.raises(ValueError):
        summarise_samples(sample)


def test_volume_alias_cannot_replace_another_manifest_case(tmp_path, monkeypatch):
    from validation import realism_cases

    source = realism_cases.HERE
    roles = (source / "dance_roles.csv").read_text().splitlines()
    roles[1] = "400.0,none,unseen"
    (tmp_path / "dance_roles.csv").write_text("\n".join(roles) + "\n")
    (tmp_path / "dance.csv").write_bytes((source / "dance.csv").read_bytes())
    (tmp_path / "fem").mkdir()
    (tmp_path / "fem/dance.zip").write_bytes((source / "fem/dance.zip").read_bytes())
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    with pytest.raises(ValueError, match="case manifest"):
        load_case("400.0_none_dance")


def test_damaged_deflate_member_is_a_validation_error(tmp_path, monkeypatch):
    from validation import realism_cases

    source = realism_cases.HERE
    for filename in ("dance_roles.csv", "dance.csv"):
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    (tmp_path / "fem").mkdir()
    archive = tmp_path / "fem/dance.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("400_none.f32", bytes(330 * 19 * 3 * 4))
    contents = bytearray(archive.read_bytes())
    name_length, extra_length = struct.unpack_from("<HH", contents, 26)
    contents[30 + name_length + extra_length] = 0b111
    archive.write_bytes(contents)
    monkeypatch.setattr(realism_cases, "HERE", tmp_path)
    with pytest.raises(ValueError, match=r"dance\.zip.*400_none_dance"):
        load_case("400_none_dance")
