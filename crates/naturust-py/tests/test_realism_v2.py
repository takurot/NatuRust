import json

import numpy as np
import pytest

from validation.realism_cases import synthetic_cases
from validation.realism_v2 import assess_case, compare_gate, coefficient_audit


def test_gate_requires_population_eligibility_and_reports_per_case_failures():
    baseline = {"favored": 2.0, "regression": 1.0}
    candidate = {"favored": 0.5, "regression": 1.2}
    gate = compare_gate(baseline, candidate, independent=False, phase_failures=[])
    assert gate["mean_relative_change"] == pytest.approx((1.7 / 3.0) - 1)
    assert gate["case_rmse_failures"] == ["regression"]
    assert not gate["passes"]

    gain = compare_gate({"a": 1.0}, {"a": 0.7}, independent=False, phase_failures=[])
    assert gain["meets_numeric_gate"] and not gain["passes"]
    phase_gate = compare_gate({"a": 1.0}, {"a": 0.7}, independent=True, phase_failures=["a"])
    assert not phase_gate["passes"]
    good = compare_gate({"a": 1.0}, {"a": 0.7}, independent=True, phase_failures=[])
    assert good["passes"]


@pytest.mark.parametrize(("baseline", "candidate"), [(1.0, 0.8), (0.7, 0.56)])
def test_gate_accepts_exact_mean_improvement_and_regression_limits(baseline, candidate):
    gate = compare_gate({"a": baseline}, {"a": candidate}, independent=True, phase_failures=[])
    assert gate["passes"]
    archive = compare_gate({"a": baseline}, {"a": candidate}, independent=False, phase_failures=[])
    assert archive["meets_numeric_gate"] and not archive["passes"]

    gate = compare_gate({"a": 2.0, "b": 1.0}, {"a": 1.0, "b": 1.1},
                        independent=True, phase_failures=[])
    assert gate["passes"]


def test_case_scores_three_dimensional_errors_and_equal_phase():
    case = synthetic_cases(60)["sine"]
    time = case.scored_timestamps_s
    reference = np.zeros((len(time), 19, 3))
    reference[:, :, 1] = (0.001 * np.sin(4 * np.pi * time))[:, None]
    moved = reference + np.array([0.003, 0.004, 0.0])
    score = assess_case(case, moved, reference)
    assert score["rmse_3d_m"] == pytest.approx(0.005)
    assert score["axis_rmse_m"] == pytest.approx([0.003, 0.004, 0.0])
    assert score["phase_error_cycles_max"] == pytest.approx(0.0, abs=1e-12)
    assert score["points"]["N3"]["candidate"]["peak_to_peak_m"][1] == pytest.approx(0.002, rel=0.01)
    json.dumps(score, allow_nan=False)
    assert score["phase_axes_measured"] == score["phase_reference_axes"] == 19
    flat = assess_case(case, np.zeros_like(reference), reference)
    assert flat["phase_error_cycles_max"] is None
    assert flat["phase_axes_measured"] == 0
    assert flat["phase_reference_axes"] == 19


def test_coefficient_audit_covers_all_legacy_dynamics():
    info = coefficient_audit()
    assert info["cases"] == 36
    assert info["minimum_rest_stiffness_eigenvalue"] > 0
    assert info["minimum_damping_eigenvalue"] >= 0
    assert info["minimum_strap_damping"] >= 0
