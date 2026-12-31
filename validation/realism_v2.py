"""Run fixed V2 engineering ablations against the V1 FEM archive and synthetic fixtures."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools.pack_coefficients import DATA, OUTPUT, pack, VOLUMES_ML, CONDITIONS
from validation.realism_cases import archived_cases, synthetic_cases
from validation.realism_metrics import compare_trajectories

TRIALS = (
    ("v1", {}),
    ("no_history", {}),
    ("maxwell", {"relaxation_seconds": 0.04, "stiffness_fraction": 0.25}),
)
SPLIT_ROLES = {"train": "fitted", "validation": "development", "test": "unseen"}


def coefficient_audit():
    binary = OUTPUT.read_bytes()
    if pack(DATA) != binary:
        raise ValueError("The V1 binary does not match its JSON sources.")
    minimum_stiffness = math.inf
    minimum_damping = math.inf
    minimum_strap_damping = math.inf
    for volume in VOLUMES_ML:
        for condition in CONDITIONS:
            filename = DATA / f"{volume:g}_{condition}.json"
            dynamics = json.loads(filename.read_text(encoding="utf-8"))["dynamics"]
            stiffness = np.asarray(dynamics["stiffness"], dtype=float)
            damping = np.asarray(dynamics["damping"], dtype=float)
            for name, matrix in (("stiffness", stiffness), ("damping", damping)):
                if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{filename.name} has asymmetric {name}.")
            for strap in dynamics["straps"]:
                stretch = -strap["slack"]
                slope = (1 + stretch / math.hypot(stretch, dynamics["corner"])) / 2
                stiffness += slope * np.outer(strap["direction"], strap["direction"])
                minimum_strap_damping = min(minimum_strap_damping, strap["damping"])
            minimum_stiffness = min(minimum_stiffness, float(np.linalg.eigvalsh(stiffness).min()))
            minimum_damping = min(minimum_damping, float(np.linalg.eigvalsh(damping).min()))
    if minimum_stiffness <= 0 or minimum_damping < 0 or minimum_strap_damping < 0:
        raise ValueError("The V1 coefficients fail the stiffness or damping checks.")
    return {
        "source": str(OUTPUT.relative_to(ROOT)),
        "sha256": hashlib.sha256(binary).hexdigest(),
        "cases": len(VOLUMES_ML) * len(CONDITIONS),
        "minimum_rest_stiffness_eigenvalue": minimum_stiffness,
        "minimum_damping_eigenvalue": minimum_damping,
        "minimum_strap_damping": minimum_strap_damping,
    }


def assess_case(case, candidate, reference):
    """Report the R1 point metrics and summarize errors in metres and motion cycles."""
    metrics = compare_trajectories(
        case.scored_timestamps_s, candidate, reference, driver_mps2=case.drives[case.score_from:, :3],
        period_s=case.period_s, stop_s=case.stop_s,
    )
    phase_error = []
    phase_reference_axes = 0
    for point in metrics["points"].values():
        for c, r, frequency in zip(point["candidate"]["phase_lag_rad"], point["reference"]["phase_lag_rad"],
                                   metrics["phase_driver_hz"]):
            if r is None or frequency is None:
                continue
            phase_reference_axes += 1
            if c is not None:
                cycles = abs(math.remainder(c - r, math.tau)) / (math.tau * frequency * case.period_s)
                phase_error.append(cycles)
    error = np.asarray(candidate) - np.asarray(reference)
    return {
        "rmse_3d_m": float(np.sqrt(np.mean(np.sum(error ** 2, axis=-1)))),
        "axis_rmse_m": np.sqrt(np.mean(error ** 2, axis=(0, 1))).tolist(),
        "phase_error_cycles_max": max(phase_error, default=None),
        "phase_axes_measured": len(phase_error),
        "phase_reference_axes": phase_reference_axes,
        "phase_driver_hz": metrics["phase_driver_hz"],
        "points": metrics["points"],
    }


def compare_gate(baseline, candidate, *, independent, phase_failures):
    """Apply the archive gate without certifying shared-geometry archive data as independent."""
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Gate operands must have identical, nonempty case IDs.")
    baseline_total = math.fsum(baseline.values())
    if baseline_total <= 0:
        raise ValueError("The baseline mean error must be positive.")
    ratio = math.fsum(candidate.values()) / baseline_total
    regressions = [key for key in baseline if candidate[key] > 1.10 * baseline[key]]
    cutoff = 0.80
    meets_mean = ratio <= cutoff + 2 * math.ulp(cutoff)
    numeric = meets_mean and not regressions and not phase_failures
    return {
        "mean_relative_change": ratio - 1,
        "case_rmse_failures": regressions,
        "case_phase_failures": phase_failures,
        "meets_numeric_gate": numeric,
        "independent": independent,
        "passes": numeric and independent,
    }


def simulate_case(case, model_factory, residual, options):
    model = model_factory(case.volume_ml, case.condition, adult=True, residual=residual, **options)
    output = model.run(case.dt_s, case.drives, case.arms)[case.score_from:]
    return output


def score_split(model_factory, split):
    from validation.datasets import archived_split_cases

    rows = {residual: {} for residual, _ in TRIALS}
    for case in archived_split_cases(split):
        for residual, options in TRIALS:
            points = simulate_case(case, model_factory, residual, options)
            rows[residual][case.id] = {
                "source_sha256": case.provenance,
                **assess_case(case, points, case.reference_m),
            }
    baseline = {key: info["rmse_3d_m"] for key, info in rows["v1"].items()}
    gates = {}
    for residual, candidates in rows.items():
        if residual == "v1":
            continue
        gates[residual] = compare_gate(baseline, {key: info["rmse_3d_m"] for key, info in candidates.items()},
                                       independent=False, phase_failures=[
            key for key, info in candidates.items()
            if info["phase_error_cycles_max"] is not None and info["phase_error_cycles_max"] > 0.10
        ])
    return {
        "split": split,
        "excluded_quality_cases": {
            case.id: case.exclusion_reason for case in archived_cases()
            if case.split == SPLIT_ROLES[split] and case.quality != "ok"
        },
        "independence_limit": "The historical FEM archive uses shared underlying adult geometry.",
        "archive_3d_rmse_m_mean": {
            residual: sum(info["rmse_3d_m"] for info in cases.values()) / len(cases)
            for residual, cases in rows.items()
        },
        "gates": gates,
        "cases": rows,
    }


def score_synthetic(model_factory):
    rows = {}
    for residual, options in TRIALS:
        refs = {
            name: simulate_case(case, model_factory, residual, options)
            for name, case in synthetic_cases(240).items()
        }
        rows[residual] = {}
        for rate in (30, 60, 120):
            rows[residual][rate] = {
                name: assess_case(case, simulate_case(case, model_factory, residual, options),
                                  refs[name][::240 // rate])
                for name, case in synthetic_cases(rate).items()
            }
    return {"reference_hz": 240, "status": "engineering_only", "cases": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=[*SPLIT_ROLES, "synthetic"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        from naturust import BiomechanicsV2

        audit = coefficient_audit()
        data = score_synthetic(BiomechanicsV2) if args.split == "synthetic" else score_split(BiomechanicsV2, args.split)
        report = {
            "schema_version": 1,
            "coefficient_audit": audit,
            "fixed_trial_parameters": dict(TRIALS),
            "result": data,
        }
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
