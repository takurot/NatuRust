"""Generate or check the frozen V1 realism report without changing the legacy results."""

import argparse
import json
import math
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.realism_cases import (
    FRAME_RATE_GATE_RUNS,
    RATES_HZ,
    SOURCE_HZ,
    archived_cases,
    load_case,
    simulate_v1,
    synthetic_cases,
)
from validation.realism_metrics import compare_trajectories

BASELINE = Path(__file__).with_name("realism_baseline.json")
SCHEMA_VERSION = 1
MODEL_VERSION = "NatuPy V1 0.1.0"


def _metrics(case, candidate, reference):
    return compare_trajectories(
        case.scored_timestamps_s, candidate, reference, driver_mps2=case.drives[case.score_from:, :3],
        period_s=case.period_s, stop_s=case.stop_s,
    )


def _fem_report(simulator):
    rows = [{
        "id": case.id,
        "volume_ml": case.volume_ml,
        "condition": case.condition,
        "motion": case.motion,
        "split": case.split,
        "quality": case.quality,
        "exclusion_reason": case.exclusion_reason,
        "samples": len(case.reference_m),
        "sample_interval_s": case.dt_s,
        "score_start_s": float(case.timestamps_s[case.score_from]),
        "period_s": case.period_s,
        "side": "L",
        "provenance": case.provenance,
        "metrics": _metrics(case, simulator(case), case.reference_m),
    } for case in archived_cases()]
    primary = [row for row in rows if row["split"] == "unseen" and row["quality"] == "ok"]
    return {
        "status": "archived_comparison",
        "primary_case_ids": [row["id"] for row in primary],
        "primary_mean_rmse_m": sum(row["metrics"]["rmse_m"] for row in primary) / len(primary),
        "frame_rate_gate_case_ids": list(FRAME_RATE_GATE_RUNS),
        "frame_rate_gate_max_n3_y_relative_error": {"30_hz": 0.08, "60_hz": 0.03},
        "cases": rows,
    }


def _synthetic_report(simulator):
    reference = {name: simulate_v1(case) for name, case in synthetic_cases(SOURCE_HZ).items()}
    return {
        "status": "engineering_fixture",
        "reference_hz": SOURCE_HZ,
        "cases": [{
            "id": name,
            "sample_hz": rate,
            "samples": len(case.timestamps_s),
            "stop_s": case.stop_s,
            "period_s": case.period_s,
            "metrics": _metrics(case, simulator(case), reference[name][::SOURCE_HZ // rate]),
        } for rate in RATES_HZ for name, case in synthetic_cases(rate).items()],
    }


def build_report(simulator=simulate_v1, *, model_version=MODEL_VERSION, include_synthetic=True):
    """Evaluate a simulator returning the scored (frames, 19, 3) SI displacement array for each Case."""
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "coordinate_frame": "thorax: +X body left, +Y up, +Z forward",
        "units": {"displacement": "m", "time": "s", "phase": "rad"},
        "human": {"status": "unavailable"},
        "fem": _fem_report(simulator),
        "synthetic": _synthetic_report(simulator) if include_synthetic else None,
        "appearance": {"status": "separate", "viewer": "tools/mesh_viewer.py"},
        "performance": {"status": "separate", "collector": "validation/realism_perf.py"},
    }


def _round_floats(obj):
    if isinstance(obj, float):
        return float(f"{obj:.10g}")
    if isinstance(obj, dict):
        return {key: _round_floats(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(value) for value in obj]
    return obj


def _case_json(obj, depth=0):
    """Indent report metadata and write one trajectory summary per line."""
    def dump(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    if isinstance(obj, dict) and depth < 2:
        indent = "  " * (depth + 1)
        rows = [f"{indent}{dump(key)}: {_case_json(value, depth + 1)}" for key, value in obj.items()]
        return "{\n" + ",\n".join(rows) + "\n" + "  " * depth + "}"
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        indent = "  " * (depth + 1)
        return "[\n" + ",\n".join(indent + dump(value) for value in obj) + "\n" + "  " * depth + "]"
    return dump(obj)


def _difference(actual, expected, path="report"):
    if type(actual) is not type(expected):
        return path
    if isinstance(actual, float):
        return None if math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9) else path
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return path
        for key in actual:
            mismatch = _difference(actual[key], expected[key], f"{path}.{key}")
            if mismatch is not None:
                return mismatch
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            return path
        for index, (a, b) in enumerate(zip(actual, expected)):
            mismatch = _difference(a, b, f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
    elif actual != expected:
        return path
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASELINE)
    parser.add_argument("--check", action="store_true", help="compare with the existing report")
    args = parser.parse_args(argv)
    try:
        report = _round_floats(build_report())
        if args.check:
            expected = json.loads(args.output.read_text(encoding="utf-8"))
            mismatch = _difference(report, expected)
            if mismatch is not None:
                parser.exit(1, f"{args.output}: differs at {mismatch}\n")
            print(f"{args.output}: matches the frozen baseline")
        else:
            args.output.write_text(_case_json(report) + "\n", encoding="utf-8")
            print(f"{args.output}: wrote {len(report['fem']['cases'])} FEM comparisons")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
