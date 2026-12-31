"""Leave-one-volume-out diagnostics and reproducible profile playback measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

import naturust
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.realism_cases import archived_cases, synthetic_cases
from validation.realism_metrics import compare_trajectories


def trace(case, volume_ml):
    model = naturust.SwayModel(volume_ml, case.condition, adult=True)
    return model.run(case.dt_s, case.drives, case.arms)[case.score_from:]


def eval_archive():
    """Evaluate a held-out table volume by skipping that endpoint, with no refitting."""
    volumes = naturust.VOLUMES_ML
    rows, excluded = [], []
    for case in archived_cases():
        i = volumes.index(case.volume_ml)
        if case.quality != "ok" or not 0 < i < len(volumes) - 1:
            excluded.append({
                "case_id": case.id, "split": case.split, "quality": case.quality,
                "reason": case.exclusion_reason or "edge volume has no interior brackets",
            })
            continue
        lower, upper = volumes[i - 1], volumes[i + 1]
        fraction = (case.volume_ml - lower) / (upper - lower)
        lo, hi = trace(case, lower), trace(case, upper)

        def score(positions):
            return compare_trajectories(
                case.scored_timestamps_s, positions, case.reference_m,
                driver_mps2=case.drives[case.score_from:, :3],
                period_s=case.period_s, stop_s=case.stop_s,
            )

        matched = score(trace(case, case.volume_ml))
        interpolated = score(lo + (hi - lo) * fraction)
        rows.append({
            "case_id": case.id, "split": case.split, "quality": case.quality,
            "motion": case.motion, "volume_ml": case.volume_ml,
            "endpoints_ml": [lower, upper], "fraction": fraction,
            "archive_provenance": case.provenance,
            "matched_v1": matched, "left_out_volume": interpolated,
        })
    by_split = {}
    for split in ("fitted", "development", "unseen"):
        group = [row for row in rows if row["split"] == split]
        if group:
            by_split[split] = {
                "cases": len(group),
                "matched_v1_mean_case_rmse_m": statistics.mean(r["matched_v1"]["rmse_m"] for r in group),
                "left_out_volume_mean_case_rmse_m": statistics.mean(r["left_out_volume"]["rmse_m"] for r in group),
            }
    return {
        "reference": "historical_fem_archive",
        "independent_specimen_data": "unavailable",
        "by_split": by_split,
        "cases": rows,
        "excluded": excluded,
    }


def participants(people, times):
    """Assign deterministic, independent side configurations and arm tracks."""
    volumes = naturust.VOLUMES_ML
    for i in range(people):
        for side, index, fraction, phase in (
            ("L", i % (len(volumes) - 1), 0.25, i / 11),
            ("R", (3 * i + 2) % (len(volumes) - 1), 0.65, i / 13 + 0.6),
        ):
            lo, hi = volumes[index:index + 2]
            condition = naturust.CONDITIONS[(i + (side == "R")) % len(naturust.CONDITIONS)]
            arms = 0.65 * np.sin(2 * np.pi * times + phase)
            if side == "R":
                arms = -arms
            yield lo, lo + (hi - lo) * fraction, condition, side, arms


def run_playback(people, samples):
    source = synthetic_cases(60)["multi_axis"]
    times, drives = source.timestamps_s, source.drives
    configs = list(participants(people, times))
    models = {
        "v1_endpoint": [
            naturust.SwayModel(endpoint, condition, adult=True, side=side)
            for endpoint, _, condition, side, _ in configs
        ],
        "profile_interpolation": [
            naturust.ProfileModel(naturust.BodyProfile(volume, condition, side=side), adult=True)
            for _, volume, condition, side, _ in configs
        ],
    }
    expected = (len(drives), len(naturust.POINTS), 3)
    timings = {name: [] for name in models}
    replay = {}
    for sample in range(samples + 1):
        names = tuple(models)
        if sample % 2:
            names = names[::-1]
        for name in names:
            for model in models[name]:
                model.reset()
            start = perf_counter_ns()
            rows = [model.run(source.dt_s, drives, config[-1]) for model, config in zip(models[name], configs)]
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            digest = hashlib.sha256()
            for row in rows:
                if row.shape != expected or not np.isfinite(row).all():
                    raise ValueError(f"{name} returned an invalid displacement")
                digest.update(row.astype("<f8", copy=False).tobytes())
            result = digest.hexdigest()
            if sample == 0:
                replay[name] = result
            elif replay[name] != result:
                raise ValueError(f"{name} replay changed after reset")
            else:
                timings[name].append(elapsed_ms)
    if len(set(replay.values())) != len(replay):
        raise ValueError("the two playback variants returned identical motion")
    return {
        "people": people,
        "sides": len(configs),
        "frames_per_side": len(drives),
        "samples": samples,
        "motion": "synthetic_multi_axis",
        "side_inputs": "deterministic_independent_profiles_and_arm_tracks",
        "wall_ms_per_playback": {
            name: {"median": statistics.median(values), "min": min(values), "max": max(values)}
            for name, values in timings.items()
        },
        "finite_deterministic_replay_sha256": replay,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--people", type=int, default=1)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.people <= 100:
        parser.error("--people must be in 1 through 100")
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = {
        "engine_version": naturust.__version__,
        "profile_version": naturust.BodyProfile(400, "none").version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "archive": eval_archive(),
        "playback": run_playback(args.people, args.samples),
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
