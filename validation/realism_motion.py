"""Measure R2 sampling and integration. Requires the NatuRust wheel with NumPy."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import naturust

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from validation.realism_cases import FRAME_RATE_GATE_RUNS, RATES_HZ, SOURCE_HZ, load_archived_drive

N3 = naturust.POINTS.index("N3")
FREQUENCY_HZ = 2
CUTOFF_HZ = 8
IDENTITY = np.eye(3)
PERIOD_S = 2 / 3
ARCHIVED_RUN_FRAMES = 111


def periodic_sample(ts, frames, target, period_s):
    return np.column_stack([np.interp(target, ts, col, period=period_s) for col in frames.T])


def lap(volume, condition, frames, fps):
    n = len(frames)
    blend = np.minimum(2 * np.arange(4 * n) / n, 1)[:, None]
    blend = blend**2 * (3 - 2 * blend)
    rest = np.r_[naturust.AT_REST, 0]
    inputs = rest + blend * (np.tile(frames, (4, 1)) - rest)
    model = naturust.SwayModel(volume, condition, adult=True)
    return model.run(1 / fps, inputs[:, :9], inputs[:, 9])[-n:, N3, 1]


def phase_lag_ms(signal, time_s, reference, reference_s, frequency_hz):
    def fundamental(y, t):
        return np.mean(y * np.exp(-2j * np.pi * frequency_hz * t))

    response, source = fundamental(signal, time_s), fundamental(reference, reference_s)
    if min(abs(response), abs(source)) < 1e-9:
        return None
    return float(-np.angle(response / source) / (2 * np.pi * frequency_hz) * 1000)


def archived_run():
    raw, _ = load_archived_drive("run_unseen", ARCHIVED_RUN_FRAMES, PERIOD_S / ARCHIVED_RUN_FRAMES)
    ts, drive_and_arm = raw[:, 0], raw[:, 1:]
    native_hz = len(raw) / PERIOD_S
    source_t = np.arange(round(PERIOD_S * SOURCE_HZ)) / SOURCE_HZ
    source = periodic_sample(ts, drive_and_arm, source_t, PERIOD_S)
    results = {}
    for case in sorted(FRAME_RATE_GATE_RUNS):
        volume, condition, motion, role = case.split("_")
        if (motion, role) != ("run", "unseen"):
            raise ValueError(f"unexpected R1 run case {case}")
        volume = float(volume)
        native = lap(volume, condition, drive_and_arm, native_hz)
        reference = lap(volume, condition, source, SOURCE_HZ)
        if np.ptp(reference) < 0.001:
            raise ValueError(f"insufficient reference amplitude for {case}")
        rows = {}
        for fps in RATES_HZ:
            target_t = np.arange(round(PERIOD_S * fps)) / fps
            sampled = periodic_sample(source_t, source, target_t, PERIOD_S)
            response = lap(volume, condition, sampled, fps)
            relative = float(np.ptp(response) / np.ptp(reference) - 1)
            limit = {30: 0.08, 60: 0.03}.get(fps)
            rows[str(fps)] = {
                "amplitude_difference_percent": 100 * relative,
                "phase_lag_ms": phase_lag_ms(response, target_t, reference, source_t, 1 / PERIOD_S),
                "passes_amplitude_target": abs(relative) <= limit if limit is not None else None,
            }
        results[case] = {
            "native_hz": native_hz,
            "native_range_m": float(np.ptp(native)),
            "upsampled_reference_range_m": float(np.ptp(reference)),
            "rates": rows,
        }
    return results


def synthetic_poses(noise_m):
    ts = np.arange(4 * SOURCE_HZ) / SOURCE_HZ
    movement = 0.01 * np.sin(2 * np.pi * FREQUENCY_HZ * ts) + noise_m * np.sin(2 * np.pi * 70 * ts)
    pos = np.column_stack([movement, np.zeros(len(ts)), np.zeros(len(ts))])
    return ts, pos, np.repeat(IDENTITY[None, :, :], len(ts), axis=0)


def synthetic_response():
    ts, pos, rotations = synthetic_poses(0.0005)
    results = {}
    for fps in (*RATES_HZ, SOURCE_HZ):
        stride = SOURCE_HZ // fps
        legacy = np.asarray(naturust.drive_from_poses(pos[::stride], rotations[::stride], fps, loop=True))[:, 0]
        time_s, offline = naturust.drive_from_timed_poses(
            ts, pos, rotations, fps, loop_period_s=4, cutoff_hz=CUTOFF_HZ
        )
        time_s = np.asarray(time_s)
        np.testing.assert_allclose(time_s, ts[::stride], rtol=0, atol=1e-12)
        offline = np.asarray(offline)[:, 0]
        stream = naturust.CausalDriveFilter(cutoff_hz=CUTOFF_HZ)
        causal_frames = [sample for t, p, r in zip(ts[::stride], pos[::stride], rotations[::stride])
                         if (sample := stream.push(t, p, r)) is not None]
        causal = np.asarray([d[0] for _, d in causal_frames])
        np.testing.assert_allclose([t for t, _ in causal_frames], time_s[2:], rtol=0, atol=1e-12)
        trim = slice(fps, None)
        t = time_s[trim]
        target = 0.01 * (2 * np.pi * FREQUENCY_HZ) ** 2 * np.sin(2 * np.pi * FREQUENCY_HZ * t)
        results[str(fps)] = {}
        for name, row in (("legacy", legacy[trim]), ("offline", offline[trim]), ("causal", causal[fps - 2:])):
            np.testing.assert_equal(row.shape, target.shape)
            results[str(fps)][name] = {
                "force_range_mps2": float(np.ptp(row)),
                "rmse_mps2": float(np.sqrt(np.mean((row - target)**2))),
                "phase_lag_ms": phase_lag_ms(row, t, target, t, FREQUENCY_HZ),
            }
    return results


def integration_response():
    reference_hz = 960
    t = np.arange(2 * reference_hz + 1) / reference_hz
    base = np.repeat(np.asarray(naturust.AT_REST)[None, :], len(t), axis=0)
    cases = {}
    for motion in ("static", "constant_acceleration", "constant_rotation", "periodic"):
        drives = base.copy()
        if motion == "constant_acceleration":
            drives[:, 0] = -2.0
        elif motion == "constant_rotation":
            drives[:, 4] = 2.0
        elif motion == "periodic":
            drives[:, 1] += 3 * np.sin(2 * np.pi * FREQUENCY_HZ * t)

        def integrate(dt, rows):
            model = naturust.SwayModel(400, "none", adult=True)
            return model.run(dt, rows)

        reference = integrate(1 / reference_hz, drives)
        cases[motion] = {}
        for fps in (*RATES_HZ, SOURCE_HZ, 480):
            stride = reference_hz // fps
            samples = drives[::stride]
            current = integrate(1 / fps, samples)
            augmented = np.empty((2 * len(samples) - 1, 9))
            augmented[::2] = samples
            augmented[1::2] = 0.5 * (samples[:-1] + samples[1:])
            proposed = integrate(0.5 / fps, augmented)[::2]
            want = reference[::stride]
            cases[motion][str(fps)] = {
                name: float(np.max(np.linalg.norm(got - want, axis=2)))
                for name, got in (("existing_max_point_error_m", current), ("midpoint_max_point_error_m", proposed))
            }
    return cases


def local_rustc_version():
    try:
        return subprocess.check_output(["rustc", "--version"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def timing(samples):
    ts, pos, rotations = synthetic_poses(0.0)

    def offline():
        return naturust.drive_from_timed_poses(ts, pos, rotations, 60, loop_period_s=4, cutoff_hz=CUTOFF_HZ)[1]

    def causal():
        stream = naturust.CausalDriveFilter(cutoff_hz=CUTOFF_HZ)
        return [row for t, p, r in zip(ts, pos, rotations) if (row := stream.push(t, p, r)) is not None]

    def legacy():
        return naturust.drive_from_poses(pos[::4], rotations[::4], 60, loop=True)

    functions = {"legacy_240_rows": (legacy, 240), "offline_960_to_240_rows": (offline, 240),
                 "causal_960_pose_calls": (causal, 958)}
    measurements = {name: [] for name in functions}
    for trial in range(samples + 1):
        for name, (method, count) in functions.items():
            start = perf_counter_ns()
            output = method()
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if len(output) != count:
                raise ValueError(f"unexpected output length for {name}")
            del output
            if trial > 0:
                measurements[name].append(elapsed_ms)
    return {
        "samples": samples,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "local_rustc": local_rustc_version(),
        "milliseconds": {
            name: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
                   "min": min(values), "max": max(values)}
            for name, values in measurements.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = {
        "archived_drive_replay": archived_run(),
        "synthetic_noisy_pose_response": synthetic_response(),
        "synthetic_integrator_convergence": integration_response(),
        "timing": timing(args.samples),
    }
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
