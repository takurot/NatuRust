"""Metrics for aligned displacement trajectories in the thorax frame."""

import math

import numpy as np

from .validate import POINTS

DISPLACEMENT_FLOOR_M = 0.0001
DRIVER_FLOOR_MPS2 = 1e-6
PHASE_HARMONICS = 4
PHASE_MIN_EXPLAINED = 0.5
PHASE_EXPLAINED_TOLERANCE = 1e-12
SETTLING_FRACTION = 0.05
STOP_TAIL_S = 0.25
TIME_TOLERANCE_S = 1e-12


def _samples(data, shape, name):
    values = np.asarray(data, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite samples with shape {shape}, got {values.shape}")
    return values


def _harmonic_phase(design, values, floor):
    """Fit a constant and one harmonic, separately for each signal."""
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    centered = values - values.mean(axis=0)
    energy = np.sum(centered * centered, axis=0)
    residual = design @ coefficients - values
    unexplained = np.sum(residual * residual, axis=0)
    amplitude = 2 * np.hypot(coefficients[1], coefficients[2])
    usable = (rank == 3) & (amplitude >= floor) & (energy > 0)
    residual_fraction = np.full_like(energy, np.inf)
    np.divide(unexplained, energy, out=residual_fraction, where=usable)
    return np.arctan2(coefficients[2], coefficients[1]), 1 - residual_fraction


def _phase_bases(t, period, driver):
    bases = [None] * 3
    if driver is None or period is None:
        return bases
    best = np.full(3, -np.inf)
    nyquist = 0.5 / np.diff(t).max()
    for harmonic in range(1, PHASE_HARMONICS + 1):
        frequency = harmonic / period
        if frequency >= nyquist:
            continue
        angle = 2 * np.pi * (t - t[0]) * frequency
        design = np.column_stack((np.ones_like(angle), np.sin(angle), np.cos(angle)))
        phase, explained = _harmonic_phase(design, driver, DRIVER_FLOOR_MPS2)
        eligible = explained >= PHASE_MIN_EXPLAINED - PHASE_EXPLAINED_TOLERANCE
        improved = explained > best + PHASE_EXPLAINED_TOLERANCE
        for axis in np.flatnonzero(eligible & improved):
            bases[axis] = (frequency, design, phase[axis])
            best[axis] = explained[axis]
    return bases


def _phase_lags(displacement, bases):
    phases = np.full((len(POINTS), 3), np.nan)
    for axis, basis in enumerate(bases):
        if basis is None:
            continue
        _, design, drive_phase = basis
        point_phase, explained = _harmonic_phase(design, displacement[:, :, axis], DISPLACEMENT_FLOOR_M)
        lag = (drive_phase - point_phase + np.pi) % (2 * np.pi) - np.pi
        # Keep one representation for half-cycle lag despite floating-point roundoff.
        lag[np.isclose(lag, np.pi, rtol=0, atol=1e-12)] = -np.pi
        eligible = explained >= PHASE_MIN_EXPLAINED - PHASE_EXPLAINED_TOLERANCE
        phases[:, axis] = np.where(eligible, lag, np.nan)
    return phases


def _stop_metrics(t, displacement, stop):
    if stop is None:
        return [None] * len(POINTS)
    after = t >= stop
    times = t[after] - stop
    tail_start = times[-1] - STOP_TAIL_S
    in_tail = times >= tail_start - TIME_TOLERANCE_S
    norm = np.linalg.norm(displacement[after], axis=-1)
    out = []
    for magnitudes in norm.T:
        peak = float(magnitudes.max())
        threshold = max(DISPLACEMENT_FLOOR_M, SETTLING_FRACTION * peak)
        outside = np.flatnonzero(magnitudes > threshold)
        index = outside[-1] + 1 if len(outside) else 0
        settled = index < len(times) and times[index] <= tail_start + TIME_TOLERANCE_S
        out.append({
            "settling_s": float(times[index]) if settled else None,
            "peak_m": peak,
            "residual_ratio": float(_rms(magnitudes[in_tail]) / peak)
            if peak >= DISPLACEMENT_FLOOR_M and tail_start >= -TIME_TOLERANCE_S else None,
        })
    return out


def _rms(values, axis=None):
    return np.sqrt(np.mean(values * values, axis=axis))


def _optional(values):
    return [float(x) if math.isfinite(x) else None for x in values]


def _trajectory_stats(t, values, velocity, acceleration, phase_bases, stop):
    ranges = np.ptp(values, axis=0)
    maxima = values.max(axis=0)
    first_max = np.argmax(values >= maxima - 1e-12, axis=0)
    peaks = np.where(ranges >= DISPLACEMENT_FLOOR_M, t[first_max] - t[0], np.nan)
    phases = _phase_lags(values, phase_bases)
    speed = np.max(np.abs(velocity), axis=0)
    accel = np.max(np.abs(acceleration), axis=0)
    decay = _stop_metrics(t, values, stop)
    return ranges, [
        {
            "peak_to_peak_m": width.tolist(),
            "peak_time_s": _optional(peak),
            "phase_lag_rad": _optional(phase),
            "peak_abs_velocity_mps": v.tolist(),
            "peak_abs_acceleration_mps2": a.tolist(),
            "stop": stop_stats,
        }
        for width, peak, phase, v, a, stop_stats in zip(ranges, peaks, phases, speed, accel, decay)
    ]


def compare_trajectories(timestamps_s, candidate_m, reference_m, *, driver_mps2=None, period_s=None, stop_s=None):
    """Compare two aligned (frames, 19, 3) SI arrays and return JSON-safe point metrics."""
    t = np.asarray(timestamps_s, dtype=float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("timestamps_s: need at least three finite, strictly increasing times")
    shape = (len(t), len(POINTS), 3)
    candidate = _samples(candidate_m, shape, "candidate_m")
    reference = _samples(reference_m, shape, "reference_m")
    driver = None if driver_mps2 is None else _samples(driver_mps2, (len(t), 3), "driver_mps2")
    if period_s is not None:
        if not math.isfinite(period_s) or period_s <= 0:
            raise ValueError("period_s must be positive and finite")
        period_s = float(period_s)
        if t[-1] - t[0] + np.median(np.diff(t)) < period_s - TIME_TOLERANCE_S:
            period_s = None
    if stop_s is not None and not t[0] <= stop_s <= t[-1]:
        raise ValueError("stop_s must be within the sampled interval")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _compare(t, candidate, reference, driver, period_s, stop_s)
        except FloatingPointError as exc:
            raise ValueError("timestamps or samples exceed the metric's numerical range") from exc


def _compare(t, candidate, reference, driver, period, stop):
    dc, dr = (np.gradient(values, t, axis=0, edge_order=2) for values in (candidate, reference))
    ac, ar = (np.gradient(values, t, axis=0, edge_order=2) for values in (dc, dr))
    phase_bases = _phase_bases(t, period, driver)
    c_range, c_stats = _trajectory_stats(t, candidate, dc, ac, phase_bases, stop)
    r_range, r_stats = _trajectory_stats(t, reference, dr, ar, phase_bases, stop)
    relative = np.full_like(c_range, np.nan)
    if period is not None:
        substantial = (c_range >= DISPLACEMENT_FLOOR_M) & (r_range >= DISPLACEMENT_FLOOR_M)
        np.divide(abs(c_range - r_range), r_range, out=relative, where=substantial)
    error = candidate - reference
    axis_rmse = _rms(error, axis=0)
    vector_rmse = np.linalg.norm(axis_rmse, axis=-1)
    velocity_rmse = _rms(dc - dr, axis=0)
    acceleration_rmse = _rms(ac - ar, axis=0)
    return {
        "rmse_m": float(_rms(error)),
        "phase_driver_hz": [basis[0] if basis is not None else None for basis in phase_bases],
        "points": {
            point: {
                "axis_rmse_m": axis_rmse[i].tolist(),
                "vector_rmse_m": float(vector_rmse[i]),
                "axis_velocity_rmse_mps": velocity_rmse[i].tolist(),
                "axis_acceleration_rmse_mps2": acceleration_rmse[i].tolist(),
                "relative_peak_to_peak_error": _optional(relative[i]),
                "candidate": c_stats[i],
                "reference": r_stats[i],
            }
            for i, point in enumerate(POINTS)
        },
    }
