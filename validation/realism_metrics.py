"""Metrics for aligned displacement trajectories in the thorax frame."""

import math

import numpy as np

from .validate import POINTS

DISPLACEMENT_FLOOR_M = 0.0001
DRIVER_FLOOR_MPS2 = 1e-6
SETTLING_FRACTION = 0.05
STOP_TAIL_S = 0.25


def _samples(data, shape, name):
    values = np.asarray(data, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite samples with shape {shape}, got {values.shape}")
    return values


def _harmonic_phase(design, values, floor):
    """Fit a constant and the declared first harmonic, separately for each signal."""
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    centered = values - values.mean(axis=0)
    energy = np.sum(centered * centered, axis=0)
    residual = design @ coefficients - values
    unexplained = np.sum(residual * residual, axis=0)
    amplitude = 2 * np.hypot(coefficients[1], coefficients[2])
    usable = (rank == 3) & (amplitude >= floor) & (energy > 0) & (unexplained <= 0.5 * energy)
    return np.arctan2(coefficients[2], coefficients[1]), usable


def _phase_lags(t, period, displacement, driver):
    shape = (len(POINTS), 3)
    if driver is None or period is None:
        return np.full(shape, np.nan)
    angle = 2 * np.pi * (t - t[0]) / period
    design = np.column_stack((np.ones_like(angle), np.sin(angle), np.cos(angle)))
    point_phase, point_valid = _harmonic_phase(design, displacement.reshape(len(t), -1), DISPLACEMENT_FLOOR_M)
    drive_phase, drive_valid = _harmonic_phase(design, driver, DRIVER_FLOOR_MPS2)
    lag = drive_phase - point_phase.reshape(shape)
    lag = (lag + np.pi) % (2 * np.pi) - np.pi
    # Use a single representation for half-cycle lag despite floating-point roundoff.
    lag[np.isclose(lag, np.pi, rtol=0, atol=1e-12)] = -np.pi
    return np.where(point_valid.reshape(shape) & drive_valid, lag, np.nan)


def _stop_metrics(t, displacement, stop):
    if stop is None:
        return [None] * len(POINTS)
    after = t >= stop
    times = t[after]
    norm = np.linalg.norm(displacement[after], axis=-1)
    out = []
    for magnitudes in norm.T:
        peak = float(magnitudes.max())
        threshold = max(DISPLACEMENT_FLOOR_M, SETTLING_FRACTION * peak)
        outside = np.flatnonzero(magnitudes > threshold)
        index = outside[-1] + 1 if len(outside) else 0
        settled = index < len(times) and times[-1] - times[index] >= STOP_TAIL_S
        tail = magnitudes[times >= times[-1] - STOP_TAIL_S]
        out.append({
            "settling_s": float(times[index] - stop) if settled else None,
            "peak_m": peak,
            "residual_ratio": float(_rms(tail) / peak)
            if peak >= DISPLACEMENT_FLOOR_M and times[-1] - stop >= STOP_TAIL_S else None,
        })
    return out


def _rms(values, axis=None):
    return np.sqrt(np.mean(values * values, axis=axis))


def _optional(values):
    return [float(x) if math.isfinite(x) else None for x in values]


def _trajectory_stats(t, values, velocity, acceleration, driver, period, stop):
    ranges = np.ptp(values, axis=0)
    maxima = values.max(axis=0)
    first_max = np.argmax(values >= maxima - 1e-12, axis=0)
    peaks = np.where(ranges >= DISPLACEMENT_FLOOR_M, t[first_max], np.nan)
    phases = _phase_lags(t, period, values, driver)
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
        if t[-1] - t[0] + np.median(np.diff(t)) < period_s - 1e-12:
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
    c_range, c_stats = _trajectory_stats(t, candidate, dc, ac, driver, period, stop)
    r_range, r_stats = _trajectory_stats(t, reference, dr, ar, driver, period, stop)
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
