"""Archived FEM inputs and synthetic drives for the realism evaluator."""

import csv
import hashlib
import io
import zipfile
import zlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .validate import AT_REST, CONDITIONS, DOUBTFUL, HERE, LAPS, PERIOD, POINTS, SwayModel
from natupy import VOLUMES_ML

DRIVE_HEADER = ["t", "fx", "fy", "fz", "wx", "wy", "wz", "ax", "ay", "az", "p"]
POINT_HEADER = [f"{point}_{axis}_mm" for point in POINTS for axis in "xyz"]
FRAME_RATE_GATE_RUNS = (
    "400_none_run_unseen",
    "400_bra_run_unseen",
    "400_bikini_run_unseen",
    "743.54_bra_run_unseen",
)
DOUBTFUL_REASON = "Archived FEM flag: crushed elements or cloth self-intersection."
SOURCE_HZ = 240
RATES_HZ = (30, 60, 120)


@dataclass(frozen=True)
class Case:
    id: str
    volume_ml: float
    condition: str
    motion: str
    split: str
    quality: Optional[str]
    exclusion_reason: Optional[str]
    timestamps_s: np.ndarray
    drives: np.ndarray
    arms: np.ndarray
    dt_s: float
    score_from: int = 0
    reference_m: Optional[np.ndarray] = None
    period_s: Optional[float] = None
    stop_s: Optional[float] = None
    provenance: Optional[Dict[str, str]] = None

    @property
    def scored_timestamps_s(self):
        timestamps = self.timestamps_s[self.score_from:]
        return timestamps - timestamps[0]


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _read_csv(path, header, rows):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    records = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    if (not records or records[0] != header or len(records) != rows + 1
            or any(len(row) != len(header) for row in records[1:])):
        raise ValueError(f"{path}: expected {rows} rows with columns {header}")
    try:
        values = np.asarray(records[1:], dtype=float)
    except ValueError as exc:
        raise ValueError(f"{path}: expected numeric records") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite record")
    return values, _digest(data)


def load_archived_drive(motion, frames, dt):
    """Load a drive with its expected row count, sampling interval and CSV digest."""
    path = HERE / f"{motion}.csv"
    inputs, digest = _read_csv(path, DRIVE_HEADER, frames)
    expected = np.arange(frames) * dt
    if not np.allclose(inputs[:, 0], expected, rtol=0, atol=1e-12):
        raise ValueError(f"{path}: timestamps do not match the archived frame grid")
    if (abs(inputs[:, -1]) > 1.00001).any():
        raise ValueError(f"{path}: arm swing out of range")
    return inputs, digest


def _running_case(case_id, volume, condition, motion, split):
    period = PERIOD[motion]
    frames = {"run_fitted": 123, "run_unseen": 111}[motion]
    dt = period / frames
    inputs, drive_hash = load_archived_drive(motion, frames, dt)
    fem, fem_hash = _read_csv(HERE / "fem" / f"{case_id}.csv", POINT_HEADER, frames)
    steps = np.arange(LAPS * frames)
    u = np.minimum(1, 2 * steps / frames)
    blend = (u * u * (3 - 2 * u))[:, None]
    rest = np.array([*AT_REST, 0])
    drive = rest + blend * (inputs[steps % frames, 1:] - rest)
    quality = "doubtful" if (volume, condition, motion) in DOUBTFUL else "ok"
    return Case(
        case_id, volume, condition, "run", split, quality,
        DOUBTFUL_REASON if quality == "doubtful" else None,
        steps * dt, drive[:, :9], drive[:, 9], dt,
        score_from=(LAPS - 1) * frames,
        reference_m=fem.reshape(frames, len(POINTS), 3) / 1000,
        period_s=period,
        provenance={"drive_sha256": drive_hash, "fem_sha256": fem_hash},
    )


def _dance_roles():
    roles = {}
    with (HERE / "dance_roles.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            case_id = f"{row['volume_ml']}_{row['condition']}_dance"
            if case_id in roles:
                raise ValueError(f"dance_roles.csv: duplicate case {case_id}")
            roles[case_id] = row["role"]
    expected = {f"{volume:g}_{condition}_dance" for volume in VOLUMES_ML for condition in CONDITIONS}
    if set(roles) != expected or set(roles.values()) - {"fitted", "development", "unseen"}:
        raise ValueError("dance_roles.csv: invalid case manifest")
    return roles


def _dance_case(case_id, volume, condition):
    split = _dance_roles().get(case_id)
    if split is None:
        raise ValueError(f"Unknown archived case {case_id}")
    dt = 0.74 / 123
    drive, drive_hash = load_archived_drive("dance", 350, dt)
    start = np.searchsorted(drive[:, 0], 0.12)
    path = HERE / "fem" / "dance.zip"
    try:
        with zipfile.ZipFile(path) as archive:
            data = archive.read(f"{volume:g}_{condition}.f32")
    except (zipfile.BadZipFile, KeyError, EOFError, zlib.error) as exc:
        raise ValueError(f"{path}: could not read {case_id}: {exc}") from exc
    fem = np.frombuffer(data, dtype="<f4")
    frames = len(drive) - start
    if fem.size != frames * len(POINTS) * 3 or not np.isfinite(fem).all():
        raise ValueError(f"{case_id}: expected {frames} finite FEM frames")
    return Case(
        case_id, volume, condition, "dance", split, "ok", None,
        drive[:, 0], drive[:, 1:10], drive[:, 10], dt,
        score_from=int(start),
        reference_m=fem.astype(float).reshape(frames, len(POINTS), 3) / 1000,
        provenance={"drive_sha256": drive_hash, "fem_sha256": _digest(data)},
    )


def load_case(case_id):
    """Load an archived case with full input history and the scored reference in metres."""
    parts = case_id.split("_", maxsplit=2)
    if len(parts) != 3 or parts[1] not in CONDITIONS:
        raise ValueError(f"Unknown archived case {case_id}")
    volume, condition, motion = float(parts[0]), parts[1], parts[2]
    if motion in PERIOD and volume in (400, 743.54) and parts[0] == f"{volume:g}":
        return _running_case(case_id, volume, condition, motion, motion[4:])
    if motion == "dance":
        return _dance_case(case_id, volume, condition)
    raise ValueError(f"Unknown archived case {case_id}")


def archived_cases():
    for volume in (400, 743.54):
        for condition in CONDITIONS:
            for motion in PERIOD:
                yield load_case(f"{volume:g}_{condition}_{motion}")
    for case_id in _dance_roles():
        yield load_case(case_id)


def synthetic_cases(rate_hz):
    """Derive 30, 60 and 120 Hz fixtures by decimating a common 240 Hz drive."""
    if rate_hz not in (*RATES_HZ, SOURCE_HZ):
        raise ValueError("Synthetic frame rate must be 30, 60, 120 or 240 Hz")
    t = np.arange(4 * SOURCE_HZ + 1) / SOURCE_HZ
    take = slice(None, None, SOURCE_HZ // rate_hz)
    rest = np.tile(AT_REST, (len(t), 1))
    sine = np.zeros_like(rest)
    sine[:, 1] = 4 * np.sin(4 * np.pi * t)
    multi_axis = sine.copy()
    multi_axis[:, 0] = 3 * np.sin(2 * np.pi * t)
    multi_axis[:, 2] = 2 * np.sin(2 * np.pi * t + 0.4)
    angular = np.zeros_like(rest)
    ramp = np.minimum(t * 2, 1)
    angular[:, 4] = 0.6 * (1 - np.cos(np.pi * ramp))
    angular[:, 7] = 1.2 * np.pi * np.sin(np.pi * ramp)
    change = np.zeros_like(rest)
    change[:, 0] = 4 * np.tanh(25 * (2 - t)) * np.minimum(2 * t, 1) ** 2
    motions = {
        "rest": (np.zeros_like(rest), None, None),
        "sine": (sine, 0.5, None),
        "multi_axis": (multi_axis, 1.0, None),
        "angular_velocity": (angular, None, None),
        "stop": (np.where(t[:, None] < 2, sine, 0), None, 2.0),
        "direction_change": (change, None, None),
    }
    return {
        name: Case(
            name, 400, "none", name, "synthetic", None, None, t[take],
            (rest + dynamic)[take], np.zeros_like(t[take]), 1 / rate_hz,
            period_s=period, stop_s=stop,
        )
        for name, (dynamic, period, stop) in motions.items()
    }


def simulate_v1(case, model_factory=SwayModel):
    """Evaluate one case and return its scored frames in POINTS order."""
    model = model_factory(case.volume_ml, case.condition, adult=True)
    frames = [model.step(case.dt_s, d, p) for d, p in zip(case.drives, case.arms)]
    return np.array([[frame[point] for point in POINTS] for frame in frames[case.score_from:]])
