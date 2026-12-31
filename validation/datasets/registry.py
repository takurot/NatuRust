"""Validate and register local adult trajectory data."""

import csv
import hashlib
import io
import json
import math
import os
import re
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from .archive import historical_report

SCHEMA_VERSION = 1
DEFAULT_REGISTRY = Path(__file__).with_name("manifest.json")
POINTS = ("T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5",
          "N1", "N2", "N3", "N4", "N5", "B2", "B3")
HEADER = ["time_s"] + [f"{point}_{axis}_m" for point in POINTS for axis in "xyz"]
NUMERIC_ROW = struct.Struct(f"!{len(HEADER)}d")
SPLITS = ("train", "validation", "test")
MODALITIES = ("fem", "human")
MOTIONS = ("walk", "run", "stop", "turn", "dance", "jump_landing", "arm_raise", "posture_change")
SUPPORTS = ("none", "bra", "bikini", "sports")
FIELDS = {
    "id", "modality", "split", "shape_id", "sequence_id", "motion", "support", "side", "volume_ml",
    "adult", "file", "coordinate_frame", "quantity", "units", "provenance", "sampling",
    "landmark_mapping", "quality",
}
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.-]{0,79}\Z")
CHECKS = ("convergence", "mesh_resolution", "contact", "element_orientation")


class _TrajectoryDigests(NamedTuple):
    checksum: str
    samples: str


def _fields(value, expected, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label}: expected an object")
    missing, extra = set(expected) - value.keys(), value.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: expected nonempty text")


def _identifier(value, label):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label}: expected a lowercase opaque identifier")


def _choice(value, allowed, label):
    if value not in allowed:
        raise ValueError(f"{label}: expected one of {', '.join(allowed)}")


def _positive(value, label):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{label}: expected a positive finite number")


def _texts(obj, fields, label):
    _fields(obj, fields, label)
    for key, value in obj.items():
        _text(value, f"{label}.{key}")


def _entry(record, *, stored):
    if not isinstance(record, dict):
        raise ValueError("case: expected an object")
    modality = record.get("modality")
    _choice(modality, MODALITIES, "modality")
    _fields(record, FIELDS | {modality} | ({"sha256"} if stored else set()), "case")
    for key in ("id", "shape_id", "sequence_id", "motion", "support"):
        _identifier(record[key], key)
    _choice(record["split"], SPLITS, "split")
    _choice(record["side"], ("L", "R"), "side")
    _positive(record["volume_ml"], "volume_ml")
    if record["adult"] is not True:
        raise ValueError("adult: only verified adult datasets are supported")
    if record["units"] != {"time": "s", "displacement": "m"}:
        raise ValueError("units: time must be s and displacement must be m")
    _choice(record["coordinate_frame"], ("thorax_x_left_y_up_z_forward",), "coordinate_frame")
    _choice(record["quantity"], ("displacement_from_rest",), "quantity")
    _texts(record["provenance"], ("source", "license", "permission_reference"), "provenance")
    _texts(record["sampling"], ("description",), "sampling")
    _texts(record["landmark_mapping"], POINTS, "landmark_mapping")
    if len(set(record["landmark_mapping"].values())) != len(POINTS):
        raise ValueError("landmark_mapping: expected unique source landmark identifiers")

    quality = record["quality"]
    _fields(quality, ("status", "reasons"), "quality")
    _choice(quality["status"], ("ok", "doubtful"), "quality.status")
    reasons = quality["reasons"]
    if not isinstance(reasons, list) or bool(reasons) != (quality["status"] == "doubtful"):
        raise ValueError("quality.reasons: doubtful cases must record why they were excluded")
    for reason in reasons:
        _text(reason, "quality.reasons")

    if modality == "human":
        human = record["human"]
        _fields(human, ("participant_id", "anonymized", "consent_reference", "ethics_reference"), "human")
        _identifier(human["participant_id"], "human.participant_id")
        if human["anonymized"] is not True:
            raise ValueError("human.anonymized: only anonymized numeric trajectories are supported")
        for key in ("consent_reference", "ethics_reference"):
            _text(human[key], f"human.{key}")
    else:
        fem = record["fem"]
        _fields(fem, ("geometry", "materials", "solver", "timestep_s", "mesh_resolution", "checks"), "fem")
        for key in ("geometry", "materials", "solver", "mesh_resolution"):
            _text(fem[key], f"fem.{key}")
        _positive(fem["timestep_s"], "fem.timestep_s")
        _fields(fem["checks"], CHECKS, "fem.checks")
        for key, value in fem["checks"].items():
            _choice(value, ("passed", "failed", "not_checked"), f"fem.checks.{key}")
            if value != "passed" and quality["status"] == "ok":
                raise ValueError(f"fem.checks.{key}: quality ok requires a passed check")
    if stored and (not isinstance(record["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
        raise ValueError("sha256: expected a SHA-256 checksum")
    return record


def _file_path(directory, filename):
    _text(filename, "file")
    path = Path(filename)
    if path.is_absolute() or ":" in filename or "\\" in filename or ".." in path.parts or path.suffix != ".csv":
        raise ValueError("file: expected a relative numeric trajectory .csv in the registry directory")
    resolved = _resolve_path(directory / path, "trajectory")
    if not resolved.is_relative_to(directory):
        raise ValueError("file: trajectory must stay in the registry directory")
    return resolved


def _trajectory_digests(directory, filename):
    path = _file_path(directory, filename)
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != HEADER:
        raise ValueError(f"{filename}: expected time_s and 19 landmark XYZ columns in POINTS order")
    samples = hashlib.sha256()
    previous = -1.0
    count = 0
    for row in reader:
        count += 1
        if len(row) != len(HEADER):
            raise ValueError(f"{filename}: row {reader.line_num} must contain {len(HEADER)} values")
        try:
            numbers = [float(x) for x in row]
        except ValueError as exc:
            raise ValueError(f"{filename}: row {reader.line_num} must contain numeric values") from exc
        if not all(map(math.isfinite, numbers)):
            raise ValueError(f"{filename}: row {reader.line_num} must contain finite values")
        if numbers[0] < 0 or numbers[0] <= previous:
            raise ValueError(f"{filename}: timestamps must be nonnegative and strictly increasing")
        samples.update(NUMERIC_ROW.pack(*(0.0 if value == 0.0 else value for value in numbers)))
        previous = numbers[0]
    if count < 3:
        raise ValueError(f"{filename}: at least three trajectory samples are required")
    return _TrajectoryDigests(hashlib.sha256(raw).hexdigest(), samples.hexdigest())


def _reject_duplicate_samples(case_id, digest, known):
    if digest in known:
        raise ValueError(f"{case_id}: duplicate trajectory samples")


def _check_splits(entries):
    ids, digests, groups = set(), set(), {}
    for row in entries:
        if row["id"] in ids:
            raise ValueError(f"{row['id']}: duplicate case identifier")
        if row["sha256"] in digests:
            raise ValueError(f"{row['id']}: duplicate trajectory checksum")
        ids.add(row["id"])
        digests.add(row["sha256"])
        group = {"shape_id": row["shape_id"], "sequence_id": row["sequence_id"]}
        if row["modality"] == "human":
            group["participant_id"] = row["human"]["participant_id"]
        for key, value in group.items():
            split = groups.setdefault((key, value), row["split"])
            if split != row["split"]:
                raise ValueError(f"{row['id']}: {key} {value!r} crosses {split} and {row['split']}")


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON property {key!r}")
        result[key] = value
    return result


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)


def _resolve_path(path, label):
    try:
        return Path(path).resolve()
    except RuntimeError as exc:
        raise ValueError(f"{path}: cannot resolve {label} path") from exc


def load_registry(path=DEFAULT_REGISTRY):
    """Read a manifest and verify content hashes, trajectories and split independence."""
    entries, _ = _load_registry(_resolve_path(path, "manifest"))
    return entries


def _load_registry(path):
    manifest = _read_json(path)
    _fields(manifest, ("schema_version", "entries"), "manifest")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("manifest.schema_version: unsupported registry version")
    if not isinstance(manifest["entries"], list):
        raise ValueError("manifest.entries: expected a list")
    entries = [_entry(entry, stored=True) for entry in manifest["entries"]]
    _check_splits(entries)
    known = set()
    for entry in entries:
        digests = _trajectory_digests(path.parent, entry["file"])
        if digests.checksum != entry["sha256"]:
            raise ValueError(f"{entry['file']}: checksum does not match the registry")
        _reject_duplicate_samples(entry["id"], digests.samples, known)
        known.add(digests.samples)
    return entries, known


@contextmanager
def _write_lock(path):
    lock = path.with_name(path.name + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"{path}: another registry write is active ({lock.name})") from exc
    try:
        yield
    finally:
        lock.rmdir()


def _write(path, entries):
    content = json.dumps({"schema_version": SCHEMA_VERSION, "entries": entries}, indent=2,
                         sort_keys=True, allow_nan=False) + "\n"
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                       dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(content)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def register(path, metadata_path):
    """Validate and atomically register a local numeric trajectory."""
    path = _resolve_path(path, "manifest")
    metadata = _entry(_read_json(Path(metadata_path)), stored=False)
    digests = _trajectory_digests(path.parent, metadata["file"])
    candidate = {**metadata, "sha256": digests.checksum}
    with _write_lock(path):
        # stat distinguishes a missing manifest from a symlink loop.
        try:
            path.stat()
        except FileNotFoundError:
            entries, known = [], set()
        else:
            entries, known = _load_registry(path)
        if candidate in entries:
            return candidate
        updated = sorted([*entries, candidate], key=lambda entry: entry["id"])
        _check_splits(updated)
        _reject_duplicate_samples(candidate["id"], digests.samples, known)
        _write(path, updated)
    return candidate


def report(entries):
    """List independent modality coverage and exclusions apart from the R1 archive."""
    independent = {}
    canonical = json.dumps({"schema_version": SCHEMA_VERSION, "entries": sorted(entries, key=lambda row: row["id"])},
                           sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    for modality in MODALITIES:
        cases = [row for row in entries if row["modality"] == modality]
        eligible = [row for row in cases if row["quality"]["status"] == "ok"]
        test_ids = [row["id"] for row in eligible if row["split"] == "test"]
        motions = sorted(set(MOTIONS) | {row["motion"] for row in cases})
        supports = sorted(set(SUPPORTS) | {row["support"] for row in cases})
        independent[modality] = {
            "status": "test_available" if test_ids else "test_unavailable" if cases else "unavailable",
            "eligible_test": test_ids,
            "eligible_by_split": {split: [row["id"] for row in eligible if row["split"] == split] for split in SPLITS},
            "excluded": {row["id"]: row["quality"]["reasons"] for row in cases if row["quality"]["status"] == "doubtful"},
            "test_coverage": {
                motion: {support: [row["id"] for row in eligible if row["split"] == "test" and
                                   row["motion"] == motion and row["support"] == support]
                         for support in supports}
                for motion in motions
            },
            "entries": cases,
        }
    return {
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "historical_fem": historical_report(),
        "independent": independent,
    }
