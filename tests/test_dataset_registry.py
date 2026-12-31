import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POINTS = ("T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5",
          "N1", "N2", "N3", "N4", "N5", "B2", "B3")
HEADER = ["time_s"] + [f"{point}_{axis}_m" for point in POINTS for axis in "xyz"]


def run(tmp, *args):
    return subprocess.run(
        [sys.executable, "-m", "validation.datasets", "--registry", str(tmp / "registry.json"), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=15,
    )


def make_case(tmp, case_id="case-a", *, modality="fem", split="train", delta=0, **overrides):
    metadata = {
        "id": case_id, "modality": modality, "split": split,
        "shape_id": f"shape-{case_id}", "sequence_id": f"sequence-{case_id}",
        "motion": "walk", "support": "none", "side": "L", "volume_ml": 400,
        "adult": True, "file": f"{case_id}.csv",
        "coordinate_frame": "thorax_x_left_y_up_z_forward",
        "quantity": "displacement_from_rest",
        "units": {"time": "s", "displacement": "m"},
        "provenance": {
            "source": "Local test fixture", "license": "CC-BY-4.0",
            "permission_reference": "Test-only declaration",
        },
        "sampling": {"description": "Local treadmill fixture"},
        "landmark_mapping": {point: f"source_{point}" for point in POINTS},
        "quality": {"status": "ok", "reasons": []},
        **({"fem": {"geometry": "Test cage", "materials": "Fixture values", "solver": "Fixture solver",
                    "timestep_s": 0.001, "mesh_resolution": "100 elements",
                    "checks": {key: "passed" for key in ("convergence", "mesh_resolution", "contact", "element_orientation")}}}
           if modality == "fem" else {"human": {"participant_id": f"subject-{case_id}", "anonymized": True,
                                                "consent_reference": "Test declaration of consent",
                                                "ethics_reference": "Test declaration of approval"}}),
        **overrides,
    }
    metadata_path = tmp / f"{case_id}.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with (tmp / f"{case_id}.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([HEADER, *[[k / 120, *([delta + k * .001] * 57)] for k in range(3)]])
    return metadata, metadata_path


def test_report_preserves_historical_roles_and_separates_missing_evidence(tmp_path):
    (tmp_path / "registry.json").write_text('{"schema_version": 1, "entries": []}', encoding="utf-8")
    done = run(tmp_path, "report")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    archive = report["historical_fem"]
    assert archive["independent_by_shape"] is False
    assert len(archive["cases"]) == 52
    assert archive["eligible_by_split"] == {"train": 10, "validation": 11, "test": 25}
    assert sum(row["quality"] == "doubtful" for row in archive["cases"]) == 6
    doubtful = next(row for row in archive["cases"] if row["id"] == "400_sports_run_unseen")
    assert doubtful["eligibility"] == "excluded_doubtful"
    assert all(len(digest) == 64 for digest in doubtful["provenance"].values())
    for modality in ("fem", "human"):
        assert report["independent"][modality]["status"] == "unavailable"
        assert report["independent"][modality]["eligible_test"] == []


def test_registry_round_trip_detects_change_and_retry_is_idempotent(tmp_path):
    _, path = make_case(tmp_path, modality="human", split="test")
    done = run(tmp_path, "register", str(path))
    assert done.returncode == 0, done.stderr
    registry = tmp_path / "registry.json"
    first = registry.read_bytes()
    assert run(tmp_path, "register", str(path)).returncode == 0
    assert registry.read_bytes() == first
    assert run(tmp_path, "check").returncode == 0

    report = json.loads(run(tmp_path, "report").stdout)
    assert report["independent"]["human"]["eligible_test"] == ["case-a"]
    assert report["independent"]["fem"]["status"] == "unavailable"
    assert len(json.loads(first)["entries"][0]["sha256"]) == 64

    trajectory = tmp_path / "case-a.csv"
    trajectory.write_bytes(trajectory.read_bytes().replace(b"\r\n", b"\n"))
    assert run(tmp_path, "check").returncode == 0
    assert json.loads(run(tmp_path, "report").stdout)["manifest_sha256"] == report["manifest_sha256"]

    with (tmp_path / "case-a.csv").open("a", encoding="utf-8") as stream:
        stream.write(",".join([".025"] + [".003"] * 57) + "\n")
    done = run(tmp_path, "check")
    assert done.returncode != 0
    assert "checksum" in done.stderr


@pytest.mark.parametrize("shared", ["shape_id", "sequence_id", "participant_id"])
def test_split_rejects_reuse_of_shape_sequence_and_participant(tmp_path, shared):
    a, first = make_case(tmp_path, modality="human")
    assert run(tmp_path, "register", str(first)).returncode == 0
    before = (tmp_path / "registry.json").read_bytes()
    b, second = make_case(tmp_path, "case-b", modality="human", split="test", delta=.003)
    if shared == "participant_id":
        b["human"][shared] = a["human"][shared]
    else:
        b[shared] = a[shared]
    second.write_text(json.dumps(b), encoding="utf-8")
    done = run(tmp_path, "register", str(second))
    assert done.returncode != 0 and shared in done.stderr
    assert (tmp_path / "registry.json").read_bytes() == before


def test_split_rejects_same_trajectory_under_different_labels(tmp_path):
    _, a = make_case(tmp_path)
    _, b = make_case(tmp_path, "case-b", split="test")
    assert run(tmp_path, "register", str(a)).returncode == 0
    done = run(tmp_path, "register", str(b))
    assert done.returncode != 0 and "duplicate trajectory" in done.stderr


def reformat_trajectory(path):
    header, *rows = csv.reader(path.read_text(encoding="utf-8").splitlines())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(
            ["-0.0" if not float(value) else f"{float(value):.17e}" for value in row]
            for row in rows
        )


@pytest.mark.parametrize("split", ["train", "test"])
def test_registration_rejects_reformatted_samples(tmp_path, split):
    first, first_path = make_case(tmp_path)
    metadata, second_path = make_case(tmp_path, "case-b", split=split)
    if split == "train":
        metadata["sequence_id"] = first["sequence_id"]
        second_path.write_text(json.dumps(metadata), encoding="utf-8")
    reformat_trajectory(tmp_path / "case-b.csv")

    assert run(tmp_path, "register", str(first_path)).returncode == 0
    manifest = tmp_path / "registry.json"
    before = manifest.read_bytes()
    done = run(tmp_path, "register", str(second_path))
    assert done.returncode == 2
    assert "duplicate trajectory" in done.stderr
    assert manifest.read_bytes() == before


def test_loading_rejects_reformatted_samples_in_existing_manifest(tmp_path):
    _, first = make_case(tmp_path)
    second, _ = make_case(tmp_path, "case-b", split="test")
    csv_path = tmp_path / "case-b.csv"
    reformat_trajectory(csv_path)

    assert run(tmp_path, "register", str(first)).returncode == 0
    manifest_path = tmp_path / "registry.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["entries"].append({**second, "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    for command in ("check", "report"):
        done = run(tmp_path, command)
        assert done.returncode == 2 and "duplicate trajectory" in done.stderr


def test_register_check_and_report_resolve_the_same_manifest_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _, case_path = make_case(data)
    target = data / "registry.json"
    alias = tmp_path / "registry.json"
    try:
        alias.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("symbolic links unavailable")

    done = run(tmp_path, "register", str(case_path))
    assert done.returncode == 0, done.stderr
    assert target.is_file() and alias.is_symlink()
    done = run(tmp_path, "check")
    assert done.returncode == 0, done.stderr
    done = run(tmp_path, "report")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["independent"]["fem"]["eligible_by_split"]["train"] == ["case-a"]


@pytest.mark.parametrize("command", ["check", "register"])
def test_registry_rejects_manifest_symlink_loop(tmp_path, command):
    _, metadata_path = make_case(tmp_path)
    manifest = tmp_path / "registry.json"
    try:
        manifest.symlink_to(manifest)
    except (NotImplementedError, OSError):
        pytest.skip("symbolic links unavailable")

    args = [str(metadata_path)] if command == "register" else []
    done = run(tmp_path, command, *args)
    assert done.returncode == 2
    assert done.stderr.startswith("dataset registry:")
    assert "registry.json" in done.stderr
    assert manifest.readlink() == manifest
    assert not (tmp_path / "registry.json.lock").exists()


def test_register_rejects_trajectory_symlink_loop(tmp_path):
    _, path = make_case(tmp_path)
    trajectory = tmp_path / "case-a.csv"
    trajectory.unlink()
    try:
        trajectory.symlink_to(trajectory)
    except (NotImplementedError, OSError):
        pytest.skip("symbolic links unavailable")

    done = run(tmp_path, "register", str(path))
    assert done.returncode == 2
    assert done.stderr.startswith("dataset registry:")
    assert "case-a.csv" in done.stderr
    assert not (tmp_path / "registry.json").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("adult", False),
    ("units", {"time": "s", "displacement": "mm"}),
    ("coordinate_frame", "world"),
    ("provenance", {"source": "Fixture", "license": "CC-BY-4.0"}),
])
def test_invalid_metadata_is_rejected(tmp_path, field, value):
    _, path = make_case(tmp_path, **{field: value})
    done = run(tmp_path, "register", str(path))
    assert done.returncode != 0 and field in done.stderr
    assert not (tmp_path / "registry.json").exists()


@pytest.mark.parametrize("fault", ["repeated time", "nan", "wrong column", "missing column"])
def test_bad_trajectory_is_rejected(tmp_path, fault):
    _, path = make_case(tmp_path)
    csv_path = tmp_path / "case-a.csv"
    rows = list(csv.reader(csv_path.read_text().splitlines()))
    if fault == "repeated time":
        rows[2][0] = rows[1][0]
    elif fault == "nan":
        rows[2][3] = "NaN"
    elif fault == "missing column":
        rows[2].pop()
    else:
        rows[0][3] = "x_world"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    done = run(tmp_path, "register", str(path))
    assert done.returncode != 0 and "case-a.csv" in done.stderr


def test_failed_fem_check_cannot_pass_quality_review(tmp_path):
    entry, path = make_case(tmp_path, split="test")
    entry["fem"]["checks"]["element_orientation"] = "failed"
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert run(tmp_path, "register", str(path)).returncode != 0
    entry["quality"] = {"status": "doubtful", "reasons": ["element inversion"]}
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert run(tmp_path, "register", str(path)).returncode == 0
    report = json.loads(run(tmp_path, "report").stdout)
    assert report["independent"]["fem"]["eligible_test"] == []
    assert report["independent"]["fem"]["excluded"] == {"case-a": ["element inversion"]}


def test_human_case_requires_anonymization_consent_and_ethics(tmp_path):
    entry, path = make_case(tmp_path, modality="human")
    del entry["human"]["consent_reference"]
    path.write_text(json.dumps(entry), encoding="utf-8")
    done = run(tmp_path, "register", str(path))
    assert done.returncode != 0 and "consent_reference" in done.stderr
    entry["human"]["consent_reference"] = "Local test declaration"
    entry["human"]["anonymized"] = False
    path.write_text(json.dumps(entry), encoding="utf-8")
    done = run(tmp_path, "register", str(path))
    assert done.returncode != 0 and "anonymized" in done.stderr


def test_reject_non_csv_or_external_trajectory(tmp_path):
    for path_reference in ("../recording.csv", "recording.mp4"):
        _, path = make_case(tmp_path, file=path_reference)
        done = run(tmp_path, "register", str(path))
        assert done.returncode != 0 and "file" in done.stderr



def test_check_cannot_pass_for_a_missing_manifest(tmp_path):
    done = run(tmp_path, "check")
    assert done.returncode != 0
    assert "registry.json" in done.stderr
