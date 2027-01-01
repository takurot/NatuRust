"""Render the two public ACCAD clips as an offline mesh-tracking comparison."""

import argparse
import base64
from contextlib import ExitStack
import gzip
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import zipfile

import naturust
import numpy as np

from tools import mesh_compare as viewer

SOURCE = "https://accad.osu.edu/sites/accad.osu.edu/files/Female1Running_c3d.zip"
SHA256 = "5e44a828a75d103d8fa7bdb36335f20ef7091d182f7ab54712a7a48b75191ad9"
TRIALS = {
    "accad-stop": ("C2 - Run to stand.c3d", "ACCAD · Run to stand"),
    "accad-turn": ("C11 -  run turn left (90).c3d", "ACCAD · Left 90° running turn"),
}
CHEST = ("C7", "T10", "CLAV", "STRN")
ARMS = ("LSHO", "LELB", "RSHO", "RELB")
PROVENANCE = "ACCAD / The Ohio State University · Open Motion Project · CC BY 3.0"


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def read_trial(path):
    import ezc3d

    trial = ezc3d.c3d(str(path))
    params = trial["parameters"]["POINT"]
    if params["UNITS"]["value"] != ["mm"]:
        raise ValueError("expected C3D positions in millimetres")
    fps = float(params["RATE"]["value"][0])
    labels = [label.strip().split(":")[-1] for label in params["LABELS"]["value"]]
    marker_index = [labels.index(name) for name in (*CHEST, *ARMS)]
    positions = trial["data"]["points"][:3, marker_index].transpose(2, 1, 0).copy()
    residuals = trial["data"]["meta_points"]["residuals"][0, marker_index].T
    valid = np.isfinite(positions).all(axis=2) & (residuals >= 0)
    complete = np.flatnonzero(valid.all(axis=1))
    if len(complete) < 3:
        raise ValueError("expected at least three complete marker frames")
    first, last = int(complete[0]), int(complete[-1])
    if first > 2 or len(positions) - last - 1 > 2:
        raise ValueError("too many incomplete frames at the ends of a trial")
    trimmed = [*range(first), *range(last + 1, len(positions))]
    positions, valid = positions[first:last + 1], valid[first:last + 1]
    gaps = {}
    timeline = np.arange(len(positions))
    for i, name in enumerate((*CHEST, *ARMS)):
        missing = timeline[~valid[:, i]]
        if not len(missing):
            continue
        if len(missing) > 2 or 0 in missing or len(positions) - 1 in missing:
            raise ValueError(f"{name}: unexpected gaps {missing.tolist()}")
        known = timeline[valid[:, i]]
        for axis in range(3):
            positions[missing, i, axis] = np.interp(missing, known, positions[known, i, axis])
        gaps[name] = (missing + first).tolist()

    # Use the capture's vertical Z axis. Preserve handedness when moving it to Y.
    shoulder_center = positions[:, [4, 6]].mean(axis=1)
    elbow_center = positions[:, [5, 7]].mean(axis=1)
    if np.median((shoulder_center - elbow_center)[:, 2]) <= 100:
        raise ValueError("expected a Z-up C3D capture")
    world = positions[:, :, [0, 2, 1]] * np.array([.001, .001, -.001])
    return world, fps, {"trimmed_frames": trimmed, "interpolated_frames": gaps}


def thorax_frame(standing):
    c7, t10, clav, strn = standing
    up = unit((c7 + clav) - (t10 + strn))
    anterior = (clav + strn) - (c7 + t10)
    forward = unit(anterior - np.dot(anterior, up) * up)
    left = np.cross(up, forward)
    return np.column_stack((left, up, forward))


def fit_pose(markers, rest):
    chest = markers[:, :4]
    position = chest.mean(axis=1)
    centered = chest - position[:, None]
    local = (rest - rest.mean(axis=0)) @ thorax_frame(rest)
    u, _, vh = np.linalg.svd(np.einsum("ni,tnj->tij", local, centered))
    signs = np.ones((len(chest), 3))
    signs[:, -1] = np.linalg.det(u @ vh)
    rotation = (u @ (signs[:, :, None] * vh)).transpose(0, 2, 1)
    simulated = np.einsum("tij,nj->tni", rotation, local)
    fit_error = np.sqrt(np.mean(np.sum((simulated - centered) ** 2, axis=2), axis=1))
    arm_vectors = markers[:, [5, 7]] - markers[:, [4, 6]]
    arm_local = np.einsum("tij,tai->taj", rotation, arm_vectors)
    arm_angles = np.rad2deg(np.arctan2(arm_local[:, :, 2], -arm_local[:, :, 1]))
    arm_drive = np.clip((arm_angles[:, 0] - arm_angles[:, 1]) / 62, -1, 1)
    return position, rotation, arm_drive, fit_error


def stop_time(times, position, fps):
    half_window = int(.1 * fps)
    horizontal = position[:, (0, 2)]
    speed = np.linalg.norm(horizontal[2 * half_window:] - horizontal[:-2 * half_window], axis=1) / .2
    above = np.flatnonzero(speed >= .2)
    if not len(above) or above[-1] >= len(speed) - int(.4 * fps):
        raise ValueError("could not locate the sustained stop in C2")
    return float(times[above[-1] + half_window + 1])


def make_motion(name, markers, fps, rest):
    if fps != 120:
        raise ValueError("expected a 120 Hz capture")
    position, rotation, arms, fit_error = fit_pose(markers, rest)
    times = np.arange(len(position)) / fps
    stride = int(fps * viewer.DT)
    target_time = times[::stride]
    legacy = np.array(naturust.drive_from_poses(position[::stride], rotation[::stride], 1 / viewer.DT))
    clock, filtered = naturust.drive_from_timed_poses(times, position, rotation, 1 / viewer.DT, cutoff_hz=10)
    filtered = np.array(filtered)
    if not np.allclose(clock, target_time, rtol=0, atol=1e-12):
        raise ValueError("legacy and timestamped inputs use different time grids")
    # Initialize both paths at the first recorded orientation, with zero motion derivatives.
    still_force = rotation[0].T @ np.asarray(naturust.AT_REST[:3])
    legacy[0] = filtered[0] = np.r_[still_force, np.zeros(6)]
    end_stop = stop_time(times, position, fps) if name == "accad-stop" else None
    displayed = viewer.shown_frames(target_time, 0)
    forward = rotation[:, :, 2]
    yaw = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    drives = {"v1": legacy, "input": filtered}
    audit = {
        "capture_hz": fps,
        "capture_frames": len(times),
        "simulation_hz": 1 / viewer.DT,
        "simulation_frames": len(target_time),
        "display_frames": len(displayed),
        "duration_s": float(target_time[-1]),
        "stop_s": end_stop,
        "change_in_forward_heading_deg": float(np.rad2deg(np.median(yaw[-24:]) - np.median(yaw[:24]))),
        "rigid_fit_rms_mm": float(np.sqrt(np.mean(fit_error ** 2)) * 1000),
        "rigid_fit_worst_mm": float(np.max(fit_error) * 1000),
        "peak_abs_drive_components": {key: np.max(np.abs(drive), axis=0).tolist()
                                      for key, drive in drives.items()},
    }
    return viewer.Motion(target_time, drives, arms[::stride], stop_s=end_stop), audit


def load_motions(archive_path):
    digest = hashlib.sha256()
    with archive_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("the ACCAD archive does not match the published validation fixture")
    with zipfile.ZipFile(archive_path) as archive, TemporaryDirectory() as directory:
        records = {}
        file = Path(directory) / "trial.c3d"
        for key, (member, _) in TRIALS.items():
            file.write_bytes(archive.read(member))
            records[key] = read_trial(file)
    rest = np.median(records["accad-stop"][0][-60:, :4], axis=0)
    motions, inputs = {}, {}
    for key, (markers, fps, gaps) in records.items():
        motions[key], inputs[key] = make_motion(key, markers, fps, rest)
        inputs[key].update(file=TRIALS[key][0], marker_gaps_zero_based=gaps)
    return motions, inputs


def unpack(values, shape):
    return np.frombuffer(gzip.decompress(base64.b64decode(values)), dtype="<i2").reshape(shape)


def worst_runs(mask, times, models):
    """Describe every tied longest interval in the unique configurations."""
    longest, runs = 0, []
    for index, model in enumerate(models):
        for side, label in enumerate(viewer.SIDES):
            edges = np.diff(np.r_[False, mask[index, :, side], False].astype(np.int8))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                duration = int(end - start)
                if duration < longest:
                    continue
                if duration > longest:
                    longest, runs = duration, []
                runs.append({
                    "model": model["label"], "side": label, "frames": duration,
                    "start_s": times[start], "end_s": times[end - 1],
                })
    return runs


def visual_metrics(html):
    """Measure the rendered (quantized) mesh against the 19 live model points."""
    payload = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    copies = np.bincount(data["people"])
    vertices = int(np.prod(data["shape"]))
    points = data["points"]
    metrics = {}
    for name, scenario in data["scenarios"].items():
        tracks = scenario["landmark_displacement"]
        frames = len(scenario["time_s"])
        prefix = (len(copies), frames, 2)
        methods = scenario["variants"]
        metrics[name] = {}
        for key, baseline in (("mesh", "mesh"), ("combined", "combined"),
                              ("repair", "mesh"), ("repair-combined", "combined")):
            method = methods[key]
            status = unpack(method["statuses"], prefix)
            misses = np.repeat(unpack(methods[baseline]["statuses"], prefix) != 0, copies, axis=0)
            surface = unpack(method["displacement"], (*prefix, vertices, 3)).astype(float)
            live = unpack(tracks[method["source"]], (*prefix, len(points), 3))
            mm = data["scale_m"] * 1000
            gap = mm * np.linalg.norm(surface[:, :, :, points] - live, axis=-1).max(axis=-1)
            step = mm * np.linalg.norm(np.diff(surface, axis=1), axis=-1).max(axis=-1)
            limited = (unpack(method["recovery_limited"], prefix) != 0 if "recovery_limited" in method
                       else np.zeros(prefix, dtype=bool))
            returned = (status[:, 1:] == 0) & (status[:, :-1] != 0)
            recovering = returned | limited[:, 1:]
            weighted_steps = np.repeat(step, copies, axis=0)
            recovery = weighted_steps[np.repeat(recovering, copies, axis=0)]
            into_exact = weighted_steps[np.repeat(returned, copies, axis=0)]
            old_held_gap = np.repeat(gap, copies, axis=0)[misses]
            metrics[name][key] = {
                "side_frames": len(data["people"]) * frames * 2,
                "baseline_held_gap_p95_mm": float(np.quantile(old_held_gap, .95)) if len(old_held_gap) else None,
                "max_gap_mm": float(gap.max()),
                "gap_over_30_mm_side_frames": int(np.sum((gap > 30) * copies[:, None, None])),
                "max_recovery_step_mm": float(recovery.max()) if len(recovery) else None,
                "p95_recovery_step_mm": float(np.quantile(recovery, .95)) if len(recovery) else None,
                "max_step_into_exact_mm": float(into_exact.max()) if len(into_exact) else None,
                "recovery_count": len(recovery),
                "recovery_limited_side_frames": int(np.sum(limited * copies[:, None, None])),
                "worst_held_runs": worst_runs(status == 2, scenario["time_s"], data["models"]),
                "worst_full_target_missed_runs": worst_runs(status != 0, scenario["time_s"], data["models"]),
            }
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="local ACCAD Female 1 Running C3D ZIP")
    parser.add_argument("-o", "--output", type=Path, required=True, help="offline HTML output")
    parser.add_argument("--report", type=Path, required=True, help="JSON audit output")
    parser.add_argument("--local-attachment", action="store_true",
                        help="widen the attachment band from 35 to 45 mm near U4 and U5")
    parser.add_argument("--recovery-step-mm", type=float, help="optional per-frame recovery move limit")
    args = parser.parse_args(argv)
    try:
        archive, output, report_path = (path.resolve() for path in (args.archive, args.output, args.report))
        for first, second in combinations((archive, output, report_path), 2):
            if first == second or (first.exists() and second.exists() and first.samefile(second)):
                parser.error("archive, HTML output and JSON report must be distinct files")
    except (OSError, RuntimeError) as error:
        parser.error(str(error))
    motions, inputs = load_motions(archive)
    limit = None if args.recovery_step_mm is None else args.recovery_step_mm / 1000
    html, profile = viewer.page(100, tuple(TRIALS), motions=motions,
                                scenario_labels={key: label for key, (_, label) in TRIALS.items()},
                                provenance={key: PROVENANCE for key in TRIALS},
                                mesh_repair=True, max_recovery_step_m=limit,
                                local_attachment=args.local_attachment)
    credit = (
        '<p>Motion by <a href="https://accad.osu.edu/research/motion-lab/mocap-system-and-data">'
        'ACCAD / The Ohio State University Open Motion Project</a> · '
        '<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>. '
        'Thorax poses and arm angles derived from the Female 1 Running clips C2 and C11.</p>'
    )
    html = html.replace("</body>", credit + "</body>")
    profile["bytes"] = len(html.encode("utf-8"))
    report = {
        "source": {"url": SOURCE, "sha256": SHA256, "license": "CC BY 3.0"},
        "inputs": inputs,
        "recovery_step_mm": args.recovery_step_mm,
        "profile": profile,
        "visual_metrics": visual_metrics(html),
    }
    encoded_report = json.dumps(report, indent=2, allow_nan=False) + "\n"
    created = []
    try:
        with ExitStack() as stack:
            streams = []
            for argument, destination in ((args.output, output), (args.report, report_path)):
                if destination.exists() and not destination.is_file():
                    raise ValueError(f"output path must be a regular file: {argument}")
                try:
                    stream = stack.enter_context(destination.open("x+b"))
                    created.append(destination)
                except FileExistsError:
                    descriptor = os.open(destination, os.O_WRONLY | getattr(os, "O_BINARY", 0))
                    stream = stack.enter_context(os.fdopen(descriptor, "wb"))
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"output path must be a regular file: {argument}")
                if not argument.exists() or not os.path.samestat(argument.stat(), info):
                    raise ValueError(f"cannot resolve output path {argument}")
                streams.append((stream, info))
            if os.path.samestat(streams[0][1], streams[1][1]):
                raise ValueError("HTML output and JSON report must be distinct files")
            for (stream, _), content in zip(streams, (html, encoded_report)):
                stream.write(content.encode("utf-8"))
                stream.truncate()
    except (OSError, ValueError) as error:
        for path in created:
            path.unlink()
        parser.error(str(error))


if __name__ == "__main__":
    main()
