"""Prepare synchronized V1, timestamped-input and constrained-mesh playback."""

from __future__ import annotations

import base64
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import NamedTuple, Optional

import naturust
import numpy as np

if __package__:
    from .mesh_constraints import PinStrainBounds, pin_strain_bounds
    from .mesh_viewer import COARSE, DT, FINE, REACH, SPREAD, encode, nice_ceiling_mm, person, surface
else:
    from mesh_constraints import PinStrainBounds, pin_strain_bounds
    from mesh_viewer import COARSE, DT, FINE, REACH, SPREAD, encode, nice_ceiling_mm, person, surface

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from validation.realism_cases import Case, load_case
from validation.realism_metrics import compare_trajectories

TEMPLATE_PATH = HERE / "mesh_compare.html"
SCRIPT_PATH = HERE / "mesh_compare.js"
RENDERER_PATH = HERE / "mesh_render.js"
SCENARIOS = {
    "synthetic": "Multiaxis synthetic",
    "walk": "Walk",
    "run": "Run",
    "stop": "Stop",
    "turn": "Turn",
    "run-unseen": "Archived run",
    "dance": "Archived dance",
    "run-fitted": "Archived fitted run",
}
DEFAULT_SCENARIOS = tuple(name for name in SCENARIOS if name != "run-fitted")
ARCHIVE = {"run-unseen": "400_none_run_unseen", "dance": "400_none_dance", "run-fitted": "400_none_run_fitted"}
VARIANTS = {
    "v1": "V1 · Gaussian",
    "input": "V1 · timestamped input",
    "mesh": "V1 · constrained mesh",
    "combined": "V1 · timestamped input + constrained mesh",
}
PHYSICS_LABEL = "Experimental V2 · no learned history"
REPAIR_VARIANTS = {
    "v1": ("repair", "V1 · tracked mesh repair"),
    "input": ("repair-combined", "V1 · timestamped input + tracked mesh repair"),
}
TRACK_VARIANTS = {
    "v1": ("v1", "mesh"),
    "input": ("input", "combined"),
    "physics": ("physics",),
}
SCALE_M = 0.00001
ATTACHMENT_M = 0.035
LOCAL_ATTACHMENT_MAX_M = 0.045
MAX_EDGE_STRAIN = 0.5
CHEST_PROXY_SLOPE = 0.20
PLANE_TOLERANCE_M = 1e-9
SIDES = ("L", "R")
EXACT, PARTIAL, HELD = range(3)
TRACKING_STATUS = {"exact": EXACT, "partial": PARTIAL, "held": HELD}


class Motion(NamedTuple):
    timestamps_s: np.ndarray
    drives: dict
    arms: np.ndarray
    score_from: int = 0
    reference: Optional[Case] = None
    stop_s: Optional[float] = None


def ease(x):
    u = np.clip(x, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def poses(name, t):
    hz = {"synthetic": 2, "walk": 1.7, "run": 2.8, "stop": 2.8, "turn": 1.5}[name]
    strength = {"synthetic": .8, "walk": .35, "run": .8, "stop": .8, "turn": .25}[name]
    a = 2 * np.pi * hz * t
    level = strength * ease((t - .15) / .45)
    if name == "stop":
        level *= 1 - ease((t - 1.2) / .3)
    yaw = .12 * level * np.sin(a / 2)
    if name == "turn":
        yaw += .7 * ease((t - .55) / .55)
    pos = np.column_stack((.013 * level * np.sin(a / 2), .018 * level * np.sin(a),
                           .008 * level * np.cos(a + .6)))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.zeros((len(t), 3, 3))
    rot[:, 0, 0] = rot[:, 2, 2] = c
    rot[:, 0, 2], rot[:, 2, 0], rot[:, 1, 1] = s, -s, 1
    return pos, rot, level * .35 * np.sin(a / 2)


def motion(name):
    if name in ARCHIVE:
        case = load_case(ARCHIVE[name])
        return Motion(np.asarray(case.timestamps_s), {"v1": np.asarray(case.drives)}, np.asarray(case.arms),
                      case.score_from, case)
    duration = 2.8 if name == "stop" else 1.6
    times = np.arange(round(duration / DT) + 1) * DT
    raw = times[0] + np.arange(4 * (len(times) - 1) + 1) * (DT / 4)
    raw[1:-1] += .0009 * np.sin(2 * np.pi * np.arange(1, len(raw) - 1) / 7)
    position, rotation, arms = poses(name, times)
    raw_position, raw_rotation, _ = poses(name, raw)
    base = naturust.drive_from_poses(position, rotation, 1 / DT)
    out_times, improved = naturust.drive_from_timed_poses(raw, raw_position, raw_rotation, 1 / DT, cutoff_hz=10)
    if not np.allclose(out_times, times, rtol=0, atol=1e-12):
        raise ValueError("V1 and timestamped input produced different time grids")
    initial = np.asarray(naturust.AT_REST).reshape(1, -1)
    drives = {key: np.concatenate((initial, np.asarray(values)[1:]))
              for key, values in (("v1", base), ("input", improved))}
    return Motion(times, drives, arms,
                  stop_s=1.5 if name == "stop" else None)


class Rig(NamedTuple):
    model: naturust.SwayModel
    vertices: np.ndarray
    points: np.ndarray
    legacy: naturust.VertexMap
    weights_at_points: np.ndarray
    mesh: naturust.VertexMapAdvanced
    edges: np.ndarray
    edge_lengths: np.ndarray
    triangles: np.ndarray
    face_normals: np.ndarray
    collision_plane: tuple[float, float, float, float]
    pin_bounds: PinStrainBounds


def setup(volume, condition, side, steps, *, local_attachment=False):
    model = naturust.SwayModel(volume, condition, adult=True, side=side)
    surf = surface(model.rest, steps)
    _, cols = surf.shape
    first, second = surf.vertices[:cols], surf.vertices[cols:2*cols]
    outward = first - second
    width = ATTACHMENT_M
    if local_attachment:
        start, full = (surf.points[naturust.POINTS.index(name)] % cols for name in ("U3", "U4"))
        ramp = np.clip((np.arange(cols) - start) / (full - start), 0, 1)
        width = (ATTACHMENT_M + (LOCAL_ATTACHMENT_MAX_M - ATTACHMENT_M) * ramp)[:, None]
    attachment = first + width * outward / np.linalg.norm(outward, axis=1, keepdims=True)
    vertices = np.concatenate((attachment, surf.vertices))
    points = surf.points + cols
    quads = np.concatenate((
        np.column_stack((np.arange(cols - 1), np.arange(cols, 2 * cols - 1),
                         np.arange(cols + 1, 2 * cols), np.arange(1, cols))),
        surf.quads + cols,
    ))
    triangles = np.concatenate((quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]))
    edges = np.unique(np.sort(np.concatenate((triangles[:, :2], triangles[:, 1:], triangles[:, ::2])), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    faces = normals(vertices, triangles)
    lateral_slope = CHEST_PROXY_SLOPE if side == "L" else -CHEST_PROXY_SLOPE
    collision_plane = (lateral_slope, 0.0, 1.0, 0.0)
    legacy = naturust.VertexMap(vertices, model.rest["N3"], model.rest, spread=SPREAD, reach=REACH)
    weights = np.zeros((19, 19))
    for row, vertex in enumerate(points):
        for landmark, weight in legacy.weights(int(vertex)).items():
            weights[row, naturust.POINTS.index(landmark)] = weight
    fixed = np.arange(len(vertices)) < cols
    mesh = naturust.VertexMapAdvanced(vertices, triangles, fixed, points, max_edge_strain=MAX_EDGE_STRAIN,
                                      collision_plane=collision_plane)
    pin_bounds = pin_strain_bounds(vertices, edges, points, np.flatnonzero(fixed), MAX_EDGE_STRAIN)
    return Rig(model, vertices, points, legacy, weights, mesh, edges, lengths, triangles, faces,
               collision_plane, pin_bounds)


def normals(vertices, triangles):
    a, b, c = np.moveaxis(vertices[..., triangles, :], -2, 0)
    return np.cross(b - a, c - a)


def proxy_penetration(positions, plane):
    normal = np.asarray(plane[:3])
    threshold = plane[3] - PLANE_TOLERANCE_M * np.linalg.norm(normal)
    return positions @ normal < threshold


def simulate(rig, data, source, model=None):
    data_drives = data.drives[source]
    times = data.timestamps_s
    if not (np.isfinite(times).all() and np.all(np.diff(times) > 0) and
            np.isfinite(data_drives).all() and np.isfinite(data.arms).all()):
        raise ValueError("drive and timestamps must be finite, with strictly increasing timestamps")
    model = rig.model if model is None else model
    model.reset()
    dt = data.reference.dt_s if data.reference else DT
    landmarks = model.run(dt, data_drives, data.arms)
    if not np.isfinite(landmarks).all():
        raise ValueError("non-finite simulated landmark")
    return landmarks


def gauss(rig, landmarks):
    rhs = np.moveaxis(landmarks, 1, 0).reshape(19, -1)
    adjusted = np.linalg.solve(rig.weights_at_points, rhs).reshape(19, -1, 3).transpose(1, 0, 2)
    offsets = np.asarray([rig.legacy.apply(row) for row in adjusted])
    moving = rig.vertices + offsets
    current = np.linalg.norm(moving[:, rig.edges[:, 1]] - moving[:, rig.edges[:, 0]], axis=2)
    strain = np.max(np.abs(current / rig.edge_lengths - 1), axis=1)
    inverted = np.sum(np.einsum("nqc,qc->nq", normals(moving, rig.triangles), rig.face_normals) <= 0, axis=1)
    penetrating = np.sum(proxy_penetration(moving, rig.collision_plane), axis=1)
    return offsets, [{"max_edge_strain": float(value), "inverted_triangles": int(inversion),
                      "penetrating_vertices": int(penetration), "rejection": None}
                     for value, inversion, penetration in zip(strain, inverted, penetrating)]


def constrained(rig, landmarks):
    current = np.zeros_like(rig.vertices)
    offsets, diagnostics = [], []
    for landmark in landmarks:
        try:
            points, _, diagnostic = rig.mesh.apply(landmark)
        except naturust.MeshFrameError as error:
            diagnostic = {**(error.diagnostics or {}), "rejection": str(error)}
        else:
            current = np.asarray(points) - rig.vertices
            diagnostic = {**diagnostic, "rejection": None}
        offsets.append(current)
        diagnostics.append(diagnostic)
    return np.asarray(offsets), diagnostics


def tracked(rig, landmarks, max_recovery_step_m):
    tracker = rig.mesh.tracker(max_recovery_step_m=max_recovery_step_m)
    offsets, diagnostics = [], []
    for landmark in landmarks:
        positions, _, diagnostic = tracker.step(landmark)
        offsets.append(positions - rig.vertices)
        diagnostics.append(diagnostic)
    return np.asarray(offsets), diagnostics


def quantize(values):
    limits = np.iinfo(np.int16)
    rounded = np.round(values / SCALE_M)
    if not np.isfinite(rounded).all() or rounded.min() < limits.min or rounded.max() > limits.max:
        raise ValueError("display displacement exceeds the finite 16-bit range")
    return rounded.astype("<i2")


def pack_int16(frames):
    raw = np.stack(frames).astype("<i2", copy=False).tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=1, mtime=0)).decode("ascii")


def shown_frames(times, start):
    stride = max(1, round(1 / (40 * float(times[1] - times[0]))))
    return np.unique(np.r_[np.arange(start, len(times), stride), len(times) - 1])


def longest_hold(rejected):
    return longest_run(rejected)[1]


def longest_run(rejected):
    start = longest = current = 0
    for i, held in enumerate(rejected):
        current = current + 1 if held else 0
        if current > longest:
            longest = current
            start = i - current + 1
    return start, longest


def record_longest_run(records, variant, mask, times, model, side):
    start, frames = longest_run(mask)
    previous = records.get(variant)
    if frames and (previous is None or frames > previous["frames"]):
        end = start + frames - 1
        records[variant] = {
            "frames": frames, "model_index": model, "side": SIDES[side],
            "first_display_frame": start, "last_display_frame": end,
            "first_time_s": float(times[start]), "last_time_s": float(times[end]),
        }
    return frames


def reference_data(data, shown):
    case = data.reference
    if case is None or case.quality != "ok":
        return None
    return {
        "case_id": case.id, "split": case.split,
        "quality": case.quality, "period_s": case.period_s, "landmarks_m": np.asarray(case.reference_m).tolist(),
        "display_m": np.asarray(case.reference_m)[shown - data.score_from].tolist(),
    }


def evaluate_case(name, rigs, instances, profile, physics_models=None, *, data=None, label=None,
                  provenance=None, mesh_repair=False, max_recovery_step_m=None):
    custom_motion = data is not None
    if data is None:
        data = motion(name)
    times = data.timestamps_s
    shown = shown_frames(times, data.score_from)
    reference = reference_data(data, shown)
    score_times = data.reference.scored_timestamps_s if data.reference else times
    driver = data.drives["v1"][data.score_from:, :3]
    results, live = {}, {}
    rejection_reasons = {}
    hold_runs = {}
    miss_runs = {}
    longest_held, longest_missed, pin_categories = {}, {}, {}
    displayed_times = times[shown]
    peak = 0.0
    sources = tuple(data.drives)
    if physics_models is not None:
        sources += ("physics",)
    for source in sources:
        variants = TRACK_VARIANTS[source]
        if mesh_repair and source in REPAIR_VARIANTS:
            repair_variant, _ = REPAIR_VARIANTS[source]
            variants = (*variants, repair_variant)
        else:
            repair_variant = None
        track = []
        for variant in variants:
            results[variant] = {
                "mesh": [], "source": source, "rejections": np.zeros(len(shown), dtype=int),
                "first_rejections": np.zeros((len(shown), len(SIDES)), dtype=bool),
                "landmark_proxy_conflicts": np.zeros(len(shown), dtype=int),
                "first_landmark_proxy_conflicts": np.zeros((len(shown), len(SIDES)), dtype=int),
                "pin_strain_conflicts": np.zeros(len(shown), dtype=int),
                "first_pin_strain_conflicts": np.zeros((len(shown), len(SIDES)), dtype=int),
            }
            rejection_reasons[variant] = Counter()
            hold_runs[variant] = 0
            if mesh_repair:
                results[variant].update(
                    states=[], partials=np.zeros(len(shown), dtype=int),
                    first_partials=np.zeros((len(shown), len(SIDES)), dtype=bool),
                    incompatible=np.zeros(len(shown), dtype=int),
                )
                miss_runs[variant] = 0
            if variant == repair_variant:
                results[variant]["recovery"] = []
                pin_categories[variant] = Counter({"stretch": 0, "compression": 0, "plane_vertex": 0})
        for i, pair in enumerate(rigs):
            groups = {variant: [] for variant in variants}
            states = {variant: [] for variant in variants} if mesh_repair else None
            recovery = []
            markers = []
            for s, rig in enumerate(pair):
                start = perf_counter()
                if source == "physics":
                    landmarks = simulate(rig, data, "v1", physics_models[i][s])
                else:
                    landmarks = simulate(rig, data, source)
                profile["model_s"][source] += perf_counter() - start
                sampled = landmarks[shown]
                markers.append(quantize(sampled))
                targets = rig.vertices[rig.points] + sampled
                proxy_conflicts = np.sum(proxy_penetration(targets, rig.collision_plane), axis=1)
                pin_conflicts = rig.pin_bounds.conflicts(targets)
                stop = None
                if data.stop_s is not None and i == s == 0:
                    stats = compare_trajectories(times, landmarks, landmarks, stop_s=data.stop_s)
                    stop = stats["points"]["N3"]["candidate"]["stop"]
                for variant in variants:
                    mapping = constrained if variant in ("mesh", "combined") else gauss
                    repairing = variant == repair_variant
                    result = results[variant]
                    start = perf_counter()
                    if repairing:
                        offsets, diagnostics = tracked(rig, sampled, max_recovery_step_m)
                    else:
                        offsets, diagnostics = mapping(rig, sampled)
                    profile["mesh_s"][variant] += perf_counter() - start
                    peak = max(peak, float(np.linalg.norm(offsets, axis=2).max()))
                    groups[variant].append(quantize(offsets))
                    reasons = [d["rejection"] for d in diagnostics]
                    if repairing:
                        status = np.array([TRACKING_STATUS[d["status"]] for d in diagnostics])
                        recovery.append([d["recovery_limited"] for d in diagnostics])
                    else:
                        status = np.where([bool(reason) for reason in reasons], HELD, EXACT)
                    rejected = status == HELD
                    weight = int(instances[i])
                    result["rejections"] += weight * rejected
                    result["landmark_proxy_conflicts"] += weight * (proxy_conflicts > 0)
                    hold_length = (record_longest_run(longest_held, variant, rejected, displayed_times, i, s)
                                   if mesh_repair else longest_hold(rejected))
                    hold_runs[variant] = max(hold_runs[variant], hold_length)
                    if repairing or mapping is constrained:
                        result["pin_strain_conflicts"] += weight * (pin_conflicts > 0)
                    for frame, (reason, held) in enumerate(zip(reasons, rejected)):
                        if held:
                            recovery_limited = repairing and diagnostics[frame]["recovery_limited"]
                            cause = "recovery step limited" if recovery_limited else reason
                            rejection_reasons[variant][cause or "held"] += weight
                    if mesh_repair:
                        states[variant].append(status)
                        partial = status == PARTIAL
                        result["partials"] += weight * partial
                        miss_length = record_longest_run(longest_missed, variant, status != EXACT, displayed_times, i, s)
                        miss_runs[variant] = max(miss_runs[variant], miss_length)
                        if i == 0:
                            result["first_partials"][:, s] = partial
                        if repairing:
                            incompatible = np.asarray([d["incompatible_pins"] for d in diagnostics])
                            for category in pin_categories[variant]:
                                pin_categories[variant][category] += weight * sum(
                                    d["pin_conflicts"][category] is not None for d in diagnostics
                                )
                            result["incompatible"] += weight * incompatible
                    if i == 0:
                        result["first_rejections"][:, s] = rejected
                        result["first_landmark_proxy_conflicts"][:, s] = proxy_conflicts
                        if repairing or mapping is constrained:
                            result["first_pin_strain_conflicts"][:, s] = pin_conflicts
                    if i == s == 0:
                        result["diagnostics"] = diagnostics
                        result["stop"] = stop
                        result["landmarks_m"] = sampled.tolist()
                        if repairing or (mesh_repair and mapping is constrained):
                            result["surface_landmarks_m"] = offsets[:, rig.points].tolist()
                        if repairing:
                            result["baseline"] = "combined" if source == "input" else "mesh"
                        if reference:
                            result["score_landmarks_m"] = landmarks[data.score_from:].tolist()
                            result["metrics"] = compare_trajectories(
                                score_times, landmarks[data.score_from:], data.reference.reference_m,
                                driver_mps2=driver, period_s=data.reference.period_s,
                            )
            for variant, offsets in groups.items():
                results[variant]["mesh"].append(np.stack(offsets, axis=1))
                if mesh_repair:
                    results[variant]["states"].append(np.stack(states[variant], axis=1))
                if variant == repair_variant:
                    results[variant]["recovery"].append(np.stack(recovery, axis=1))
            track.append(np.stack(markers, axis=1))
        live[source] = pack_int16(track)
    for repair_variant, _ in REPAIR_VARIANTS.values():
        if repair_variant in results:
            result = results[repair_variant]
            results[result["baseline"]]["incompatible"] = result["incompatible"]
    for result in results.values():
        result["displacement"] = pack_int16(result.pop("mesh"))
        result["rejections"] = result["rejections"].tolist()
        result["first_rejections"] = result["first_rejections"].tolist()
        result["landmark_proxy_conflicts"] = result["landmark_proxy_conflicts"].tolist()
        result["first_landmark_proxy_conflicts"] = result["first_landmark_proxy_conflicts"].tolist()
        result["pin_strain_conflicts"] = result["pin_strain_conflicts"].tolist()
        result["first_pin_strain_conflicts"] = result["first_pin_strain_conflicts"].tolist()
        if mesh_repair:
            result["statuses"] = pack_int16(result.pop("states"))
            for key in ("partials", "first_partials", "incompatible"):
                result[key] = result[key].tolist()
        if "recovery" in result:
            result["recovery_limited"] = pack_int16(result.pop("recovery"))
    profile["rejected_side_frames_by_reason"][name] = rejection_reasons
    profile["max_consecutive_held_frames"][name] = hold_runs
    if mesh_repair:
        profile["max_consecutive_full_target_missed_frames"][name] = miss_runs
        profile["longest_held_intervals"][name] = longest_held
        profile["longest_full_target_missed_intervals"][name] = longest_missed
        profile["pin_conflict_side_frames_by_category"][name] = pin_categories
    return {
        "label": label or SCENARIOS.get(name, name),
        "provenance": provenance or ("Archived FEM and chest drive" if data.reference else "Synthetic pose"),
        "custom_motion": custom_motion,
        "time_s": times[shown].tolist(), "score_time_s": score_times.tolist(),
        "score_driver_mps2": driver.tolist(), "stop_s": data.stop_s,
        "reference": reference, "reference_quality": data.reference.quality if data.reference else None,
        "variants": results, "landmark_displacement": live,
    }, peak


def page(people, scenarios, experimental_v2=False, *, motions=None, provenance=None, scenario_labels=None,
         mesh_repair=False, max_recovery_step_m=None, local_attachment=False):
    start = perf_counter()
    cases = list(dict.fromkeys([(400.0, "none"), *(person(i)[:2] for i in range(people - 1))]))
    steps = FINE if people <= 16 else COARSE
    rigs = [[setup(volume, condition, side, steps, local_attachment=local_attachment) for side in SIDES]
            for volume, condition in cases]
    labels = VARIANTS
    sources = ("v1", "input")
    physics_models = None
    if experimental_v2:
        labels = {**VARIANTS, "physics": PHYSICS_LABEL}
        sources += ("physics",)
        physics_models = [[naturust.BiomechanicsV2(volume, condition, adult=True, side=side) for side in SIDES]
                          for volume, condition in cases]
    if mesh_repair:
        labels = {**labels, **dict(REPAIR_VARIANTS.values())}
    profile = {
        "setup_s": perf_counter() - start,
        "map_storage_bytes": sum(rig.mesh.storage_bytes for pair in rigs for rig in pair),
        "model_s": dict.fromkeys(sources, 0.0),
        "mesh_s": dict.fromkeys(labels, 0.0),
        "rejected_side_frames_by_reason": {},
        "max_consecutive_held_frames": {},
    }
    shown = [i % len(cases) for i in range(people)]
    instances = np.bincount(shown)
    if mesh_repair:
        for key in ("max_consecutive_full_target_missed_frames", "longest_held_intervals",
                    "longest_full_target_missed_intervals", "pin_conflict_side_frames_by_category"):
            profile[key] = {}
    profiles = {name: evaluate_case(
        name, rigs, instances, profile, physics_models, data=(motions or {}).get(name),
        label=(scenario_labels or {}).get(name), provenance=(provenance or {}).get(name),
        mesh_repair=mesh_repair, max_recovery_step_m=max_recovery_step_m,
    ) for name in scenarios}
    data = {
        "people": shown, "shape": [steps[0] + 2, 4 * steps[1] + 1], "scale_m": SCALE_M,
        "legend_mm": nice_ceiling_mm(max(peak for _, peak in profiles.values())),
        "points": rigs[0][0].points.tolist(),
        "collision_planes": [rig.collision_plane for rig in rigs[0]],
        "landmarks": list(naturust.POINTS), "variants": labels,
        "models": [{"label": f"{volume:g} mL, {condition}",
                    "rest": [encode(rig.vertices, "<f4") for rig in pair]}
                   for (volume, condition), pair in zip(cases, rigs)],
        "scenarios": {name: payload for name, (payload, _) in profiles.items()},
    }
    text = (TEMPLATE_PATH.read_text(encoding="utf-8")
            .replace("__RENDERER__", RENDERER_PATH.read_text(encoding="utf-8"))
            .replace("__SCRIPT__", SCRIPT_PATH.read_text(encoding="utf-8"))
            .replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")))
    profile["rejected_side_frames"] = {
        name: {key: sum(value["rejections"]) for key, value in case["variants"].items()}
        for name, (case, _) in profiles.items()
    }
    profile["landmark_proxy_conflict_side_frames"] = {
        name: {key: sum(value["landmark_proxy_conflicts"]) for key, value in case["variants"].items()}
        for name, (case, _) in profiles.items()
    }
    profile["pin_strain_conflict_side_frames"] = {
        name: {key: sum(value["pin_strain_conflicts"]) for key, value in case["variants"].items()}
        for name, (case, _) in profiles.items()
    }
    if mesh_repair:
        for scenario in ("longest_held_intervals", "longest_full_target_missed_intervals"):
            for variants in profile[scenario].values():
                for interval in variants.values():
                    interval["volume_ml"], interval["condition"] = cases[interval["model_index"]]
        profile["partial_side_frames"] = {
            name: {key: sum(value["partials"]) for key, value in case["variants"].items()}
            for name, (case, _) in profiles.items()
        }
        profile["full_target_missed_side_frames"] = {
            name: {key: sum(value["partials"]) + sum(value["rejections"]) for key, value in case["variants"].items()}
            for name, (case, _) in profiles.items()
        }
        profile["tracked_incompatible_side_frames"] = {
            name: {key: sum(value["incompatible"]) for key, value in case["variants"].items()}
            for name, (case, _) in profiles.items()
        }
    profile.update(total_s=perf_counter() - start, bytes=len(text.encode("utf-8")),
                   people=people, unique_models=len(cases), vertices_per_side=len(rigs[0][0].vertices),
                   scenarios=list(scenarios), attachment_m=ATTACHMENT_M,
                   attachment_max_m=LOCAL_ATTACHMENT_MAX_M if local_attachment else ATTACHMENT_M)
    return text, profile
