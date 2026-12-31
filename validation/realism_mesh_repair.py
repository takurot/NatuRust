"""Compare bounded edge projection on the 100-person display grid."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import naturust
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import mesh_compare as viewer
from tools.mesh_constraints import shortest_distances


def open_weights(rig, fixed):
    """Reproduce the open-grid interpolant so rejected trials have starting positions."""
    graph = [[] for _ in rig.vertices]
    for (a, b), length in zip(rig.edges, rig.edge_lengths):
        graph[a].append((b, length))
        graph[b].append((a, length))
    landmarks = np.stack([shortest_distances(graph, seed) for seed in rig.points], axis=1)
    fixed_distance = np.min([shortest_distances(graph, seed) for seed in np.flatnonzero(fixed)], axis=0)
    free = ~fixed.copy()
    free[rig.points] = False
    distances = np.column_stack((landmarks[free], fixed_distance[free]))
    inverse_square = (distances.min(axis=1)[:, None] / distances) ** 2
    weights = np.zeros_like(landmarks)
    weights[rig.points] = np.eye(len(rig.points))
    weights[free] = inverse_square[:, :-1] / inverse_square.sum(axis=1)[:, None]
    return weights


def project(rig, positions, pinned):
    a, b = rig.edges.T
    mobile = ~pinned
    move_a = mobile[a].astype(float)
    move_b = mobile[b].astype(float)
    divisor = np.maximum(move_a + move_b, 1.)
    low, high = .55 * rig.edge_lengths, 1.45 * rig.edge_lengths
    for _ in range(32):
        vectors = positions[b] - positions[a]
        lengths = np.linalg.norm(vectors, axis=1)
        error = lengths - np.clip(lengths, low, high)
        active = abs(error) > 1e-9
        delta = vectors * (error / np.maximum(lengths * divisor, 1e-12))[:, None]
        shifts = np.zeros_like(positions)
        count = np.zeros(len(positions))
        np.add.at(shifts, a, delta * move_a[:, None])
        np.add.at(shifts, b, -delta * move_b[:, None])
        np.add.at(count, a, active)
        np.add.at(count, b, active)
        positions = positions + shifts / np.maximum(count, 1.)[:, None]
    return positions


def rejection(rig, positions, fixed):
    if viewer.proxy_penetration(positions, rig.collision_plane).any():
        return "proxy"
    a, b = rig.edges.T
    strain = abs(np.linalg.norm(positions[b] - positions[a], axis=1) / rig.edge_lengths - 1)
    if (strain > viewer.MAX_EDGE_STRAIN).any():
        return "strain"
    faces = viewer.normals(positions, rig.triangles)
    if (np.einsum("qc,qc->q", faces, rig.face_normals) <= 0).any():
        return "orientation"
    try:
        naturust.VertexMapAdvanced(positions, rig.triangles, fixed, rig.points, collision_plane=rig.collision_plane)
    except ValueError as exc:
        return str(exc)
    return None


def evaluate():
    bodies = list(dict.fromkeys([(400., "none"), *(viewer.person(i)[:2] for i in range(99))]))
    weight = np.bincount(np.arange(100) % len(bodies))
    report = {}
    for name in ("run-unseen", "run-fitted", "run", "stop"):
        data = viewer.motion(name)
        shown = viewer.shown_frames(data.timestamps_s, data.score_from)
        counts, failures = Counter(), Counter()
        for (volume, condition), copies in zip(bodies, weight):
            copies = int(copies)
            for side in viewer.SIDES:
                rig = viewer.setup(volume, condition, side, viewer.COARSE)
                fixed = np.arange(len(rig.vertices)) < 4 * viewer.COARSE[1] + 1
                pinned = fixed.copy()
                pinned[rig.points] = True
                sampled = viewer.simulate(rig, data, "v1")[shown]
                original, diagnostics = viewer.constrained(rig, sampled)
                accepted = np.array([not row["rejection"] for row in diagnostics])
                offsets = open_weights(rig, fixed) @ sampled
                np.testing.assert_allclose(original[accepted], offsets[accepted], atol=1e-12)
                impossible = rig.pin_bounds.conflicts(rig.vertices[rig.points] + sampled) > 0
                if np.any(impossible & accepted):
                    raise ValueError("a displayed mesh violated the pin-distance bound")
                counts["initial_holds"] += copies * int(np.count_nonzero(~accepted))
                counts["incompatible_pins"] += copies * int(np.count_nonzero(impossible))
                trials = ~accepted & ~impossible
                for offset, targets in zip(offsets[trials], sampled[trials]):
                    counts["attempts"] += copies
                    corrected = project(rig, rig.vertices + offset, pinned)
                    np.testing.assert_allclose(corrected[rig.points], rig.vertices[rig.points] + targets, atol=1e-12)
                    np.testing.assert_array_equal(corrected[fixed], rig.vertices[fixed])
                    reason = rejection(rig, corrected, fixed)
                    if reason:
                        failures[reason] += copies
                    else:
                        counts["recovered"] += copies
        report[name] = dict(side_frames=200 * len(shown), counts=dict(counts), failures=dict(failures))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(evaluate(), indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
