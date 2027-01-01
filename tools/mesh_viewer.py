"""Write one self-contained page that plays the surface mesh of one person or of a crowd.

python tools/mesh_viewer.py --adult [--people 64] [-o mesh.html]

The surface is an interpolation through the 19 points of SwayModel, not an FEM mesh (SPEC 12).
"""
import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

import naturust

FPS, HZ, LOOP_FRAMES = 60, 2.5, 24
DT = 1 / FPS
WARMUP_LOOPS = 20
PHASE_STEP = 0.2
MAX_PEOPLE = 120
DEFAULT_PEOPLE = 64
SPREAD, REACH = 0.018, 0.5
COLUMNS = (("T1", "U1", "M1", "N1"), ("T2", "U2", "M2", "N2", "B2"), ("U3", "M3", "N3", "B3"),
           ("U4", "M4", "N4"), ("U5", "M5", "N5"))
FINE, COARSE = (24, 4), (12, 3)  # (rows, columns between point columns); rows must be a multiple of 12
FINE_UP_TO = 16
AVOID_COLUMN_MULTIPLES = (len(naturust.VOLUMES_ML), len(naturust.CONDITIONS))
TEMPLATE_PATH = Path(__file__).with_name("mesh_viewer.html")
RENDERER_PATH = Path(__file__).with_name("mesh_render.js")
TEMPLATE = TEMPLATE_PATH.read_text(encoding="utf-8")


class Surface(NamedTuple):
    vertices: np.ndarray  # (rows * columns, 3), row-major, metres
    quads: np.ndarray     # (Q, 4) vertex indices around each grid cell
    points: np.ndarray    # (19,) vertex index of each point, in POINTS order
    shape: tuple          # (rows, columns)


def person(i):
    """Volume, condition and phase in frames.

    Volume follows i mod 9 and condition i mod 4, so the first 36 people are the 36 cases, and in a grid whose column
    count is not a multiple of 9 or 4, neighbours across and down differ in both. The first person is 743.54 mL
    without support, the case the FEM tuning used.
    """
    volumes, conditions = naturust.VOLUMES_ML, naturust.CONDITIONS
    return volumes[(i + 6) % len(volumes)], conditions[i % len(conditions)], i * PHASE_STEP


def mesh_steps(people):
    """The fine grid when cells are large enough to show it; a crowd gets a grid that stays legible when small."""
    return FINE if people <= FINE_UP_TO else COARSE


def pose(t):
    """examples/bounce.py at frame t, which may be fractional."""
    a = 2 * math.pi * HZ * t / FPS
    yaw = 0.10 * math.sin(a)
    rotation = [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]
    return (0.0, 1.19 + 0.04 * math.cos(a), 0.0), rotation, naturust.arm_swing(20 * math.sin(a), -20 * math.sin(a))


def person_input(phase):
    """Drives and arm swings for the warm-up loops followed by the loop that is shown."""
    positions, rotations, arms = zip(*(pose(f + phase) for f in range(LOOP_FRAMES)))
    drives = np.array(naturust.drive_from_poses(positions, rotations, FPS, loop=True), dtype=float)
    repeat = WARMUP_LOOPS + 1
    return np.tile(drives, (repeat, 1)), np.tile(np.array(arms, dtype=float), repeat)


def spline_weights(knots, ts):
    """Rows of linear weights: a cubic Hermite spline through values at knots, evaluated at ts.

    The slope at a knot is the difference of its neighbours (one-sided at the ends), as in a Catmull-Rom spline.
    This overshoots less than a natural spline, which folded the mesh near T1. At a knot the row is exactly one 1
    and zeros, so the spline passes through the values bit for bit.
    """
    n, h = len(knots), np.diff(knots)
    slope = np.zeros((n, n))
    slope[0, :2] = -1 / h[0], 1 / h[0]
    slope[-1, -2:] = -1 / h[-1], 1 / h[-1]
    for k in range(1, n - 1):
        slope[k, k - 1], slope[k, k + 1] = -1 / (h[k - 1] + h[k]), 1 / (h[k - 1] + h[k])
    weights = np.zeros((len(ts), n))
    for row, t in enumerate(ts):
        k = min(int(np.searchsorted(knots, t, side="right")) - 1, n - 2)
        u = (t - knots[k]) / h[k]
        weights[row] = h[k] * ((u * u * u - 2 * u * u + u) * slope[k] + (u * u * u - u * u) * slope[k + 1])
        weights[row, k] += 2 * u * u * u - 3 * u * u + 1
        weights[row, k + 1] += 3 * u * u - 2 * u * u * u
    return weights


def grid_shape(steps):
    return steps[0] + 1, steps[1] * (len(COLUMNS) - 1) + 1


def surface(rest, steps=FINE):
    """Cubic splines down each column of points, then across the columns at every row."""
    row_steps, column_steps = steps
    rows, columns = grid_shape(steps)
    along = np.arange(rows) / row_steps
    curves, points = [], {}
    for c, names in enumerate(COLUMNS):
        nodes = [k * row_steps // (len(names) - 1) for k in range(len(names))]
        values = np.array([rest[name] for name in names])
        curves.append(spline_weights(np.array(nodes) / row_steps, along) @ values)
        points.update({name: node * columns + c * column_steps for name, node in zip(names, nodes)})
    across = spline_weights(np.arange(len(COLUMNS)) / (len(COLUMNS) - 1), np.arange(columns) / (columns - 1))
    stacked = np.stack(curves, axis=1)  # (rows, len(COLUMNS), 3)
    vertices = np.einsum("ic,rcx->rix", across, stacked).reshape(-1, 3)
    corner = np.arange(rows * columns).reshape(rows, columns)[:-1, :-1].ravel()
    quads = np.stack([corner, corner + columns, corner + columns + 1, corner + 1], axis=1)
    return Surface(vertices, quads, np.array([points[name] for name in naturust.POINTS]), (rows, columns))


def fold_count(surf, vertices):
    """Quads whose two triangles face apart, or that face apart from a neighbour: folds and crossings."""
    v = vertices[surf.quads]
    first = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    second = np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0])
    crossed = np.einsum("qx,qx->q", first, second) <= 0
    normal = (first + second).reshape(surf.shape[0] - 1, surf.shape[1] - 1, 3)
    down = np.einsum("rcx,rcx->rc", normal[1:], normal[:-1]) <= 0
    side = np.einsum("rcx,rcx->rc", normal[:, 1:], normal[:, :-1]) <= 0
    return int(crossed.sum() + down.sum() + side.sum())


def side_frames(model, drives, arms, keep=None, steps=FINE):
    """The surface of one side and its vertex displacement at every frame, or at the last `keep`, in metres.

    VertexMap blends the 19 displacements with Gaussian weights. The displacements are first solved through the
    weights at the 19 point vertices, so the surface passes exactly through every computed point.
    """
    surf = surface(model.rest, steps)
    vertex_map = naturust.VertexMap(surf.vertices, model.rest["N3"], model.rest, spread=SPREAD, reach=REACH)
    at_points = np.zeros((19, 19))
    for row, vertex in enumerate(surf.points):
        for name, w in vertex_map.weights(int(vertex)).items():
            at_points[row, naturust.POINTS.index(name)] = w
    displacements = model.run(DT, drives, arms)[-keep if keep else 0:]
    frames = np.stack([vertex_map.apply(np.linalg.solve(at_points, d)) for d in displacements])
    return surf, frames


def simulate(people, keep=None, steps=None):
    steps = steps or mesh_steps(people)
    crowd = []
    for i in range(people):
        volume, condition, phase = person(i)
        drives, arms = person_input(phase)
        sides = {}
        for side, key in (("L", "left"), ("R", "right")):
            model = naturust.SwayModel(volume, condition, adult=True, side=side)
            sides[key] = side_frames(model, drives, arms, keep, steps)
        crowd.append((f"{volume:g} mL, {condition}", sides))
    return crowd


def encode(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def nice_ceiling_mm(value_m):
    mm = 1000 * value_m
    step = 10 if mm > 20 else 5 if mm > 5 else 1
    return max(step, step * math.ceil(mm / step))


def page(crowd):
    shown = [{key: (surf, frames[-LOOP_FRAMES:]) for key, (surf, frames) in sides.items()} for _, sides in crowd]
    largest = max(np.abs(frames).max() for sides in shown for _, frames in sides.values())
    magnitude = max(np.linalg.norm(frames, axis=2).max() for sides in shown for _, frames in sides.values())
    scale = max(float(largest), 1e-9) / 32767
    first = shown[0]["left"][0]
    data = {
        "frames": LOOP_FRAMES, "fps": FPS, "avoid_column_multiples": list(AVOID_COLUMN_MULTIPLES),
        "scale_m": scale, "legend_mm": nice_ceiling_mm(magnitude),
        "shape": list(first.shape), "points": first.points.tolist(),
        "people": [{"label": label, **{key: {"rest": encode(surf.vertices, "<f4"),
                                             "frames": encode(np.round(frames / scale), "<i2")}
                                       for key, (surf, frames) in sides.items()}}
                   for (label, _), sides in zip(crowd, shown)],
    }
    return (TEMPLATE.replace("__SPREAD_MM__", f"{1000 * SPREAD:g}")
            .replace("__PHASE_STEP__", f"{PHASE_STEP:g}")
            .replace("__RENDERER__", RENDERER_PATH.read_text(encoding="utf-8"))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))


def count(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if not 1 <= value <= MAX_PEOPLE:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_PEOPLE}, got {value}")
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="mesh_viewer.py", allow_abbrev=False,
                                     description="Write a page that plays the surface mesh of one person or a crowd.")
    parser.add_argument("--adult", action="store_true", help="state that every body is an adult (required)")
    parser.add_argument("--people", type=count,
                        help=f"1 to {MAX_PEOPLE} (default {DEFAULT_PEOPLE}, or 1 with --compare)")
    parser.add_argument("--compare", action="store_true", help="export the experimental synchronized comparison")
    parser.add_argument("--experimental-v2", action="store_true", help="include experimental V2 physics in --compare")
    parser.add_argument("--mesh-repair", action="store_true", help="compare the experimental Rust mesh tracker")
    parser.add_argument("--local-attachment", action="store_true",
                        help="widen the attachment band from 35 to 45 mm near U4 and U5")
    parser.add_argument("--mesh-recovery-step-mm", type=float,
                        help="maximum vertex displacement per tracked recovery frame in millimetres")
    parser.add_argument("--scenario", action="append", help="include a scenario in the comparison (repeatable)")
    parser.add_argument("--profile", action="store_true", help="print comparison export timings as JSON")
    parser.add_argument("-o", "--output", type=Path, default=Path("mesh.html"))
    args = parser.parse_args(argv)
    if not args.adult:
        parser.error("--adult is required: the model is only for adult bodies")
    source = Path(__file__)
    assets = (TEMPLATE_PATH, RENDERER_PATH, source, source.with_name("mesh_compare.html"),
              source.with_name("mesh_compare.js"), source.with_name("mesh_compare.py"),
              source.with_name("mesh_constraints.py"))
    for asset in assets:
        if args.output.exists() and asset.exists() and args.output.samefile(asset):
            parser.error(f"--output must not replace viewer source {asset.name}")
    if not args.compare and (args.scenario or args.profile):
        parser.error("--scenario and --profile require --compare")
    if not args.compare and args.experimental_v2:
        parser.error("--experimental-v2 requires --compare")
    if not args.compare and args.mesh_repair:
        parser.error("--mesh-repair requires --compare")
    if not args.compare and args.local_attachment:
        parser.error("--local-attachment requires --compare")
    if args.mesh_recovery_step_mm is not None:
        if not args.mesh_repair:
            parser.error("--mesh-recovery-step-mm requires --mesh-repair")
        if not math.isfinite(args.mesh_recovery_step_mm) or args.mesh_recovery_step_mm / 1000 <= 0:
            parser.error("--mesh-recovery-step-mm must be finite and positive")
    if args.people is None:
        args.people = 1 if args.compare else DEFAULT_PEOPLE
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.compare:
        return compare(args)
    crowd = simulate(args.people, keep=LOOP_FRAMES + 1)
    seam = max(np.abs(frames[-LOOP_FRAMES - 1] - frames[-1]).max()
               for _, sides in crowd for _, frames in sides.values())
    text = page(crowd)
    args.output.write_text(text, encoding="utf-8")
    who = "person" if args.people == 1 else "people"
    print(f"wrote {args.output} ({len(text.encode('utf-8')) / 1e6:.2f} MB, {args.people} {who}, "
          f"loop seam {1000 * seam:.3f} mm)")
    return 0


def compare(args):
    if not hasattr(naturust, "VertexMapAdvanced") or not hasattr(naturust, "drive_from_timed_poses"):
        print("mesh_viewer.py: --compare requires the current NatuRust Python bindings", file=sys.stderr)
        return 2
    if args.experimental_v2 and not hasattr(naturust, "BiomechanicsV2"):
        print("mesh_viewer.py: --experimental-v2 requires the current NatuRust Python bindings", file=sys.stderr)
        return 2
    if args.mesh_repair and not hasattr(naturust.VertexMapAdvanced, "tracker"):
        print("mesh_viewer.py: --mesh-repair requires the current NatuRust Python bindings", file=sys.stderr)
        return 2
    if __package__:
        from .mesh_compare import DEFAULT_SCENARIOS, SCENARIOS, page as comparison_page
    else:
        from mesh_compare import DEFAULT_SCENARIOS, SCENARIOS, page as comparison_page

    scenarios = tuple(dict.fromkeys(args.scenario or DEFAULT_SCENARIOS))
    if any(name not in SCENARIOS for name in scenarios):
        print(f"mesh_viewer.py: --scenario must be one of {', '.join(SCENARIOS)}", file=sys.stderr)
        return 2
    try:
        cap_m = None if args.mesh_recovery_step_mm is None else args.mesh_recovery_step_mm / 1000
        text, profile = comparison_page(
            args.people, scenarios, experimental_v2=args.experimental_v2,
            mesh_repair=args.mesh_repair, max_recovery_step_m=cap_m, local_attachment=args.local_attachment,
        )
        args.output.write_bytes(text.encode("utf-8"))
    except (ValueError, OSError) as error:
        print(f"mesh_viewer.py: {error}", file=sys.stderr)
        return 2
    if args.profile:
        print(json.dumps(profile, allow_nan=False))
    else:
        print(f"wrote {args.output} ({profile['bytes'] / 1e6:.2f} MB, up to {args.people} people)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
