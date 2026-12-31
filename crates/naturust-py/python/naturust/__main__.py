"""Command line: CSV of thorax input -> CSV of displacements in millimetres. No display needed."""
import argparse
import csv
import math
import sys
from contextlib import nullcontext

from . import CONDITIONS, POINTS, VOLUMES_ML, SwayModel

COLUMNS = "t,fx,fy,fz,wx,wy,wz,ax,ay,az,p".split(",")


_EXPERIMENTAL_MAX_STEP_S = 0.1
_MAX_TIMESTAMP_ROUNDOFF_S = 1e-6


def main(argv=None):
    ap = argparse.ArgumentParser(prog="naturust", description=__doc__)
    ap.add_argument("input", help="CSV with the header " + ",".join(COLUMNS) + " (use - for stdin)")
    ap.add_argument("-o", "--output", default="-", help="output CSV (default: stdout)")
    ap.add_argument("--volume", type=float, required=True, help="mL of one breast (largest 984.55), one of " + ", ".join(f"{v:g}" for v in VOLUMES_ML))
    ap.add_argument("--condition", choices=CONDITIONS, default="none")
    ap.add_argument("--side", choices=("L", "R"), default="L")
    ap.add_argument("--softness", type=float, default=1.0, help="1 (standard) to 2: larger = stronger sway")
    ap.add_argument("--damping", type=float, default=1.0, help="1 (standard) down to 0.25: smaller = longer sway")
    ap.add_argument("--model", choices=("v1", "experimental-v2"), default="v1",
                    help="choose V1 or the experimental V2 model without learned history")
    ap.add_argument("--adult", action="store_true", help="required: confirms that the body is an adult")
    a = ap.parse_args(argv)
    try:
        model_type = SwayModel
        experimental = a.model == "experimental-v2"
        if experimental:
            from . import BiomechanicsV2

            model_type = BiomechanicsV2
        model = model_type(a.volume, a.condition, adult=a.adult, side=a.side,
                           softness=a.softness, damping=a.damping)
        with (nullcontext(sys.stdin) if a.input == "-" else open(a.input, encoding="utf-8-sig", newline="")) as f:
            rows = list(csv.DictReader(f))
        if len(rows) < 2 or not set(COLUMNS) <= set(rows[0]):
            raise ValueError("the input needs at least two rows and the columns " + ",".join(COLUMNS))
        data = [[float(r[k]) for k in COLUMNS] for r in rows]
        out, last = [], None
        for row, (t, *drive, p) in enumerate(data, 1):
            start, end = (t, data[1][0]) if last is None else (last, t)
            dt = end - start
            if experimental and dt > _EXPERIMENTAL_MAX_STEP_S:
                scale = max(abs(start), abs(end), _EXPERIMENTAL_MAX_STEP_S)
                roundoff = min(scale * sys.float_info.epsilon, _MAX_TIMESTAMP_ROUNDOFF_S)
                if dt - _EXPERIMENTAL_MAX_STEP_S <= roundoff:
                    dt = _EXPERIMENTAL_MAX_STEP_S
            moved = model.step(dt, drive, p)
            if not all(math.isfinite(x) for k in POINTS for x in moved[k]):
                raise ValueError(f"row {row}: the result is not finite")
            out.append([f"{t:.9g}"] + [f"{1000 * x:.6f}" for k in POINTS for x in moved[k]])
            last = t
    except (ValueError, TypeError, OSError) as e:
        ap.exit(2, f"naturust: {e}\n")
    with (nullcontext(sys.stdout) if a.output == "-" else open(a.output, "w", encoding="utf-8", newline="")) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t"] + [f"{k}_{x}_mm" for k in POINTS for x in "xyz"])
        w.writerows(out)


if __name__ == "__main__":
    main()
