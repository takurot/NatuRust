"""Report V1 Criterion sample distributions after running the perf bench."""

import argparse
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path

DEFAULT_CRITERION = Path(__file__).resolve().parents[1] / "target" / "criterion"
TARGETS = ("step", "run", "vertex_map_apply")


def summarise_samples(sample):
    if not isinstance(sample, dict):
        raise ValueError("Criterion sample must be a JSON object")
    iters, times = sample.get("iters"), sample.get("times")
    if not isinstance(iters, list) or not isinstance(times, list) or not iters or len(iters) != len(times):
        raise ValueError("Criterion samples need matching iteration counts and times")
    try:
        valid_values = all(type(x) in (int, float) and x > 0 and math.isfinite(x) for x in [*iters, *times])
    except OverflowError:
        valid_values = False
    if not valid_values:
        raise ValueError("Criterion iteration counts and times must be positive and finite numbers")
    samples = sorted(t / n for t, n in zip(times, iters))
    return {
        "samples": len(samples),
        "median_ns": statistics.median(samples),
        "p95_ns": samples[math.ceil(0.95 * len(samples)) - 1],
    }


def _cpu():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--criterion", type=Path, default=DEFAULT_CRITERION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = {
            "cpu": _cpu(),
            "system": platform.platform(),
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "units": "ns per operation; run operation is 160 frames; vertex_map_apply operation is 10,000 vertices",
            "sampling": "Criterion batch wall time divided by iterations; p95 uses nearest rank",
            "measurements": {
                target: summarise_samples(json.loads((args.criterion / target / "new" / "sample.json").read_text()))
                for target in TARGETS
            },
        }
        result = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.write_text(result, encoding="utf-8")
        else:
            print(result, end="")
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
