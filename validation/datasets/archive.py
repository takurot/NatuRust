"""Historical FEM cases indexed by their original R1 labels and hashes."""

import hashlib
import json
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "realism_baseline.json"
ARCHIVE_SPLITS = {"train": "fitted", "validation": "development", "test": "unseen"}


def archived_split_cases(split):
    """Yield usable historical Case objects. The archive shares one source shape."""
    from ..realism_cases import archived_cases

    role = ARCHIVE_SPLITS.get(split)
    if role is None:
        raise ValueError(f"unknown dataset split {split!r}")
    return (case for case in archived_cases() if case.split == role and case.quality == "ok")


def historical_report():
    """Index all frozen R1 comparisons without changing how they are evaluated."""
    source = BASELINE.read_bytes()
    frozen = json.loads(source)
    splits = {role: split for split, role in ARCHIVE_SPLITS.items()}
    rows = []
    counts = dict.fromkeys(ARCHIVE_SPLITS, 0)
    for case in frozen["fem"]["cases"]:
        split = splits[case["split"]]
        usable = case["quality"] == "ok"
        counts[split] += int(usable)
        rows.append({
            "id": case["id"],
            "source_role": case["split"],
            "split": split,
            "quality": case["quality"],
            "eligibility": "historical_only" if usable else "excluded_doubtful",
            "exclusion_reason": case["exclusion_reason"],
            "volume_ml": case["volume_ml"],
            "support": case["condition"],
            "motion": case["motion"],
            "side": case["side"],
            "provenance": case["provenance"],
        })
    return {
        "baseline_sha256": hashlib.sha256(source).hexdigest(),
        "independent_by_shape": False,
        "eligible_by_split": counts,
        "cases": rows,
    }
