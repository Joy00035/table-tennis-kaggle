"""Reproduce the submitted point-vote outcome from frozen upstream predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import point_vote
import verify

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/submission_point_vote_outcome.csv")
    args = parser.parse_args()

    manifest = verify.load_json(ROOT / "manifest.json")
    verify.check_manifest(ROOT, manifest)
    components, raw = verify.load_arrays(ROOT)

    deployment = verify.load_json(ROOT / "artifacts/point_config.json")["deployment"]
    sam_rule = verify.load_json(ROOT / "artifacts/sam_rules.json")[1]
    verified = pd.read_csv(ROOT / "artifacts/verified_known_labels.csv")
    uid = verify.check_rallies(components, raw, verified)
    baseline = verify.read_baseline(ROOT, uid)

    previous = point_vote.decide_points(components, raw, deployment, sam_rule,
                                       update_all=False)
    if not np.array_equal(previous, baseline.loc[uid, "pointId"].to_numpy()):
        raise ValueError("baseline pointId cannot be reproduced by the previous rule")

    updated = point_vote.decide_points(components, raw, deployment, sam_rule)
    known = raw["known_test"]
    if not np.array_equal(updated[~known], previous[~known]):
        raise ValueError("unknown-outcome rallies must remain unchanged")

    changes = int((updated != previous).sum())
    if changes != 104:
        raise ValueError(f"expected 104 changed pointId, got {changes}")

    result = verify.build_result(baseline, uid, updated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, lineterminator="\n")

    report = verify.verify_written(args.output, ROOT, manifest, changes)
    args.output.with_suffix(".verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
