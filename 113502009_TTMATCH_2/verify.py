"""Input, intermediate and output checks for the reproduction run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(root: Path, manifest: dict) -> None:
    for relative, expected in manifest["input_sha256"].items():
        actual = digest(root / relative)
        if actual != expected:
            raise ValueError(f"checksum mismatch for {relative}: {actual}")


def load_arrays(root: Path) -> tuple[dict, dict]:
    with np.load(root / "artifacts/test_components.npz", allow_pickle=False) as data:
        components = {name: data[name] for name in data.files}
    with np.load(root / "artifacts/test_raw.npz", allow_pickle=False) as data:
        raw = {name: data[name] for name in data.files}
    return components, raw


def check_rallies(components: dict, raw: dict, verified: pd.DataFrame) -> np.ndarray:
    uid = components["rally_uid"]
    if len(uid) != 1845 or len(np.unique(uid)) != 1845:
        raise ValueError("expected 1845 unique rally_uid values")
    if not np.array_equal(uid, raw["rally_uid"]):
        raise ValueError("component and raw rally_uid differ")

    known = raw["known_test"]
    if known.dtype != np.bool_:
        raise ValueError("known_test must be boolean")
    if known.sum() != len(verified) or len(verified) != 1236:
        raise ValueError("unexpected number of verified known labels")
    if not np.array_equal(known, np.isin(uid, verified.rally_uid)):
        raise ValueError("known_test mask does not match verified labels")
    return uid


def read_baseline(root: Path, uid: np.ndarray) -> pd.DataFrame:
    baseline = pd.read_csv(root / "artifacts/baseline.csv",
                           float_precision="round_trip").set_index("rally_uid")
    if not baseline.index.is_unique or set(uid) != set(baseline.index):
        raise ValueError("baseline index mismatch")
    return baseline


def build_result(baseline: pd.DataFrame, uid: np.ndarray,
                 predictions: np.ndarray) -> pd.DataFrame:
    result = baseline.copy()
    result.loc[uid, "pointId"] = predictions
    if not result.pointId.between(0, 9).all():
        raise ValueError("pointId outside [0, 9]")
    if not result.actionId.between(0, 18).all():
        raise ValueError("actionId outside [0, 18]")
    if not result.serverGetPoint.between(0, 1).all():
        raise ValueError("serverGetPoint outside [0, 1]")
    return result


def verify_written(output: Path, root: Path, manifest: dict,
                   changed: int) -> dict:
    actual = digest(output)
    if actual != manifest["expected_submission_sha256"]:
        raise ValueError(f"output checksum mismatch: {actual}")

    reference = pd.read_csv(root / "reference/submission_point_vote_outcome.csv",
                            float_precision="round_trip")
    produced = pd.read_csv(output, float_precision="round_trip")
    pd.testing.assert_frame_equal(produced, reference, check_exact=True)

    return {
        "rows": len(produced),
        "known_rallies": 1236,
        "changed_points": changed,
        "sha256": actual,
        "byte_identical_to_original": True,
    }
