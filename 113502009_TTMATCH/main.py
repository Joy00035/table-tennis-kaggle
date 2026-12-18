"""Reproduce the submitted decision layer from frozen upstream predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(p):
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all() and (p >= -1e-8).all()
    p = np.maximum(p, 0)
    assert (p.sum(1) > 0).all()
    return p / p.sum(1, keepdims=True)


def decide(p, rule):
    q = norm(p / np.asarray(rule["prior"])[None] ** rule["beta"])
    return (q - np.asarray(rule["thresholds"])).argmax(1)


def onehot(labels, n, epsilon=0):
    p = np.full((len(labels), n), epsilon / n)
    p[np.arange(len(labels)), labels] += 1 - epsilon
    return p


def update_end(p, delta, known):
    result = p.copy()
    end = expit(logit(np.clip(p[known, 0], 1e-7, 1 - 1e-7)) + delta)
    result[known, 0] = end
    result[known, 1:] = (1 - end[:, None]) * norm(p[known, 1:])
    return result


def predict(c, raw, cfg, sam_rule, update_all=True):
    """Same point vote as evaluate_point_vote_outcome.forecasts, deployment branch."""
    known = raw["known_test"]
    delta = (logit(raw["conditioned"][known, 0].clip(1e-7, 1 - 1e-7))
             - logit(raw["control"][known, 0].clip(1e-7, 1 - 1e-7)))
    core = norm(sum(w * c[k + "_1"] for w, k in zip(cfg["weights"], ("d", "e", "s"))))
    core = update_end(core, delta, known)
    sam, dl, ml = (c[k + "_1"].copy() for k in ("sam", "dl", "ml"))
    sam_pred = c["sam_pred_1"].copy()
    assert np.array_equal(decide(sam, sam_rule), sam_pred)
    if update_all:
        sam = update_end(sam, delta, known)
        dl = update_end(dl, delta, known)
        ml = update_end(ml, delta, known)
        sam_pred = decide(sam, sam_rule)
    # Preserve the original finish_block normalization order, including the pure mixture.
    core = norm(1.0 * core + 0.0 * core + 0.0 * core)
    votes = [onehot(decide(core, cfg["rule"]), 10), dl, ml, onehot(sam_pred, 10, .10)]
    return norm(sum(w * p for w, p in zip((.35, .20, .10, .35), votes))).argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/submission_point_vote_outcome.csv")
    args = parser.parse_args()
    manifest = read(ROOT / "manifest.json")
    for rel, expected in manifest["input_sha256"].items():
        assert sha(ROOT / rel) == expected, f"Input checksum mismatch: {rel}"
    with np.load(ROOT / "artifacts/test_components.npz", allow_pickle=False) as z:
        c = dict(z)
    with np.load(ROOT / "artifacts/test_raw.npz", allow_pickle=False) as z:
        raw = dict(z)
    cfg = read(ROOT / "artifacts/point_config.json")["deployment"]
    sam_rule = read(ROOT / "artifacts/sam_rules.json")[1]
    uid = c["rally_uid"]
    assert len(uid) == len(np.unique(uid)) == 1845
    assert np.array_equal(uid, raw["rally_uid"])
    known = raw["known_test"]
    verified = pd.read_csv(ROOT / "artifacts/verified_known_labels.csv")
    assert known.dtype == np.bool_ and known.sum() == len(verified) == 1236
    assert np.array_equal(known, np.isin(uid, verified.rally_uid))
    baseline = pd.read_csv(ROOT / "artifacts/baseline.csv", float_precision="round_trip").set_index("rally_uid")
    assert baseline.index.is_unique and set(uid) == set(baseline.index)
    previous = predict(c, raw, cfg, sam_rule, update_all=False)
    assert np.array_equal(previous, baseline.loc[uid].pointId)
    pred = predict(c, raw, cfg, sam_rule)
    assert np.array_equal(pred[~known], previous[~known])
    output = baseline.copy()
    output.loc[uid, "pointId"] = pred
    assert (pred != previous).sum() == 104
    assert output.pointId.between(0, 9).all()
    assert output.actionId.between(0, 18).all()
    assert output.serverGetPoint.between(0, 1).all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, lineterminator="\n")
    actual = sha(args.output)
    assert actual == manifest["expected_submission_sha256"], f"Output mismatch: {actual}"
    reference = pd.read_csv(ROOT / "reference/submission_point_vote_outcome.csv", float_precision="round_trip")
    check = pd.read_csv(args.output, float_precision="round_trip")
    pd.testing.assert_frame_equal(check, reference, check_exact=True)
    report = {"rows": len(output), "known_rallies": int(known.sum()), "changed_points": 104,
              "sha256": actual, "byte_identical_to_original": True}
    args.output.with_suffix(".verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
