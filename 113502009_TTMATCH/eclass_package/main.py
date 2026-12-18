"""End-to-end train-only pipeline: features, grouped CV, and submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import evaluate
import models
from features import build_test_features, build_training_samples

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def sample_weights(frame: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    test_dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    frame_dist = frame["prefix_len"].value_counts(normalize=True)
    ratio = (frame["prefix_len"].map(test_dist).fillna(0.0)
             / frame["prefix_len"].map(frame_dist).fillna(1.0))
    w = ratio.to_numpy(dtype=float)
    return w / w.sum()


def main() -> None:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test_new.csv")

    cache = OUTPUTS / "training_samples.pkl"
    if cache.exists():
        frame = pd.read_pickle(cache)
    else:
        frame = build_training_samples(train)
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(cache)
    features = [c for c in frame.columns
                if c not in ("y_actionId", "y_pointId", "y_serverGetPoint")]
    X = frame[features]
    ya = frame["y_actionId"].to_numpy()
    yp = frame["y_pointId"].to_numpy()
    ys = frame["y_serverGetPoint"].to_numpy()
    weights = sample_weights(frame, test)
    n_a = cfg["n_classes"]["actionId"]
    n_p = cfg["n_classes"]["pointId"]
    params = cfg["params"]
    seed = int(cfg["seed"])

    test_uid = test["rally_uid"].drop_duplicates().to_numpy()
    test_frame = build_test_features(test, features)
    assert np.array_equal(test_frame["rally_uid"].to_numpy(), test_uid)
    Xt = test_frame[features]

    oof_a = np.zeros((len(frame), n_a))
    oof_p = np.zeros((len(frame), n_p))
    oof_s = np.zeros(len(frame))
    test_a = np.zeros((len(test_uid), n_a))
    test_p = np.zeros((len(test_uid), n_p))
    test_s = np.zeros(len(test_uid))
    folds = []

    for fold, (tr, va) in enumerate(
            GroupKFold(n_splits=cfg["folds"]).split(X, ya, frame["match"]), 1):
        ma = models.multiclass(X.iloc[tr], frame["y_actionId"].iloc[tr], n_a,
                               params, seed + fold)
        mp = models.multiclass(X.iloc[tr], frame["y_pointId"].iloc[tr], n_p,
                               params, seed + 100 + fold)
        ms = models.binary(X.iloc[tr], frame["y_serverGetPoint"].iloc[tr],
                           params, seed + 200 + fold)
        oof_a[va] = models.aligned_proba(ma, X.iloc[va], n_a)
        oof_p[va] = models.aligned_proba(mp, X.iloc[va], n_p)
        oof_s[va] = ms.predict_proba(X.iloc[va])[:, 1]
        test_a += models.aligned_proba(ma, Xt, n_a) / cfg["folds"]
        test_p += models.aligned_proba(mp, Xt, n_p) / cfg["folds"]
        test_s += ms.predict_proba(Xt)[:, 1] / cfg["folds"]
        fa = evaluate.macro_f1(ya[va], oof_a[va].argmax(1), n_a)
        fp = evaluate.macro_f1(yp[va], oof_p[va].argmax(1), n_p)
        fs = evaluate.auc(ys[va], oof_s[va])
        folds.append({"fold": fold, "n_valid": int(len(va)),
                      "action_macro_f1": fa, "point_macro_f1": fp,
                      "server_auc": fs, "overall": evaluate.overall(fa, fp, fs)})
        print(f"fold {fold}: action={fa:.5f} point={fp:.5f} "
              f"server={fs:.5f} overall={folds[-1]['overall']:.5f}", flush=True)

    prior_a = evaluate.weighted_prior(ya, n_a, weights)
    prior_p = evaluate.weighted_prior(yp, n_p, weights)
    grid = np.asarray(cfg["beta_grid"], dtype=float)
    beta_a, tuned_beta_a = evaluate.tune_beta(oof_a, ya, n_a, weights, prior_a, grid)
    beta_p, tuned_beta_p = evaluate.tune_beta(oof_p, yp, n_p, weights, prior_p, grid)
    th_a, tuned_a = evaluate.tune_thresholds(oof_a, ya, n_a, weights)
    th_p, tuned_p = evaluate.tune_thresholds(oof_p, yp, n_p, weights)

    raw_a = evaluate.macro_f1(ya, oof_a.argmax(1), n_a, weights)
    raw_p = evaluate.macro_f1(yp, oof_p.argmax(1), n_p, weights)
    s_auc = evaluate.auc(ys, oof_s, weights)
    report = {
        "samples": int(len(frame)),
        "features": len(features),
        "folds": folds,
        "oof_weighted": {
            "action_macro_f1_raw": raw_a,
            "point_macro_f1_raw": raw_p,
            "action_macro_f1_beta": tuned_beta_a,
            "point_macro_f1_beta": tuned_beta_p,
            "action_macro_f1_calibrated": tuned_a,
            "point_macro_f1_calibrated": tuned_p,
            "server_auc": s_auc,
            "overall_raw": evaluate.overall(raw_a, raw_p, s_auc),
            "overall_calibrated": evaluate.overall(tuned_a, tuned_p, s_auc),
        },
        "beta": {"actionId": beta_a, "pointId": beta_p},
        "thresholds": {"actionId": th_a.tolist(), "pointId": th_p.tolist()},
        "prior": {"actionId": prior_a.tolist(), "pointId": prior_p.tolist()},
    }

    action = (test_a - th_a).argmax(axis=1)
    point = (test_p - th_p).argmax(axis=1)
    server = np.clip(test_s, 1e-5, 1 - 1e-5)
    submission = pd.DataFrame({
        "rally_uid": test_uid,
        "actionId": action.astype(int),
        "pointId": point.astype(int),
        "serverGetPoint": server,
    })
    assert submission["rally_uid"].is_unique
    assert not submission.isna().any().any()
    assert submission["actionId"].between(0, n_a - 1).all()
    assert submission["pointId"].between(0, n_p - 1).all()
    assert submission["serverGetPoint"].between(0, 1).all()

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUTS / "oof_probs.npz", action=oof_a, point=oof_p,
                        server=oof_s, ya=ya, yp=yp, ys=ys, weights=weights,
                        test_action=test_a, test_point=test_p, test_server=test_s,
                        test_uid=test_uid,
                        prior_action=prior_a, prior_point=prior_p)
    submission.to_csv(OUTPUTS / "submission.csv", index=False)
    (OUTPUTS / "oof_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["oof_weighted"], indent=2))
    print(f"wrote {OUTPUTS / 'submission.csv'} rows={len(submission)}")


if __name__ == "__main__":
    main()
