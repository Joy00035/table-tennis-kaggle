"""Experiment: value of serverGetPoint (leak) as a feature for action/point.

Mimics the second_model setup (same features, same GroupKFold-by-match,
same LGBM params) but with/without `_sgp` as an extra feature, scored with
test-prefix-distribution weights (the honest public-like metric).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
SAM = ROOT / "samson"
DATA = SAM / "AI CUP競賽資料集"

sys.path.insert(0, str(SAM))
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
    class_weights,
)

META = {
    "rally_uid", "seed", "fold", "match", "target_strikeNumber",
    "y_actionId", "y_pointId", "y_serverGetPoint",
}


def wmacro_f1(y, pred, w, classes):
    f1s = []
    for c in classes:
        tp = w[(y == c) & (pred == c)].sum()
        fp = w[(y != c) & (pred == c)].sum()
        fn = w[(y == c) & (pred != c)].sum()
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den > 0 else 0.0)
    return float(np.mean(f1s))


def fit_multi(x_tr, y_tr, x_va, classes, seed, n_est=240, leaves=31):
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(classes), n_estimators=n_est,
        learning_rate=0.035, num_leaves=leaves, min_child_samples=30,
        subsample=0.9, colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=0.2,
        random_state=seed, n_jobs=-1,
        class_weight=class_weights(pd.Series(y_tr), classes, "sqrt"), verbosity=-1,
    )
    model.fit(x_tr, y_tr)
    raw = model.predict_proba(x_va)
    aligned = np.zeros((len(x_va), len(classes)))
    for i, c in enumerate(model.classes_):
        aligned[:, classes.index(int(c))] = raw[:, i]
    return aligned / aligned.sum(1, keepdims=True)


def main():
    t0 = time.time()
    df = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet")
    test = pd.read_csv(DATA / "test_new.csv")

    test_prefix = test.groupby("rally_uid").size().value_counts(normalize=True)

    def make_w(d):
        pc = d["prefix_len"].value_counts(normalize=True)
        raw = d["prefix_len"].map(test_prefix).fillna(0.0) / d["prefix_len"].map(pc)
        return (raw / raw.sum()).to_numpy()

    feats = [c for c in df.columns if c not in META]
    print(f"rows={len(df)} features={len(feats)}", flush=True)

    groups = df["match"].to_numpy()
    ya = df["y_actionId"].to_numpy()
    yp = df["y_pointId"].to_numpy()
    ys = df["y_serverGetPoint"].to_numpy()
    sgp_feat = ys.astype(float)

    n_a, n_p = len(TARGET_ACTION_CLASSES), len(TARGET_POINT_CLASSES)
    oof = {
        ("action", False): np.zeros((len(df), n_a)),
        ("action", True): np.zeros((len(df), n_a)),
        ("point", False): np.zeros((len(df), n_p)),
        ("point", True): np.zeros((len(df), n_p)),
    }

    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(df, ya, groups)):
        x_tr, x_va = df.iloc[tr][feats], df.iloc[va][feats]
        for tgt, y in (("action", ya), ("point", yp)):
            classes = TARGET_ACTION_CLASSES if tgt == "action" else TARGET_POINT_CLASSES
            seed = 2026 + fold if tgt == "action" else 3026 + fold
            oof[(tgt, False)][va] = fit_multi(x_tr, y[tr], x_va, classes, seed)
            xs_tr, xs_va = x_tr.copy(), x_va.copy()
            xs_tr["_sgp"] = sgp_feat[tr]
            xs_va["_sgp"] = sgp_feat[va]
            oof[(tgt, True)][va] = fit_multi(xs_tr, y[tr], xs_va, classes, seed)
        print(f"fold {fold} done ({time.time()-t0:.0f}s)", flush=True)

    w = make_w(df)
    res = {}
    for tgt, y, n_cls in (("action", ya, 19), ("point", yp, 10)):
        for leak in (False, True):
            pred = oof[(tgt, leak)].argmax(1)
            plain = f1_score(y, pred, labels=list(range(n_cls)), average="macro", zero_division=0)
            wf1 = wmacro_f1(y, pred, w, range(n_cls))
            res[f"{tgt}_leak{leak}_plain"] = plain
            res[f"{tgt}_leak{leak}_weighted"] = wf1
        print(f"{tgt}: plain {res[f'{tgt}_leakFalse_plain']:.4f} -> {res[f'{tgt}_leakTrue_plain']:.4f} "
              f"| weighted {res[f'{tgt}_leakFalse_weighted']:.4f} -> {res[f'{tgt}_leakTrue_weighted']:.4f} "
              f"(delta {res[f'{tgt}_leakTrue_weighted'] - res[f'{tgt}_leakFalse_weighted']:+.4f})", flush=True)

    (ROOT / "leak_feature_experiment.json").write_text(json.dumps(res, indent=2))
    print("wrote leak_feature_experiment.json", flush=True)


if __name__ == "__main__":
    main()
