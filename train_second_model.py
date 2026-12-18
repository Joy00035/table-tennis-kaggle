"""Train a second (samson-feature) LightGBM with honest OOF for stacking.

Uses samson's `prefix_train_v2.parquet` rows (5 cuts/rally) and the baseline
test feature builder. Saves OOF/test probabilities for action, point, server.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "samson"))

from scripts.make_lgbm_submission import (  # noqa: E402
    align_proba,
    build_test_dataset,
    fit_binary_full,
    fit_multiclass_full,
)
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
)

DATA = ROOT / "samson" / "AI CUP競賽資料集"
META = {
    "rally_uid",
    "seed",
    "fold",
    "match",
    "target_strikeNumber",
    "y_actionId",
    "y_pointId",
    "y_serverGetPoint",
}


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test_new.csv")
    v2 = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet")

    df = v2
    labels = train[["rally_uid", "strikeNumber", "actionId", "pointId", "serverGetPoint"]]
    chk = df.merge(
        labels,
        left_on=["rally_uid", "target_strikeNumber"],
        right_on=["rally_uid", "strikeNumber"],
        how="left",
    )
    assert (chk["y_actionId"] == chk["actionId"]).all()
    assert (chk["y_pointId"] == chk["pointId"]).all()
    assert (chk["y_serverGetPoint"] == chk["serverGetPoint"]).all()
    assert df["y_actionId"].notna().all()
    assert df["y_pointId"].notna().all()
    assert df["y_serverGetPoint"].notna().all()

    test_feat = build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    feats = [c for c in df.columns if c not in META and c in test_feat.columns]
    print(f"rows={len(df)} features={len(feats)} test={len(test_feat)}", flush=True)

    groups = df["match"].to_numpy()
    n_action = len(TARGET_ACTION_CLASSES)
    n_point = len(TARGET_POINT_CLASSES)
    oof_action = np.zeros((len(df), n_action), dtype=np.float32)
    oof_point = np.zeros((len(df), n_point), dtype=np.float32)
    oof_server = np.zeros(len(df), dtype=np.float32)

    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(df, df["y_actionId"], groups)):
        print(f"fold {fold}: train={len(tr)} valid={len(va)}", flush=True)
        x_tr, x_va = df.iloc[tr][feats], df.iloc[va][feats]
        ma = fit_multiclass_full(
            x_tr, df.iloc[tr]["y_actionId"], TARGET_ACTION_CLASSES, "sqrt",
            seed=2026 + fold, n_estimators=240, num_leaves=31,
        )
        mp = fit_multiclass_full(
            x_tr, df.iloc[tr]["y_pointId"], TARGET_POINT_CLASSES, "sqrt",
            seed=3026 + fold, n_estimators=240, num_leaves=31,
        )
        ms = fit_binary_full(
            x_tr, df.iloc[tr]["y_serverGetPoint"],
            seed=4026 + fold, n_estimators=240, num_leaves=31,
        )
        oof_action[va] = align_proba(ma, x_va, TARGET_ACTION_CLASSES).astype(np.float32)
        oof_point[va] = align_proba(mp, x_va, TARGET_POINT_CLASSES).astype(np.float32)
        pos = list(ms.classes_).index(1)
        oof_server[va] = ms.predict_proba(x_va)[:, pos].astype(np.float32)
        print(f"fold {fold} done ({time.time()-t0:.0f}s)", flush=True)

    np.savez_compressed(
        ROOT / "second_model_oof.npz",
        rally_uid=df["rally_uid"].to_numpy(np.int64),
        target_strikeNumber=df["target_strikeNumber"].to_numpy(np.int64),
        prefix_len=df["prefix_len"].to_numpy(np.int64),
        fold=df["fold"].to_numpy(np.int64),
        action_probs=oof_action,
        point_probs=oof_point,
        server_prob=oof_server,
        y_action=df["y_actionId"].to_numpy(np.int64),
        y_point=df["y_pointId"].to_numpy(np.int64),
        y_server=df["y_serverGetPoint"].to_numpy(np.int64),
    )
    print("wrote second_model_oof.npz", flush=True)

    # full-data models for test
    x_full = df[feats]
    x_test = test_feat[feats]
    ma = fit_multiclass_full(
        x_full, df["y_actionId"], TARGET_ACTION_CLASSES, "sqrt",
        seed=2026, n_estimators=240, num_leaves=31,
    )
    mp = fit_multiclass_full(
        x_full, df["y_pointId"], TARGET_POINT_CLASSES, "sqrt",
        seed=3026, n_estimators=240, num_leaves=31,
    )
    ms = fit_binary_full(
        x_full, df["y_serverGetPoint"], seed=4026, n_estimators=240, num_leaves=31,
    )
    p_action = align_proba(ma, x_test, TARGET_ACTION_CLASSES)
    p_point = align_proba(mp, x_test, TARGET_POINT_CLASSES)
    pos = list(ms.classes_).index(1)
    p_server = ms.predict_proba(x_test)[:, pos]
    np.savez_compressed(
        ROOT / "second_model_test.npz",
        rally_uid=test_feat["rally_uid"].to_numpy(np.int64),
        action_probs=p_action.astype(np.float32),
        point_probs=p_point.astype(np.float32),
        server_prob=p_server.astype(np.float32),
    )
    print("wrote second_model_test.npz", flush=True)
    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
