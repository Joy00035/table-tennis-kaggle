"""Extra-data upgrade of the second model (base-feature LGBM, pooled, honest OOF).

Same design as train_second_model.py (v2 rows pooled, GroupKFold by match for the
OOF estimate), but every fold's training set is augmented with ALL another_data
rows (both course files, all matches — verified disjoint content from official
train: 0 stroke-signature duplicates, shared player universe). another_test rows
lack serverGetPoint, so they are used for action/point only (no SGP fit here).

Outputs:
  extra_second_oof.npz  - OOF probs on the 74,975 v2 rows (action 19 + point 10)
  extra_second_test.npz - test probs for all 1,845 test rallies
"""
from __future__ import annotations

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
from scripts.make_lgbm_submission import (  # noqa: E402
    align_proba,
    build_test_dataset,
)
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
    class_weights,
)

import os  # noqa: E402

N_JOBS = int(os.environ.get("LGBM_N_JOBS", 4))


def fit_multiclass_full(x, y, classes, seed, n_estimators=240, num_leaves=31):
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(classes), n_estimators=n_estimators,
        learning_rate=0.035, num_leaves=num_leaves, min_child_samples=30,
        subsample=0.9, colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=0.2,
        random_state=seed, n_jobs=N_JOBS,
        class_weight=class_weights(pd.Series(y), classes, "sqrt"), verbosity=-1,
    )
    model.fit(x, y)
    return model

META = {
    "rally_uid", "seed", "fold", "match", "target_strikeNumber",
    "y_actionId", "y_pointId", "y_serverGetPoint",
}


def norm_another(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"strickNumber": "strikeNumber", "strickId": "strikeId"})
    if "let" in df.columns:
        df = df[df["let"] == 0].copy()  # drop hidden strokes (-1 labels)
    df = df.drop(columns=[c for c in ("serveId", "serveNumber", "let") if c in df.columns])
    return df


def build_extra_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """All (prefix -> next-stroke) pairs from an another_data frame."""
    from scripts.train_lgbm_baseline import add_prefix_features

    rows = []
    for _, grp in df.groupby("rally_uid", sort=False):
        grp = grp.sort_values("strikeNumber").reset_index(drop=True)
        if len(grp) < 2:
            continue
        for target_idx in range(1, len(grp)):
            target = grp.iloc[target_idx]
            if int(target["actionId"]) == -1 or int(target["pointId"]) == -1:
                continue  # hidden labels
            feats = add_prefix_features(grp.iloc[:target_idx], int(target["strikeNumber"]))
            feats["y_actionId"] = int(target["actionId"])
            feats["y_pointId"] = int(target["pointId"])
            rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test_new.csv")
    v2 = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet")

    test_feat = build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    feats = [c for c in v2.columns if c not in META and c in test_feat.columns]
    print(f"[extra_second] v2 rows={len(v2)} feats={len(feats)} test={len(test_feat)}", flush=True)

    # ---- extra rows from another_data (all matches; content verified disjoint) ----
    an_tr = norm_another(pd.read_csv(SAM / "another_data" / "train.csv"))
    an_te = norm_another(pd.read_csv(SAM / "another_data" / "test.csv"))
    extra_tr = build_extra_pairs(an_tr)
    extra_te = build_extra_pairs(an_te)
    extra = pd.concat([extra_tr, extra_te], ignore_index=True)
    missing = [c for c in feats if c not in extra.columns]
    print(f"[extra_second] extra pairs: train-file={len(extra_tr)} test-file={len(extra_te)} "
          f"missing-feats={len(missing)}/{len(feats)} {missing[:8]}", flush=True)
    for c in missing:
        extra[c] = 0.0
    x_extra = extra[feats].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    y_extra_a = extra["y_actionId"].to_numpy()
    y_extra_p = extra["y_pointId"].to_numpy()

    x_off = v2[feats].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    ya = v2["y_actionId"].to_numpy()
    yp = v2["y_pointId"].to_numpy()
    groups = v2["match"].to_numpy()

    n_a, n_p = len(TARGET_ACTION_CLASSES), len(TARGET_POINT_CLASSES)
    oof_a = np.zeros((len(v2), n_a), dtype=np.float32)
    oof_p = np.zeros((len(v2), n_p), dtype=np.float32)
    fold_arr = np.full(len(v2), -1, dtype=np.int64)

    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(x_off, ya, groups)):
        xa = pd.concat([x_off.iloc[tr], x_extra], ignore_index=True)
        ma = fit_multiclass_full(
            xa, pd.Series(np.concatenate([ya[tr], y_extra_a])),
            TARGET_ACTION_CLASSES, 2026 + fold, 240, 31,
        )
        oof_a[va] = align_proba(ma, x_off.iloc[va], TARGET_ACTION_CLASSES)
        mp = fit_multiclass_full(
            xa, pd.Series(np.concatenate([yp[tr], y_extra_p])),
            TARGET_POINT_CLASSES, 3026 + fold, 240, 31,
        )
        oof_p[va] = align_proba(mp, x_off.iloc[va], TARGET_POINT_CLASSES)
        fold_arr[va] = fold
        f_a = f1_score(ya[va], oof_a[va].argmax(1), labels=TARGET_ACTION_CLASSES,
                       average="macro", zero_division=0)
        f_p = f1_score(yp[va], oof_p[va].argmax(1), labels=TARGET_POINT_CLASSES,
                       average="macro", zero_division=0)
        print(f"[extra_second] fold {fold}: train={len(xa)} valid={len(va)} "
              f"action={f_a:.4f} point={f_p:.4f} ({time.time()-t0:.0f}s)", flush=True)

    f_a = f1_score(ya, oof_a.argmax(1), labels=TARGET_ACTION_CLASSES,
                   average="macro", zero_division=0)
    f_p = f1_score(yp, oof_p.argmax(1), labels=TARGET_POINT_CLASSES,
                   average="macro", zero_division=0)
    print(f"[extra_second] OOF action={f_a:.4f} point={f_p:.4f}", flush=True)

    np.savez_compressed(
        ROOT / "extra_second_oof.npz",
        rally_uid=v2["rally_uid"].to_numpy(),
        target_strikeNumber=v2["target_strikeNumber"].to_numpy(),
        prefix_len=v2["prefix_len"].to_numpy() if "prefix_len" in v2.columns
        else np.full(len(v2), -1),
        fold=fold_arr,
        action_probs=oof_a,
        point_probs=oof_p,
        y_action=ya,
        y_point=yp,
        oof_action_macro=f_a,
        oof_point_macro=f_p,
    )

    # ---- full-fit test predictions (2 seeds averaged) ----
    xa_all = pd.concat([x_off, x_extra], ignore_index=True)
    ya_all = pd.Series(np.concatenate([ya, y_extra_a]))
    yp_all = pd.Series(np.concatenate([yp, y_extra_p]))
    x_test = test_feat[feats].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    test_a = np.zeros((len(x_test), n_a))
    test_p = np.zeros((len(x_test), n_p))
    for s in (2026, 12026):
        ma = fit_multiclass_full(xa_all, ya_all, TARGET_ACTION_CLASSES, s, 240, 31)
        test_a += align_proba(ma, x_test, TARGET_ACTION_CLASSES)
        mp = fit_multiclass_full(xa_all, yp_all, TARGET_POINT_CLASSES, s + 1000, 240, 31)
        test_p += align_proba(mp, x_test, TARGET_POINT_CLASSES)
        print(f"[extra_second] full-fit seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    test_a /= 2.0
    test_p /= 2.0

    np.savez_compressed(
        ROOT / "extra_second_test.npz",
        rally_uid=test_feat["rally_uid"].to_numpy(),
        action_probs=test_a,
        point_probs=test_p,
    )
    print(f"[extra_second] wrote extra_second_oof.npz + extra_second_test.npz "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
