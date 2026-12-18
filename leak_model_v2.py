"""Production leak models (true-SGP-conditioned) for the 1,236 old-test overlap rallies.

- OOF: samson's seed x fold scheme (te_* stay OOF-safe), per-seed models trained
  on that seed's rows only, target = point (10) + action (19), feature = v2 cols
  + `_sgp` = true serverGetPoint of the row's rally.
- Test: pooled full fits (2 random seeds averaged) on all 74,975 v2 rows with
  `_sgp`, applied ONLY to the 1,236 overlap test rallies (where true SGP is
  known from the old test). Test features follow samson's route_b deployment
  builder (base prefix + ngram + plr_dist + te encoders fit on full v2).

Outputs:
  leak_v2_oof.npz       - honest OOF probs on v2 rows (seed x fold scheme)
  leak_v2_test.npz      - overlap test probs (action 19 + point 10)
  leak_v2_oof_seedS.npz - incremental per-seed OOF (resume safety)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SAM = ROOT / "samson"
DATA = SAM / "AI CUP競賽資料集"

sys.path.insert(0, str(SAM))
from scripts.build_route_b_submission import (  # noqa: E402
    _build_test_features,
    _encoder_train_frame,
)
from scripts.feature_semisupervised import build_player_feature_dist  # noqa: E402
from scripts.target_encoding import build_player_encoders  # noqa: E402
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
    class_weights,
)

import lightgbm as lgb  # noqa: E402

import os  # noqa: E402

N_JOBS = int(os.environ.get("LGBM_N_JOBS", 4))

META = {
    "rally_uid", "seed", "fold", "match", "target_strikeNumber",
    "y_actionId", "y_pointId", "y_serverGetPoint",
}
SEEDS = (11, 22, 33, 44, 55)


def fit_multi(x_tr, y_tr, x_va, classes, seed, n_est=240, leaves=31):
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(classes), n_estimators=n_est,
        learning_rate=0.035, num_leaves=leaves, min_child_samples=30,
        subsample=0.9, colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=0.2,
        random_state=seed, n_jobs=N_JOBS,
        class_weight=class_weights(pd.Series(y_tr), classes, "sqrt"), verbosity=-1,
    )
    model.fit(x_tr, y_tr)
    raw = model.predict_proba(x_va)
    aligned = np.zeros((len(x_va), len(classes)))
    for i, c in enumerate(model.classes_):
        aligned[:, classes.index(int(c))] = raw[:, i]
    return aligned / np.clip(aligned.sum(1, keepdims=True), 1e-12, None)


def main() -> None:
    t0 = time.time()
    train_raw = pd.read_csv(DATA / "train.csv")
    test_raw = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    v2 = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet").replace(
        [np.inf, -np.inf], 0.0
    ).fillna(0.0)

    # ---------- test features for overlap rallies (route_b deployment builder) ----------
    semi = build_player_feature_dist(train_raw, test_raw).set_index("gamePlayerId")
    encoders = build_player_encoders(
        _encoder_train_frame(v2), n_action=19, n_point=10
    )
    test_feat = _build_test_features(test_raw, semi, encoders).sort_values(
        "rally_uid"
    ).reset_index(drop=True)

    feats = [c for c in v2.columns if c not in META]
    covered = [c for c in feats if c in test_feat.columns]
    missing = [c for c in feats if c not in test_feat.columns]
    print(f"[leak_v2] feats={len(feats)} test-covered={len(covered)} "
          f"missing={len(missing)} {missing[:8]}", flush=True)
    feats = covered

    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap_uids = np.sort(old_sgp.index.to_numpy())
    ov = test_feat[test_feat["rally_uid"].isin(overlap_uids)].reset_index(drop=True)
    assert len(ov) == 1236, f"overlap rows {len(ov)} != 1236"
    x_ov = ov[feats].copy()
    x_ov["_sgp"] = ov["rally_uid"].map(old_sgp).astype(float).to_numpy()
    print(f"[leak_v2] overlap test rows={len(ov)} ({time.time()-t0:.0f}s)", flush=True)

    # ---------- honest OOF (samson seed x fold scheme) ----------
    n_a, n_p = 19, 10
    oof_a = np.zeros((len(v2), n_a), dtype=np.float32)
    oof_p = np.zeros((len(v2), n_p), dtype=np.float32)
    ya = v2["y_actionId"].to_numpy()
    yp = v2["y_pointId"].to_numpy()
    ys = v2["y_serverGetPoint"].to_numpy()

    for seed in SEEDS:
        part = ROOT / f"leak_v2_oof_seed{seed}.npz"
        if part.exists():
            z = np.load(part)
            oof_a[z["rows"]] = z["oof_action"]
            oof_p[z["rows"]] = z["oof_point"]
            print(f"[leak_v2] seed {seed}: loaded cached ({time.time()-t0:.0f}s)", flush=True)
            continue
        sub = v2[v2["seed"] == seed]
        rows_all = np.zeros(len(sub), dtype=np.int64)
        pa = np.zeros((len(sub), n_a), dtype=np.float32)
        pp = np.zeros((len(sub), n_p), dtype=np.float32)
        for fold in sorted(sub["fold"].unique()):
            tr = sub[sub["fold"] != fold].index.to_numpy()
            va = sub[sub["fold"] == fold].index.to_numpy()
            x_tr = v2.iloc[tr][feats].copy()
            x_va = v2.iloc[va][feats].copy()
            x_tr["_sgp"] = ys[tr].astype(float)
            x_va["_sgp"] = ys[va].astype(float)
            pos = np.searchsorted(sub.index.to_numpy(), va)  # positions within sub
            pa[pos] = fit_multi(x_tr, ya[tr], x_va, TARGET_ACTION_CLASSES, 2026 + fold)
            pp[pos] = fit_multi(x_tr, yp[tr], x_va, TARGET_POINT_CLASSES, 3026 + fold)
            rows_all[pos] = va
            print(f"[leak_v2] seed={seed} fold={fold} done ({time.time()-t0:.0f}s)", flush=True)
        oof_a[rows_all] = pa
        oof_p[rows_all] = pp
        np.savez_compressed(part, rows=rows_all, oof_action=pa, oof_point=pp)

    from sklearn.metrics import f1_score
    f_a = f1_score(ya, oof_a.argmax(1), labels=TARGET_ACTION_CLASSES,
                   average="macro", zero_division=0)
    f_p = f1_score(yp, oof_p.argmax(1), labels=TARGET_POINT_CLASSES,
                   average="macro", zero_division=0)
    print(f"[leak_v2] honest OOF action={f_a:.4f} point={f_p:.4f}", flush=True)

    np.savez_compressed(
        ROOT / "leak_v2_oof.npz",
        rally_uid=v2["rally_uid"].to_numpy(),
        seed=v2["seed"].to_numpy(),
        fold=v2["fold"].to_numpy(),
        target_strikeNumber=v2["target_strikeNumber"].to_numpy(),
        prefix_len=v2["prefix_len"].to_numpy() if "prefix_len" in v2.columns
        else np.full(len(v2), -1),
        y_action=ya, y_point=yp, y_server=ys,
        oof_action=oof_a, oof_point=oof_p,
        oof_action_macro=f_a, oof_point_macro=f_p,
    )

    # ---------- pooled full-fit test predictions (2 random seeds averaged) ----------
    x_all = v2[feats].copy()
    x_all["_sgp"] = ys.astype(float)
    test_a = np.zeros((len(ov), n_a))
    test_p = np.zeros((len(ov), n_p))
    for s in (2026, 12026):
        ma = fit_multi(x_all, ya, x_ov, TARGET_ACTION_CLASSES, s)
        test_a += ma
        mp = fit_multi(x_all, yp, x_ov, TARGET_POINT_CLASSES, s + 1000)
        test_p += mp
        print(f"[leak_v2] full-fit seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    test_a /= 2.0
    test_p /= 2.0

    np.savez_compressed(
        ROOT / "leak_v2_test.npz",
        rally_uid=ov["rally_uid"].to_numpy(),
        action_probs=test_a,
        point_probs=test_p,
    )
    print(f"[leak_v2] wrote leak_v2_oof.npz + leak_v2_test.npz ({time.time()-t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
