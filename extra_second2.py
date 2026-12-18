"""Extra-data second model v2: another_data + test-prefix pairs (action/point only).

Same as extra_second.py but the extra pool also includes the 3,823
(prefix -> next visible stroke) pairs from test_new.csv (all visible strokes
are labeled; same distribution as deployment queries — pilot +0.0095 overall).
serverGetPoint is unknown for test -> pairs only augment action/point fits
(samson's produce_testpfx_lgbm_oof.py approach).

Outputs: extra_second2_oof.npz (v2-row aligned) + extra_second2_test.npz.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
SAM = ROOT / "samson"
DATA = SAM / "AI CUP競賽資料集"

sys.path.insert(0, str(SAM))
from extra_second import (  # noqa: E402
    build_extra_pairs,
    fit_multiclass_full,
    norm_another,
)
from scripts.make_lgbm_submission import align_proba, build_test_dataset  # noqa: E402
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
)


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test_new.csv")
    v2 = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet")

    test_feat = build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    feats = [c for c in v2.columns
             if c not in {"rally_uid", "seed", "fold", "match", "target_strikeNumber",
                          "y_actionId", "y_pointId", "y_serverGetPoint"}
             and c in test_feat.columns]
    print(f"[extra2] v2 rows={len(v2)} feats={len(feats)} test={len(test_feat)}", flush=True)

    an_tr = norm_another(pd.read_csv(SAM / "another_data" / "train.csv"))
    an_te = norm_another(pd.read_csv(SAM / "another_data" / "test.csv"))
    extra = pd.concat(
        [build_extra_pairs(an_tr), build_extra_pairs(an_te),
         build_extra_pairs(test)],  # test-prefix pairs (all labels visible)
        ignore_index=True,
    )
    missing = [c for c in feats if c not in extra.columns]
    print(f"[extra2] extra pairs={len(extra)} (incl. 3,823 test-prefix) "
          f"missing-feats={len(missing)}/{len(feats)}", flush=True)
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
        print(f"[extra2] fold {fold}: train={len(xa)} valid={len(va)} "
              f"action={f_a:.4f} point={f_p:.4f} ({time.time()-t0:.0f}s)", flush=True)

    f_a = f1_score(ya, oof_a.argmax(1), labels=TARGET_ACTION_CLASSES,
                   average="macro", zero_division=0)
    f_p = f1_score(yp, oof_p.argmax(1), labels=TARGET_POINT_CLASSES,
                   average="macro", zero_division=0)
    print(f"[extra2] OOF action={f_a:.4f} point={f_p:.4f}", flush=True)

    np.savez_compressed(
        ROOT / "extra_second2_oof.npz",
        rally_uid=v2["rally_uid"].to_numpy(),
        target_strikeNumber=v2["target_strikeNumber"].to_numpy(),
        prefix_len=v2["prefix_len"].to_numpy(),
        fold=fold_arr,
        action_probs=oof_a,
        point_probs=oof_p,
        y_action=ya,
        y_point=yp,
        oof_action_macro=f_a,
        oof_point_macro=f_p,
    )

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
        print(f"[extra2] full-fit seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    test_a /= 2.0
    test_p /= 2.0

    np.savez_compressed(
        ROOT / "extra_second2_test.npz",
        rally_uid=test_feat["rally_uid"].to_numpy(),
        action_probs=test_a,
        point_probs=test_p,
    )
    print(f"[extra2] wrote extra_second2_oof.npz + extra_second2_test.npz "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
