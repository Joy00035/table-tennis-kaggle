"""Architecture-decision experiments.

Exp 1: honest value of serverGetPoint (true / OOF-predicted) as a feature for
       action/point, using samson's own seed x fold scheme (te_* stay OOF-safe).
Exp 2: value of adding old-test rallies (true SGP + prefix-stroke rows) to
       training for SGP prediction on held-out old-test matches (simulates the
       609 non-overlap rallies from new matches).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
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
from scripts.make_lgbm_submission import build_test_dataset  # noqa: E402
from scripts.feature_semisupervised import build_player_feature_dist  # noqa: E402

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


def fit_binary(x_tr, y_tr, seed, n_est=240, leaves=31):
    y_tr = np.asarray(y_tr).astype(int)
    pos = max(int((y_tr == 1).sum()), 1)
    neg = max(int((y_tr == 0).sum()), 1)
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=n_est, learning_rate=0.035,
        num_leaves=leaves, min_child_samples=30, subsample=0.9,
        colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=0.2,
        random_state=seed, n_jobs=-1, scale_pos_weight=neg / pos, verbosity=-1,
    )
    model.fit(x_tr, y_tr)
    return model.predict_proba(x_tr)[:, 1], model


# --------------------------------------------------------------------------
# Experiment 1: honest leak-feature value with samson seed x fold scheme
# --------------------------------------------------------------------------
def exp1(seeds=(11, 22)):
    t0 = time.time()
    df = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet")
    test = pd.read_csv(DATA / "test_new.csv")
    test_prefix = test.groupby("rally_uid").size().value_counts(normalize=True)

    def make_w(d):
        pc = d["prefix_len"].value_counts(normalize=True)
        raw = d["prefix_len"].map(test_prefix).fillna(0.0) / d["prefix_len"].map(pc)
        return (raw / raw.sum()).to_numpy()

    feats = [c for c in df.columns if c not in META]
    df = df[df["seed"].isin(seeds)].reset_index(drop=True)
    print(f"[exp1] rows={len(df)} seeds={seeds} features={len(feats)}", flush=True)

    ya = df["y_actionId"].to_numpy()
    yp = df["y_pointId"].to_numpy()
    ys = df["y_serverGetPoint"].to_numpy()

    n_a, n_p = 19, 10
    res = {k: np.zeros((len(df), n)) for k, n in
           [("a_base", n_a), ("a_leak", n_a), ("p_base", n_p), ("p_leak", n_p), ("p_pred", n_p)]}
    sgp_oof = np.zeros(len(df))
    w_all = make_w(df)

    for seed in seeds:
        sub = df[df["seed"] == seed]
        for fold in sorted(sub["fold"].unique()):
            tr = sub[sub["fold"] != fold].index.to_numpy()
            va = sub[sub["fold"] == fold].index.to_numpy()
            x_tr, x_va = df.iloc[tr][feats], df.iloc[va][feats]
            s_tr, s_va = ys[tr].astype(float), ys[va].astype(float)

            # honest OOF SGP for this fold (never sees fold rallies)
            _, mdl = fit_binary(x_tr, ys[tr], 4026 + fold)
            sgp_oof[va] = mdl.predict_proba(x_va)[:, 1]

            res["a_base"][va] = fit_multi(x_tr, ya[tr], x_va, TARGET_ACTION_CLASSES, 2026 + fold)
            res["p_base"][va] = fit_multi(x_tr, yp[tr], x_va, TARGET_POINT_CLASSES, 3026 + fold)

            xa_tr, xa_va = x_tr.copy(), x_va.copy()
            xa_tr["_sgp"] = s_tr
            xa_va["_sgp"] = s_va
            res["a_leak"][va] = fit_multi(xa_tr, ya[tr], xa_va, TARGET_ACTION_CLASSES, 2026 + fold)
            res["p_leak"][va] = fit_multi(xa_tr, yp[tr], xa_va, TARGET_POINT_CLASSES, 3026 + fold)

            xp_tr, xp_va = x_tr.copy(), x_va.copy()
            xp_tr["_sgp"] = sgp_oof[tr]
            xp_va["_sgp"] = sgp_oof[va]
            res["p_pred"][va] = fit_multi(xp_tr, yp[tr], xp_va, TARGET_POINT_CLASSES, 3026 + fold)
            print(f"[exp1] seed={seed} fold={fold} done ({time.time()-t0:.0f}s)", flush=True)

    out = {}
    for name, y, n_cls in [("action", ya, 19), ("point", yp, 10)]:
        for cond in (["base", "leak"] if name == "action" else ["base", "leak", "pred"]):
            pred = res[("a" if name == "action" else "p") + "_" + cond].argmax(1)
            out[f"{name}_{cond}_weighted"] = wmacro_f1(y, pred, w_all, range(n_cls))
        print(f"[exp1] {name}: " + " | ".join(
            f"{c}={out[f'{name}_{c}_weighted']:.4f}" for c in
            (["base", "leak"] if name == "action" else ["base", "leak", "pred"])), flush=True)
    sgp_auc = roc_auc_score(ys, sgp_oof)
    out["sgp_oof_auc_unweighted"] = sgp_auc
    print(f"[exp1] sgp OOF AUC = {sgp_auc:.4f}", flush=True)
    return out


# --------------------------------------------------------------------------
# Experiment 2: transductive SGP (train + old test) on held-out old matches
# --------------------------------------------------------------------------
def exp2():
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    test_new = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")

    v2 = pd.read_parquet(SAM / "artifacts" / "prefix_train_v2.parquet")
    seed_rows = v2[v2["seed"] == 11].reset_index(drop=True)  # one cut/rally, train matches

    old_feats = build_test_dataset(old).sort_values("rally_uid").reset_index(drop=True)
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    old_feats["y_server"] = old_feats["rally_uid"].map(old_sgp).astype(int)
    old_feats["match"] = old_feats["rally_uid"].map(old.groupby("rally_uid")["match"].first())

    # player-dist features (train + test_new prefixes; no labels used)
    plr = build_player_feature_dist(train, test_new).set_index("gamePlayerId")
    plr_cols = [c for c in plr.columns if c != "gamePlayerId"]
    for d in (seed_rows, old_feats):
        for c in plr_cols:
            if c not in d.columns:
                d[c] = d["next_gamePlayerId_inferred"].map(plr[c]).fillna(0.0)

    common = [c for c in seed_rows.columns
              if c in old_feats.columns and c not in META | {"y_server", "target_strikeNumber"}]
    common = [c for c in common if not c.startswith(("te_", "plr_"))] + \
             [c for c in common if c.startswith("plr_")]
    print(f"[exp2] train rows={len(seed_rows)} old rows={len(old_feats)} feats={len(common)}", flush=True)

    matches = np.sort(old_feats["match"].unique())
    rng = np.random.RandomState(7)
    perm = rng.permutation(len(matches))
    groups = [matches[perm[i::5]] for i in range(5)]

    aucs = {"train_only": [], "with_oldtest": []}
    for g, mm in enumerate(groups):
        va_mask = old_feats["match"].isin(mm).to_numpy()
        tr_old = old_feats[~va_mask]
        y_va = old_feats.loc[va_mask, "y_server"].to_numpy()
        x_va = old_feats.loc[va_mask, common]

        base = seed_rows[common]
        yb = seed_rows["y_serverGetPoint"].to_numpy()

        for cond in ("train_only", "with_oldtest"):
            if cond == "train_only":
                x_tr, y_tr = base, yb
            else:
                x_tr = pd.concat([base, tr_old[common]], ignore_index=True)
                y_tr = np.concatenate([yb, tr_old["y_server"].to_numpy()])
            _, mdl = fit_binary(x_tr, y_tr, 4026 + g)
            p = mdl.predict_proba(x_va)[:, 1]
            aucs[cond].append(roc_auc_score(y_va, p))
        print(f"[exp2] group {g}: train_only={aucs['train_only'][-1]:.4f} "
              f"with_oldtest={aucs['with_oldtest'][-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    out = {k: float(np.mean(v)) for k, v in aucs.items()}
    out["delta"] = out["with_oldtest"] - out["train_only"]
    print(f"[exp2] mean: train_only={out['train_only']:.4f} with_oldtest={out['with_oldtest']:.4f} "
          f"delta={out['delta']:+.4f}", flush=True)
    return out


if __name__ == "__main__":
    results = {"exp1": exp1(), "exp2": exp2()}
    (ROOT / "arch_experiments.json").write_text(json.dumps(results, indent=2))
    print("wrote arch_experiments.json")
    print(json.dumps(results, indent=2))
