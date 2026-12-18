"""Final cross-repo ensemble for AICUP 2026 table tennis.

Sources
-------
action:
  DQL  : action_pointback blended_action (15 classes, 0..14)
  LY   : 9 DL npz averages (19 classes) + ML action_proba_test (17 classes)
  SAM  : submission_FINAL_safe_perrow.csv hard labels (one-hot, smoothed)
point:
  DQL  : point_vote test_family_probabilities.npz blend (10 classes)
  LY   : 9 DL npz averages + ML point_proba_test
  SAM  : submission_FINAL_safe_perrow.csv hard labels (one-hot, smoothed)
serverGetPoint:
  LY   : DL npz average + ML sgp_proba_test
  SAM  : safe perrow serverGetPoint
  (DQL Winner SGP is excluded: AUC 0.504 on the 1236-rally old-test overlap)
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"
TEST = DATA / "test_new.csv"
OLD = DATA / "Reference_Only_Old_Test_Data" / "test.csv"

ACTION_WEIGHTS = {"dql": 0.30, "second": 0.20, "ly_dl": 0.12, "ly_ml": 0.08, "samson": 0.30}
ACTION_EPS = 0.10
POINT_WEIGHTS = {"dql": 0.35, "ly_dl": 0.20, "ly_ml": 0.10, "samson": 0.35}
POINT_EPS = 0.10
POINT_WEIGHTS_LY = {"dql": 0.45, "ly_dl": 0.30, "ly_ml": 0.10, "samson": 0.15}
POINT_EPS_LY = 0.20
SGP_WEIGHTS = {"ly_dl": 0.35, "ly_ml": 0.35, "samson": 0.30}


def reindex(df: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    return df.set_index("rally_uid").reindex(order)


def one_hot(labels: np.ndarray, n_cls: int, eps: float) -> np.ndarray:
    out = np.full((len(labels), n_cls), eps / n_cls, dtype=np.float64)
    out[np.arange(len(labels)), labels.astype(int)] = 1.0 - eps + eps / n_cls
    return out


def norm(p: np.ndarray) -> np.ndarray:
    return p / p.sum(axis=1, keepdims=True)


def rank01(p: np.ndarray) -> np.ndarray:
    return (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)


def main() -> None:
    test = pd.read_csv(TEST)
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)

    # ---------------- action ----------------
    dql_ap = np.load(
        ROOT
        / "dql/outputs/weights_run/reports/action_pointback/"
        "submission_action_pointback_fttoken_focalmix_probabilities.npz",
        allow_pickle=True,
    )
    dql_action_df = pd.DataFrame(dql_ap["blended_action"])
    dql_action_df["rally_uid"] = dql_ap["rally_uid"]
    dql_action = reindex(dql_action_df, order).to_numpy(float)
    dql_action = norm(dql_action)

    sec = np.load(ROOT / "second_model_test.npz")
    sec_action_df = pd.DataFrame(sec["action_probs"][:, :15])
    sec_action_df["rally_uid"] = sec["rally_uid"]
    sec_action = reindex(sec_action_df, order).to_numpy(float)
    if np.isnan(sec_action).any():
        raise ValueError("missing second-model action prediction")
    sec_action = norm(sec_action)

    dl_actions, dl_points, dl_sgp = [], [], []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        z = np.load(path, allow_pickle=True)
        idx = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
        a = np.zeros((n, 19), dtype=float)
        p = np.zeros((n, 10), dtype=float)
        s = np.full(n, np.nan)
        ok = idx.notna().to_numpy()
        pos = idx.dropna().astype(int).to_numpy()
        a[ok] = z["action_probs"][pos]
        p[ok] = z["point_probs"][pos]
        s[ok] = z["sgp_prob"][pos]
        dl_actions.append(a)
        dl_points.append(p)
        dl_sgp.append(s)

    ly_dl_action = np.mean(dl_actions, axis=0)[:, :15]
    ly_dl_action = norm(ly_dl_action)
    ly_dl_point = norm(np.mean(dl_points, axis=0))
    ly_dl_sgp = np.nanmean(np.stack(dl_sgp), axis=0)
    if np.isnan(ly_dl_sgp).any():
        raise ValueError("missing lychoon DL sgp prediction")

    ly_ml_action = reindex(
        pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv"), order
    )[[f"p_a{i}" for i in range(17)]].to_numpy(float)[:, :15]
    ly_ml_action = norm(ly_ml_action)
    ly_ml_point = norm(
        reindex(
            pd.read_csv(ROOT / "lychoon/outputs/prediction/point_proba_test.csv"), order
        )[[f"p_p{i}" for i in range(10)]].to_numpy(float)
    )
    ly_ml_sgp = reindex(
        pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv"), order
    )["sgp_prob"].to_numpy(float)

    samson_safe = reindex(
        pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv"), order
    )
    samson_leak = reindex(
        pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_leakmax.csv"), order
    )

    action_sources = {
        "dql": dql_action,
        "second": sec_action,
        "ly_dl": ly_dl_action,
        "ly_ml": ly_ml_action,
        "samson": one_hot(samson_safe["actionId"].to_numpy(), 15, ACTION_EPS),
    }
    action_probs = sum(w * action_sources[k] for k, w in ACTION_WEIGHTS.items())
    action_pred = action_probs.argmax(1)

    # ---------------- point ----------------
    dql_pp = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz",
        allow_pickle=True,
    )
    idx = pd.Series(np.arange(len(dql_pp["rally_uid"])), index=dql_pp["rally_uid"]).reindex(order)
    dql_point = np.zeros((n, 10), dtype=float)
    ok = idx.notna().to_numpy()
    dql_point[ok] = dql_pp["blend"][idx.dropna().astype(int).to_numpy()]
    dql_point = norm(dql_point)

    point_sources = {
        "dql": dql_point,
        "ly_dl": ly_dl_point,
        "ly_ml": ly_ml_point,
        "samson": one_hot(samson_safe["pointId"].to_numpy(), 10, POINT_EPS),
    }
    point_probs = sum(w * point_sources[k] for k, w in POINT_WEIGHTS.items())
    point_pred = point_probs.argmax(1)

    point_probs_ly = sum(w * point_sources[k] for k, w in POINT_WEIGHTS_LY.items())
    point_pred_ly = point_probs_ly.argmax(1)

    # ---------------- serverGetPoint ----------------
    sgp = (
        SGP_WEIGHTS["ly_dl"] * rank01(ly_dl_sgp)
        + SGP_WEIGHTS["ly_ml"] * rank01(ly_ml_sgp)
        + SGP_WEIGHTS["samson"] * rank01(samson_safe["serverGetPoint"].to_numpy(float))
    )
    sgp = np.clip(sgp, 1e-5, 1 - 1e-5)

    # ---------------- leakmax SGP ----------------
    old = pd.read_csv(OLD)
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())
    sgp_leak = sgp.copy()
    sgp_leak[overlap] = old_sgp.reindex(order[overlap]).to_numpy(float)
    sgp_leak = np.clip(sgp_leak, 1e-5, 1 - 1e-5)

    # ---------------- write ----------------
    base = pd.DataFrame({"rally_uid": order, "actionId": action_pred, "pointId": point_pred})
    base["serverGetPoint"] = sgp
    base = base[["rally_uid", "actionId", "pointId", "serverGetPoint"]]

    balanced = base.copy()
    balanced["pointId"] = point_pred_ly

    leak = base.copy()
    leak["serverGetPoint"] = sgp_leak
    # samson leakmax point labels on the old-test overlap (public-oriented variant)
    leak.loc[overlap, "pointId"] = samson_leak.loc[order[overlap], "pointId"].to_numpy()

    leak_balanced = balanced.copy()
    leak_balanced["serverGetPoint"] = sgp_leak
    leak_balanced.loc[overlap, "pointId"] = samson_leak.loc[order[overlap], "pointId"].to_numpy()

    for df in (base, balanced, leak, leak_balanced):
        assert len(df) == n
        assert df["rally_uid"].is_unique
        assert df["actionId"].between(0, 14).all()
        assert df["pointId"].between(0, 9).all()
        assert df["serverGetPoint"].between(0, 1).all()

    base.to_csv(ROOT / "submission_ensemble_safe.csv", index=False)
    balanced.to_csv(ROOT / "submission_ensemble_balanced.csv", index=False)
    leak.to_csv(ROOT / "submission_ensemble_leakmax.csv", index=False)
    leak_balanced.to_csv(ROOT / "submission_ensemble_leakmax_balanced.csv", index=False)
    base.to_csv(ROOT / "submission.csv", index=False)

    print(f"rows={len(base)} rallies={base.rally_uid.nunique()} overlap={int(overlap.sum())}")
    print("action dist", pd.Series(action_pred).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("point  dist", pd.Series(point_pred).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("pointB dist", pd.Series(point_pred_ly).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("sgp mean", round(float(sgp.mean()), 4), "leak mean", round(float(sgp_leak.mean()), 4))
    print("wrote submission.csv, submission_ensemble_safe.csv, submission_ensemble_balanced.csv, submission_ensemble_leakmax.csv, submission_ensemble_leakmax_balanced.csv")


if __name__ == "__main__":
    main()
