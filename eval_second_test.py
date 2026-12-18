"""Evaluate second-model test predictions and SGP blend on old-test overlap."""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"
OLD = DATA / "Reference_Only_Old_Test_Data" / "test.csv"


def reindex(df: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    return df.set_index("rally_uid").reindex(order)


def main() -> None:
    test = pd.read_csv(DATA / "test_new.csv")
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)
    old = pd.read_csv(OLD)
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())
    y = old_sgp.reindex(order[overlap]).to_numpy(float)
    print("overlap", int(overlap.sum()))

    # second model
    z = np.load(ROOT / "second_model_test.npz")
    idx = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
    pos = idx.dropna().astype(int).to_numpy()
    ok = idx.notna().to_numpy()
    sec_a = np.zeros((n, 19), float)
    sec_p = np.zeros((n, 10), float)
    sec_s = np.full(n, np.nan)
    sec_a[ok] = z["action_probs"][pos]
    sec_p[ok] = z["point_probs"][pos]
    sec_s[ok] = z["server_prob"][pos]
    assert not np.isnan(sec_s).any()

    # lychoon DL
    dl_actions, dl_points, dl_sgp = [], [], []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        zz = np.load(path, allow_pickle=True)
        ii = pd.Series(np.arange(len(zz["rally_uid"])), index=zz["rally_uid"]).reindex(order)
        a = np.zeros((n, 19)); p = np.zeros((n, 10)); s = np.full(n, np.nan)
        k = ii.notna().to_numpy(); pp = ii.dropna().astype(int).to_numpy()
        a[k] = zz["action_probs"][pp]; p[k] = zz["point_probs"][pp]; s[k] = zz["sgp_prob"][pp]
        dl_actions.append(a); dl_points.append(p); dl_sgp.append(s)
    ly_dl_sgp = np.nanmean(np.stack(dl_sgp), axis=0)
    ly_dl_a = np.mean(dl_actions, axis=0)[:, :15]
    ly_dl_a = ly_dl_a / ly_dl_a.sum(1, keepdims=True)
    ly_dl_p = np.mean(dl_points, axis=0)
    ly_dl_p = ly_dl_p / ly_dl_p.sum(1, keepdims=True)

    ly_ml_sgp = reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv"), order)["sgp_prob"].to_numpy(float)
    ly_ml_a = reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv"), order)[[f"p_a{i}" for i in range(17)]].to_numpy(float)[:, :15]
    ly_ml_a = ly_ml_a / ly_ml_a.sum(1, keepdims=True)
    ly_ml_p = reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/point_proba_test.csv"), order)[[f"p_p{i}" for i in range(10)]].to_numpy(float)
    ly_ml_p = ly_ml_p / ly_ml_p.sum(1, keepdims=True)

    sam = reindex(pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv"), order)
    sam_sgp = sam["serverGetPoint"].to_numpy(float)

    def auc(p, mask=overlap):
        return float(roc_auc_score(y, p[mask]))

    print("SGP overlap AUC")
    for name, p in [
        ("ly_dl", ly_dl_sgp), ("ly_ml", ly_ml_sgp), ("samson", sam_sgp),
        ("second", sec_s),
    ]:
        print(f"  {name:8s} {auc(p):.4f}")

    base = 0.40 * ly_dl_sgp + 0.40 * ly_ml_sgp + 0.20 * sam_sgp
    print("base 0.4/0.4/0.2", auc(base))
    best = (-1, None)
    for w in np.linspace(0, 0.6, 61):
        p = (1 - w) * base + w * sec_s
        sc = auc(p)
        if sc > best[0]:
            best = (sc, float(w))
    print("base + second best", best)

    # also optimize all four with coarse grid around existing
    best4 = (-1, None)
    for wd in np.linspace(0.2, 0.6, 9):
        for wm in np.linspace(0.2, 0.6, 9):
            for ws in np.linspace(0.0, 0.4, 5):
                wt = 1 - wd - wm - ws
                if wt < -1e-9:
                    continue
                p = wd * ly_dl_sgp + wm * ly_ml_sgp + ws * sam_sgp + wt * sec_s
                sc = auc(p)
                if sc > best4[0]:
                    best4 = (sc, (float(wd), float(wm), float(ws), float(wt)))
    print("4-way best", best4)

    # action/point distributions
    sec_ap = sec_a[:, :15].argmax(1)
    sec_pp = sec_p.argmax(1)
    print("second action dist", pd.Series(sec_ap).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("second point  dist", pd.Series(sec_pp).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("second sgp mean", round(float(sec_s.mean()), 4))

    # agreement with current ensemble / sources
    cur = pd.read_csv(ROOT / "submission.csv").set_index("rally_uid").reindex(order)
    cur_a = cur["actionId"].to_numpy()
    cur_p = cur["pointId"].to_numpy()
    dql_z = np.load(
        ROOT
        / "dql/outputs/weights_run/reports/action_pointback/"
        "submission_action_pointback_fttoken_focalmix_probabilities.npz"
    )
    dql_a = np.zeros((n, 15), float)
    di = pd.Series(np.arange(len(dql_z["rally_uid"])), index=dql_z["rally_uid"]).reindex(order)
    dql_a[di.notna().to_numpy()] = dql_z["blended_action"][di.dropna().astype(int).to_numpy()]
    dql_ap = dql_a.argmax(1)
    print("action agree current", round(float((sec_ap == cur_a).mean()), 4),
          "dql", round(float((sec_ap == dql_ap).mean()), 4),
          "samson", round(float((sec_ap == sam["actionId"].to_numpy()).mean()), 4),
          "ly_dl", round(float((sec_ap == ly_dl_a.argmax(1)).mean()), 4),
          "ly_ml", round(float((sec_ap == ly_ml_a.argmax(1)).mean()), 4))
    print("point agree current", round(float((sec_pp == cur_p).mean()), 4),
          "samson", round(float((sec_pp == sam["pointId"].to_numpy()).mean()), 4),
          "ly_dl", round(float((sec_pp == ly_dl_p.argmax(1)).mean()), 4),
          "ly_ml", round(float((sec_pp == ly_ml_p.argmax(1)).mean()), 4))


if __name__ == "__main__":
    main()
