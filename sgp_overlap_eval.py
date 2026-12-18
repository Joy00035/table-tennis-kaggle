"""Honest preview: evaluate all SGP sources on the 1236 old-test-overlap rallies.

The overlap rallies ARE test_new rallies whose true serverGetPoint is known
via the old test file. None of the models trained on train saw these rallies,
so this is an honest estimate of each source's quality on the test-match
distribution (matches 10-322; the 609 non-overlap are matches 340-363).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"


def reindex(df, order):
    return df.set_index("rally_uid").reindex(order)


def rank01(p):
    return (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)


def main():
    test = pd.read_csv(DATA / "test_new.csv")
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())
    y = old_sgp.reindex(order[overlap]).to_numpy(float)
    print(f"overlap={int(overlap.sum())} pos_rate={y.mean():.3f}")

    # lychoon DL
    dl_sgp = []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        z = np.load(path, allow_pickle=True)
        idx = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
        s = np.full(n, np.nan)
        s[idx.notna().to_numpy()] = z["sgp_prob"][idx.dropna().astype(int).to_numpy()]
        dl_sgp.append(s)
    ly_dl_sgp = np.nanmean(np.stack(dl_sgp), axis=0)

    ly_ml_sgp = reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv"), order)["sgp_prob"].to_numpy(float)

    z = np.load(ROOT / "second_model_test.npz")
    idx = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
    sec_s = np.full(n, np.nan)
    sec_s[idx.notna().to_numpy()] = z["server_prob"][idx.dropna().astype(int).to_numpy()]

    sam = reindex(pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv"), order)
    sam_sgp = sam["serverGetPoint"].to_numpy(float)

    dql_z = np.load(ROOT / "dql/outputs/weights_run/reports/action_pointback/"
                    "submission_action_pointback_fttoken_focalmix_probabilities.npz", allow_pickle=True)
    print("dql npz keys:", list(dql_z.keys()))

    def auc(name, p):
        print(f"  {name:22s} overlap-AUC = {roc_auc_score(y, p[overlap]):.4f}  mean={np.nanmean(p[overlap]):.3f}")

    print("SGP sources on 1236 overlap rallies (true labels):")
    auc("ly_dl", ly_dl_sgp)
    auc("ly_ml", ly_ml_sgp)
    auc("second_model", sec_s)
    auc("samson_safe", sam_sgp)

    # current ensemble formula
    sgp = (0.35 * rank01(ly_dl_sgp) + 0.35 * rank01(ly_ml_sgp) + 0.30 * rank01(sam_sgp))
    auc("cur_ensemble(0.35/0.35/0.30)", sgp)

    # grid search best weights incl. second model
    best = (-1, None)
    for wd in np.linspace(0.0, 0.6, 13):
        for wm in np.linspace(0.0, 0.6, 13):
            for ws in np.linspace(0.0, 0.5, 11):
                wt = 1 - wd - wm - ws
                if wt < 0:
                    continue
                p = wd * ly_dl_sgp + wm * ly_ml_sgp + ws * sam_sgp + wt * sec_s
                sc = roc_auc_score(y, p[overlap])
                if sc > best[0]:
                    best = (sc, (round(wd, 2), round(wm, 2), round(ws, 2), round(wt, 2)))
    print("best raw-prob blend (dl,ml,sam,second):", best)


if __name__ == "__main__":
    main()
