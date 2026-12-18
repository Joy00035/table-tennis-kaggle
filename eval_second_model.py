"""Evaluate second-model OOF and blend with DQL OOF."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"


def wmacro_f1(y: np.ndarray, pred: np.ndarray, w: np.ndarray, classes: range) -> float:
    f1s = []
    for c in classes:
        tp = w[(y == c) & (pred == c)].sum()
        fp = w[(y != c) & (pred == c)].sum()
        fn = w[(y == c) & (pred != c)].sum()
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den > 0 else 0.0)
    return float(np.mean(f1s))


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test_new.csv")

    oof = np.load(ROOT / "second_model_oof.npz")
    s = pd.DataFrame({
        "rally_uid": oof["rally_uid"],
        "prefix_len": oof["prefix_len"],
        "target_strikeNumber": oof["target_strikeNumber"],
        "y_action": oof["y_action"],
        "y_point": oof["y_point"],
        "y_server": oof["y_server"],
    })
    for c in range(19):
        s[f"sa_{c}"] = oof["action_probs"][:, c]
    for c in range(10):
        s[f"sp_{c}"] = oof["point_probs"][:, c]
    s["ss"] = oof["server_prob"]

    # DQL action OOF
    da = pd.read_csv(ROOT / "dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv")
    da = da[da["context_start"] == 0].copy()
    da["target_strikeNumber"] = da["prefix_len"] + 1
    da = da.merge(
        train[["rally_uid", "strikeNumber", "actionId"]],
        left_on=["rally_uid", "target_strikeNumber"],
        right_on=["rally_uid", "strikeNumber"],
        how="left",
    )
    assert da["actionId"].notna().all()
    for c in range(15):
        da[f"da_{c}"] = da[f"final_action_action_prob_{c}"]
    da = da[["rally_uid", "prefix_len", "actionId", "fold"] + [f"da_{c}" for c in range(15)]]

    # DQL point OOF
    dp = pd.read_csv(ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_metadata.csv")
    pz = np.load(ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz")
    for c in range(10):
        dp[f"dpb_{c}"] = pz["prob_baseline"][:, c]
        dp[f"dph_{c}"] = pz["prob_hgt_lite"][:, c]
        dp[f"dpi_{c}"] = pz["prob_interaction_fm"][:, c]
    dp = dp.rename(columns={"true_point": "pointId"})

    # Test prefix weights
    test_prefix = test.groupby("rally_uid").size().value_counts(normalize=True)
    print("test prefix dist", test_prefix.sort_index().to_dict())

    def make_w(df: pd.DataFrame) -> np.ndarray:
        pc = df["prefix_len"].value_counts(normalize=True)
        raw = df["prefix_len"].map(test_prefix).fillna(0.0) / df["prefix_len"].map(pc)
        return (raw / raw.sum()).to_numpy()

    # second alone
    w_s = make_w(s)
    pred_a = s[[f"sa_{c}" for c in range(19)]].to_numpy().argmax(1)
    pred_p = s[[f"sp_{c}" for c in range(10)]].to_numpy().argmax(1)
    res = {
        "second_action_wf1": wmacro_f1(s["y_action"].to_numpy(), pred_a, w_s, range(19)),
        "second_point_wf1": wmacro_f1(s["y_point"].to_numpy(), pred_p, w_s, range(10)),
        "second_sgp_wauc": float(roc_auc_score(s["y_server"], s["ss"], sample_weight=w_s)),
    }
    print("second alone", res, flush=True)

    # action blend
    m = s.merge(da, on=["rally_uid", "prefix_len"], how="inner")
    print("action matched", len(m), "of", len(s), len(da), flush=True)
    w = make_w(m)
    y = m["y_action"].to_numpy()
    ps = m[[f"sa_{c}" for c in range(19)]].to_numpy()
    pdql = np.zeros((len(m), 19), dtype=np.float32)
    pdql[:, :15] = m[[f"da_{c}" for c in range(15)]].to_numpy()
    best = (-1, None)
    for a in np.linspace(0, 1, 21):
        p = a * pdql + (1 - a) * ps
        sc = wmacro_f1(y, p.argmax(1), w, range(19))
        if sc > best[0]:
            best = (sc, float(a))
    res["action_dql_alone"] = wmacro_f1(y, pdql.argmax(1), w, range(19))
    res["action_blend_best"] = best[0]
    res["action_blend_dql_weight"] = best[1]
    print("action blend", res["action_dql_alone"], best, flush=True)

    # point blend vs each DQL family + simple average
    m = s.merge(dp, on=["rally_uid", "prefix_len"], how="inner")
    print("point matched", len(m), "of", len(s), len(dp), flush=True)
    w = make_w(m)
    y = m["y_point"].to_numpy()
    ps = m[[f"sp_{c}" for c in range(10)]].to_numpy()
    families = {
        "baseline": m[[f"dpb_{c}" for c in range(10)]].to_numpy(),
        "hgt": m[[f"dph_{c}" for c in range(10)]].to_numpy(),
        "interaction": m[[f"dpi_{c}" for c in range(10)]].to_numpy(),
    }
    families["avg"] = sum(families.values()) / 3.0
    for name, pdql in families.items():
        base = wmacro_f1(y, pdql.argmax(1), w, range(10))
        best = (-1, None)
        for a in np.linspace(0, 1, 21):
            p = a * pdql + (1 - a) * ps
            sc = wmacro_f1(y, p.argmax(1), w, range(10))
            if sc > best[0]:
                best = (sc, float(a))
        res[f"point_{name}_alone"] = base
        res[f"point_{name}_blend_best"] = best[0]
        res[f"point_{name}_blend_dql_weight"] = best[1]
        print("point", name, base, best, flush=True)

    (ROOT / "second_model_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
