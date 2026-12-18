"""v3 final ensemble: action may leak (overlap), point NO leak, SGP fusion only.

Reads tune_v3.json (blend weights + nested-honest beta/thresholds + priors).

Deployment per target:
  action:
    overlap   -> 0.50 * prior_correct(tunable_ov, beta_ov) + 0.50 * fixed, argmax
    non-overlap -> 0.50 * prior_correct(tunable_non, beta_non) + 0.50 * fixed, argmax
    fullrule variant -> apply_thresholds(prior_correct(tunable, beta), thr) (no fixed)
  point (ALL rows, no leak):
    main  -> rule: apply_thresholds(prior_correct(tunable_all, beta_p), thr_p)
    fixed variant -> argmax(0.35 * prior_correct(tunable_all, beta_p) + 0.65 * fixed)
  serverGetPoint: rank-avg fusion (ly_dl/ly_ml/samson) — NO leak.

Variants:
  submission_v3_main.csv      - action 50/50 + beta, point rule, sgp fusion
  submission_v3_pointfixed.csv- action 50/50 + beta, point fixed-block argmax
  submission_v3_fullrule.csv  - action rule (no fixed), point rule
  submission_v3_safe.csv      - action non-overlap blend everywhere (no leak)
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"
TEST = DATA / "test_new.csv"
OLD = DATA / "Reference_Only_Old_Test_Data" / "test.csv"

sys.path.insert(0, str(ROOT / "samson"))
from scripts.postprocess import apply_thresholds, prior_correct  # noqa: E402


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
    tune = json.loads((ROOT / "tune_v3.json").read_text())
    test = pd.read_csv(TEST)
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)
    old = pd.read_csv(OLD)
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())

    # ---------------- tunable sources (test side) ----------------
    dql_ap = np.load(
        ROOT / "dql/outputs/weights_run/reports/action_pointback/"
        "submission_action_pointback_fttoken_focalmix_probabilities.npz",
        allow_pickle=True,
    )
    dql_a = pd.DataFrame(dql_ap["blended_action"])
    dql_a["rally_uid"] = dql_ap["rally_uid"]
    dql_action = norm(reindex(dql_a, order).to_numpy(float))

    dql_pp = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz",
        allow_pickle=True,
    )
    idx = pd.Series(np.arange(len(dql_pp["rally_uid"])), index=dql_pp["rally_uid"]).reindex(order)
    dql_point = np.zeros((n, 10), dtype=float)
    ok = idx.notna().to_numpy()
    dql_point[ok] = dql_pp["blend"][idx.dropna().astype(int).to_numpy()]
    dql_point = norm(dql_point)

    sec = np.load(ROOT / "second_model_test.npz")
    s_a = pd.DataFrame(sec["action_probs"][:, :15])
    s_a["rally_uid"] = sec["rally_uid"]
    sec_action = norm(reindex(s_a, order).to_numpy(float))

    ext = np.load(ROOT / "extra_second2_test.npz")
    e_a = pd.DataFrame(ext["action_probs"][:, :15])
    e_a["rally_uid"] = ext["rally_uid"]
    e_p = pd.DataFrame(ext["point_probs"])
    e_p["rally_uid"] = ext["rally_uid"]
    extra_action = norm(reindex(e_a, order).to_numpy(float))
    extra_point = norm(reindex(e_p, order).to_numpy(float))
    assert not np.isnan(extra_action).any() and not np.isnan(extra_point).any()

    lk = np.load(ROOT / "leak_v2_test.npz")
    l_a = pd.DataFrame(lk["action_probs"][:, :15])
    l_a["rally_uid"] = lk["rally_uid"]
    leak_action = reindex(l_a, order).fillna(0.0).to_numpy(float).copy()
    leak_action[~overlap] = 0.0
    assert np.isin(lk["rally_uid"], order).all()
    assert overlap[np.isin(order, lk["rally_uid"])].all()

    src_a = {"d": dql_action, "e": extra_action, "l": leak_action, "s": sec_action}
    src_p = {"d": dql_point, "e": extra_point, "s": np.zeros((n, 10))}

    aw_ov = tune["action_ov"]["weights"]
    aw_non = tune["action_non"]["weights"]
    pw = tune["point_all"]["weights"]
    beta_a_ov = float(tune["action_ov"]["beta"])
    beta_a_non = float(tune["action_non"]["beta"])
    thr_a_ov = np.asarray(tune["action_ov"]["thresholds"], dtype=float)
    thr_a_non = np.asarray(tune["action_non"]["thresholds"], dtype=float)
    beta_p = float(tune["point_all"]["beta"])
    thr_p = np.asarray(tune["point_all"]["thresholds"], dtype=float)
    prior_a = np.asarray(tune["priors"]["action"], dtype=float)
    prior_p = np.asarray(tune["priors"]["point"], dtype=float)

    def tun_a(wts):
        return sum(wts[k] * src_a[k] for k in wts if wts[k] > 0)

    tun_p = sum(pw[k] * src_p[k] for k in pw if pw[k] > 0)

    # ---------------- fixed block ----------------
    dl_actions, dl_points, dl_sgp = [], [], []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        z = np.load(path, allow_pickle=True)
        pos = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
        a = np.zeros((n, 19))
        p = np.zeros((n, 10))
        s = np.full(n, np.nan)
        mk = pos.notna().to_numpy()
        a[mk] = z["action_probs"][pos.dropna().astype(int).to_numpy()]
        p[mk] = z["point_probs"][pos.dropna().astype(int).to_numpy()]
        s[mk] = z["sgp_prob"][pos.dropna().astype(int).to_numpy()]
        dl_actions.append(a)
        dl_points.append(p)
        dl_sgp.append(s)
    ly_dl_action = norm(np.mean(dl_actions, axis=0)[:, :15])
    ly_dl_point = norm(np.mean(dl_points, axis=0))
    ly_dl_sgp = np.nanmean(np.stack(dl_sgp), axis=0)
    assert not np.isnan(ly_dl_sgp).any()

    ly_ml_action = norm(
        reindex(
            pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv"), order
        )[[f"p_a{i}" for i in range(17)]].to_numpy(float)[:, :15]
    )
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
    fixed_action = (
        0.12 * ly_dl_action + 0.08 * ly_ml_action
        + 0.30 * one_hot(samson_safe["actionId"].to_numpy(), 15, 0.10)
    )
    fixed_point = (
        0.20 * ly_dl_point + 0.10 * ly_ml_point
        + 0.35 * one_hot(samson_safe["pointId"].to_numpy(), 10, 0.10)
    )

    # ---------------- action ----------------
    tun_ov = prior_correct(tun_a(aw_ov), prior_a, beta_a_ov)
    tun_non = prior_correct(tun_a(aw_non), prior_a, beta_a_non)
    action_leak = 0.50 * tun_non + fixed_action
    action_leak[overlap] = (0.50 * tun_ov + fixed_action)[overlap]
    action_leak_pred = action_leak.argmax(1)
    action_safe_pred = (0.50 * tun_non + fixed_action).argmax(1)

    action_fullrule = np.full(n, -1, dtype=int)
    action_fullrule[~overlap] = apply_thresholds(tun_non[~overlap], thr_a_non)
    action_fullrule[overlap] = apply_thresholds(tun_ov[overlap], thr_a_ov)

    # ---------------- point (no leak, all rows) ----------------
    tun_p_corr = prior_correct(tun_p, prior_p, beta_p)
    point_rule_pred = apply_thresholds(tun_p_corr, thr_p)
    point_fixed_pred = (0.35 * tun_p_corr + fixed_point).argmax(1)

    # ---------------- serverGetPoint (fusion, NO leak) ----------------
    sgp = (
        0.35 * rank01(ly_dl_sgp)
        + 0.35 * rank01(ly_ml_sgp)
        + 0.30 * rank01(samson_safe["serverGetPoint"].to_numpy(float))
    )
    sgp = np.clip(sgp, 1e-5, 1 - 1e-5)

    # ---------------- write ----------------
    def write(name, action, point, sgp_v):
        df = pd.DataFrame(
            {"rally_uid": order, "actionId": action, "pointId": point, "serverGetPoint": sgp_v}
        )
        assert len(df) == n and df["rally_uid"].is_unique
        assert df["actionId"].between(0, 14).all()
        assert df["pointId"].between(0, 9).all()
        assert df["serverGetPoint"].between(0, 1).all()
        df.to_csv(ROOT / name, index=False)
        print(f"wrote {name}: "
              f"act={pd.Series(action).value_counts(normalize=True).round(3).to_dict()} "
              f"pt={pd.Series(point).value_counts(normalize=True).round(3).to_dict()}")

    write("submission_v3_main.csv", action_leak_pred, point_rule_pred, sgp)
    write("submission_v3_pointfixed.csv", action_leak_pred, point_fixed_pred, sgp)
    write("submission_v3_fullrule.csv", action_fullrule, point_rule_pred, sgp)
    write("submission_v3_safe.csv", action_safe_pred, point_rule_pred, sgp)

    # ---------------- diagnostics ----------------
    v2 = pd.read_csv(ROOT / "submission_v2_leakmax.csv").set_index("rally_uid").reindex(order)
    v1 = pd.read_csv(ROOT / "submission_ensemble_leakmax.csv").set_index("rally_uid").reindex(order)
    print(f"\noverlap={int(overlap.sum())} non={int((~overlap).sum())}")
    print(f"vs v2 leakmax: action={(v2['actionId'].to_numpy() == action_leak_pred).mean():.3f} "
          f"point={(v2['pointId'].to_numpy() == point_rule_pred).mean():.3f} "
          f"sgp_auc-ish mean={sgp.mean():.3f}")
    print(f"vs v1 leakmax: action={(v1['actionId'].to_numpy() == action_leak_pred).mean():.3f} "
          f"point={(v1['pointId'].to_numpy() == point_rule_pred).mean():.3f}")
    print(f"main vs pointfixed point agreement: "
          f"{(point_rule_pred == point_fixed_pred).mean():.3f}")
    print(f"main vs fullrule action agreement: "
          f"{(action_leak_pred == action_fullrule).mean():.3f}")
    print(f"cfg: point {pw} beta={beta_p} | a_ov {aw_ov} | a_non {aw_non}")


if __name__ == "__main__":
    main()
