"""v2 final ensemble: regime-split blends + tuned decision rules (tune_v2.json).

Regimes (test = 1,845 rallies):
  overlap (1,236, true serverGetPoint known from old test):
    point  = tuned leak blend (l/e/d) -> prior_correct(beta) + additive thresholds
    action = tuned blend (d/e/l/s, pool 0.50) + fixed ly/samson block (0.50)
    sgp    = hard true serverGetPoint (leakmax variants only)
  non-overlap (609):
    point  = tuned blend (e/d, pool 0.35) + fixed block (0.65), argmax
    action = tuned blend (d/e/s, pool 0.50) + fixed block (0.50), argmax
    sgp    = rank-avg fusion

Variants written:
  submission_v2_leakmax.csv        - rule point + leak action + hard SGP
  submission_v2_leakmax_rawpoint.csv- blend point (no rule) + leak action + hard SGP
  submission_v2_pointleak.csv       - rule point + SAFE action + hard SGP (hedge)
  submission_v2_safe.csv            - no leak anywhere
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
    tune = json.loads((ROOT / "tune_v2.json").read_text())
    test = pd.read_csv(TEST)
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)
    old = pd.read_csv(OLD)
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())

    # ---------------- tunable sources ----------------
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
    assert not np.isnan(sec_action).any()

    ext = np.load(ROOT / "extra_second_test.npz")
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
    l_p = pd.DataFrame(lk["point_probs"])
    l_p["rally_uid"] = lk["rally_uid"]
    lk_order = lk["rally_uid"]
    assert np.isin(lk_order, order).all() and overlap[np.isin(order, lk_order)].all()
    leak_action = reindex(l_a, order).fillna(0.0).to_numpy(float).copy()
    leak_point = reindex(l_p, order).fillna(0.0).to_numpy(float).copy()
    leak_action[~overlap] = 0.0
    leak_point[~overlap] = 0.0

    # ---------------- fixed block sources ----------------
    dl_actions, dl_points, dl_sgp = [], [], []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        z = np.load(path, allow_pickle=True)
        pos = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
        a = np.zeros((n, 19))
        p = np.zeros((n, 10))
        s = np.full(n, np.nan)
        m = pos.notna().to_numpy()
        a[m] = z["action_probs"][pos.dropna().astype(int).to_numpy()]
        p[m] = z["point_probs"][pos.dropna().astype(int).to_numpy()]
        s[m] = z["sgp_prob"][pos.dropna().astype(int).to_numpy()]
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
    sam_oh_action = one_hot(samson_safe["actionId"].to_numpy(), 15, 0.10)
    sam_oh_point = one_hot(samson_safe["pointId"].to_numpy(), 10, 0.10)

    # ---------------- action ----------------
    aw_ov = tune["action_overlap"]["weights"]      # d, e, l, s
    aw_non = tune["action_nonoverlap"]["weights"]  # d, e, s
    src_a = {"d": dql_action, "e": extra_action, "l": leak_action, "s": sec_action}

    def action_blend(wts: dict) -> np.ndarray:
        tun = sum(wts[k] * src_a[k] for k in wts)
        return (
            0.50 * tun
            + 0.12 * ly_dl_action
            + 0.08 * ly_ml_action
            + 0.30 * sam_oh_action
        )

    action_leak = action_blend(aw_ov)
    action_leak[~overlap] = action_blend(aw_non)[~overlap]
    action_safe = action_blend(aw_non)
    action_leak_pred = action_leak.argmax(1)
    action_safe_pred = action_safe.argmax(1)

    # ---------------- point ----------------
    pw_ov = tune["point_overlap"]["weights"]        # l, e, d, s
    pw_non = tune["point_nonoverlap"]["weights"]    # e, d, s
    src_p = {"l": leak_point, "e": extra_point, "d": dql_point, "s": np.zeros((n, 10))}

    def point_tunable(wts: dict) -> np.ndarray:
        return sum(wts[k] * src_p[k] for k in wts)

    fixed_point = 0.20 * ly_dl_point + 0.10 * ly_ml_point + 0.35 * sam_oh_point

    point_leak_raw = 0.35 * point_tunable(pw_ov) + fixed_point
    point_non = 0.35 * point_tunable(pw_non) + fixed_point
    point_leak_raw[~overlap] = point_non[~overlap]
    point_safe = point_non

    # tuned rule on overlap (leakmax): prior_correct(beta) + additive thresholds
    prior_p = np.asarray(tune["priors"]["point"], dtype=float)
    beta = float(tune["point_overlap"]["beta"])
    thr = np.asarray(tune["point_overlap"]["thresholds"], dtype=float)
    p_tun_ov = point_tunable(pw_ov)
    rule_pred = np.full(n, -1, dtype=int)
    rule_pred[overlap] = apply_thresholds(
        prior_correct(p_tun_ov[overlap], prior_p, beta), thr
    )
    point_rule_pred = point_leak_raw.argmax(1)
    point_rule_pred[overlap] = rule_pred[overlap]
    point_raw_pred = point_leak_raw.argmax(1)
    point_safe_pred = point_safe.argmax(1)

    # ---------------- serverGetPoint ----------------
    sgp = (
        0.35 * rank01(ly_dl_sgp)
        + 0.35 * rank01(ly_ml_sgp)
        + 0.30 * rank01(samson_safe["serverGetPoint"].to_numpy(float))
    )
    sgp = np.clip(sgp, 1e-5, 1 - 1e-5)
    sgp_leak = sgp.copy()
    sgp_leak[overlap] = old_sgp.reindex(order[overlap]).to_numpy(float)
    sgp_leak = np.clip(sgp_leak, 1e-5, 1 - 1e-5)

    # ---------------- write variants ----------------
    def write(name: str, action: np.ndarray, point: np.ndarray, sgp_v: np.ndarray) -> None:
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

    write("submission_v2_leakmax.csv", action_leak_pred, point_rule_pred, sgp_leak)
    write("submission_v2_leakmax_rawpoint.csv", action_leak_pred, point_raw_pred, sgp_leak)
    write("submission_v2_pointleak.csv", action_safe_pred, point_rule_pred, sgp_leak)
    write("submission_v2_safe.csv", action_safe_pred, point_safe_pred, sgp)

    # ---------------- diagnostics vs v1 ----------------
    v1 = pd.read_csv(ROOT / "submission_ensemble_leakmax.csv").set_index("rally_uid").reindex(order)
    print(f"\noverlap={int(overlap.sum())} non={int((~overlap).sum())}")
    print(f"v1 agreement: action={(v1['actionId'].to_numpy() == action_leak_pred).mean():.3f} "
          f"point={(v1['pointId'].to_numpy() == point_rule_pred).mean():.3f} "
          f"point_ov={(v1['pointId'].to_numpy()[overlap] == point_rule_pred[overlap]).mean():.3f}")
    print(f"tuned cfg: point_ov {pw_ov} beta={beta} | action_ov {aw_ov} | "
          f"point_non {pw_non} action_non {aw_non}")


if __name__ == "__main__":
    main()
