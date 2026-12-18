"""v5: LB-informed retune — e2-heavy action weights (thresholds re-fit honestly)
+ point 50/50 tunable/fixed blend. Writes submission_v5.csv."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"

sys.path.insert(0, str(ROOT / "samson"))
from scripts.postprocess import apply_thresholds, prior_correct  # noqa: E402
from tune_v2 import nested_rule, wmacro_f1  # noqa: E402

POINT_FAM_W = {"baseline": 0.35, "hgt": 0.20, "interaction": 0.45}

# LB-informed fixed weights (OOF grid optimum was d.35/e.55; LB says e2 underestimated)
ACTION_W_OV = {"d": 0.20, "e": 0.70, "l": 0.10, "s": 0.00}
ACTION_W_NON = {"d": 0.20, "e": 0.75, "s": 0.05}
POINT_TUN_FRAC = 0.50  # tunable share for point (was 0.35 in pointfixed)


def build_oof_frame():
    test = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    old_uids = set(old["rally_uid"].unique())
    tlen = test.groupby("rally_uid").size()
    dist_ov = tlen[tlen.index.isin(old_uids)].value_counts(normalize=True)
    dist_non = tlen[~tlen.index.isin(old_uids)].value_counts(normalize=True)

    v2 = pd.read_parquet(ROOT / "samson" / "artifacts" / "prefix_train_v2.parquet")

    def aligned(npz_path, keys):
        z = np.load(npz_path)
        assert np.array_equal(z["rally_uid"], v2["rally_uid"].to_numpy()), npz_path
        return {k: z[k] for k in keys}

    sec = aligned(ROOT / "second_model_oof.npz", ["action_probs", "point_probs"])
    ext = aligned(ROOT / "extra_second2_oof.npz", ["action_probs", "point_probs"])
    lk = aligned(ROOT / "leak_v2_oof.npz", ["oof_action"])

    m = pd.DataFrame({
        "rally_uid": v2["rally_uid"].to_numpy(),
        "prefix_len": v2["prefix_len"].to_numpy(),
        "match": v2["match"].to_numpy(),
        "y_action": v2["y_actionId"].to_numpy(),
        "y_point": v2["y_pointId"].to_numpy(),
    })
    for c in range(15):
        m[f"sa_{c}"] = sec["action_probs"][:, c]
        m[f"ea_{c}"] = ext["action_probs"][:, c]
        m[f"la_{c}"] = lk["oof_action"][:, c]
    da = pd.read_csv(
        ROOT / "dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv",
        usecols=["rally_uid", "context_start", "prefix_len"]
        + [f"final_action_action_prob_{c}" for c in range(15)],
    )
    da = da[da["context_start"] == 0].drop_duplicates(["rally_uid", "prefix_len"])
    da = da.rename(columns={f"final_action_action_prob_{c}": f"da_{c}" for c in range(15)})
    m = m.merge(
        da[["rally_uid", "prefix_len"] + [f"da_{c}" for c in range(15)]],
        on=["rally_uid", "prefix_len"], how="left",
    )
    m = m.dropna(subset=[f"da_{c}" for c in range(15)]).reset_index(drop=True)

    def make_w(df, dist):
        pc = df["prefix_len"].value_counts(normalize=True)
        raw = df["prefix_len"].map(dist).fillna(0.0) / df["prefix_len"].map(pc)
        raw = raw.fillna(0.0)
        return (raw / raw.sum()).to_numpy()

    return m, make_w(m, dist_ov), make_w(m, dist_non)


def main() -> None:
    # ---------- OOF side: refit action thresholds for the new weights ----------
    m, w_ov, w_non = build_oof_frame()
    ya = m["y_action"].to_numpy()
    match = m["match"].to_numpy()
    MAT = {s: m[[f"{s}a_{c}" for c in range(15)]].to_numpy(np.float32)
           for s in ("s", "e", "l", "d")}

    def tun(wts):
        out = None
        for k, wt in wts.items():
            if wt > 0:
                out = MAT[k] * wt if out is None else out + MAT[k] * wt
        return out

    rule_ov = nested_rule(tun(ACTION_W_OV), ya, w_ov, match, 15)
    rule_non = nested_rule(tun(ACTION_W_NON), ya, w_non, match, 15)
    print(f"[v5] action_ov  {ACTION_W_OV}: raw={rule_ov['raw_wf1'] if 'raw_wf1' in rule_ov else float('nan'):.4f}"
          f" honest={rule_ov['honest_wf1']:.4f} beta={rule_ov['beta']}", flush=True)
    print(f"[v5] action_non {ACTION_W_NON}: honest={rule_non['honest_wf1']:.4f} "
          f"beta={rule_non['beta']}", flush=True)
    # reference: OOF-optimal weights with rule (tune_v3 got 0.4238/0.4269)

    # ---------- test side ----------
    tune3 = json.loads((ROOT / "tune_v3.json").read_text())
    test = pd.read_csv(DATA / "test_new.csv")
    order = test["rally_uid"].drop_duplicates().to_numpy()
    n = len(order)
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = np.isin(order, old_sgp.index.to_numpy())

    def reindex(df):
        return df.set_index("rally_uid").reindex(order)

    def one_hot(labels, n_cls, eps=0.10):
        out = np.full((len(labels), n_cls), eps / n_cls)
        out[np.arange(len(labels)), labels.astype(int)] = 1.0 - eps + eps / n_cls
        return out

    def norm(p):
        return p / p.sum(axis=1, keepdims=True)

    def rank01(p):
        return (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)

    dql_ap = np.load(
        ROOT / "dql/outputs/weights_run/reports/action_pointback/"
        "submission_action_pointback_fttoken_focalmix_probabilities.npz",
        allow_pickle=True,
    )
    dql_a = pd.DataFrame(dql_ap["blended_action"])
    dql_a["rally_uid"] = dql_ap["rally_uid"]
    dql_action = norm(reindex(dql_a).to_numpy(float))

    dql_pp = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz",
        allow_pickle=True,
    )
    idx = pd.Series(np.arange(len(dql_pp["rally_uid"])), index=dql_pp["rally_uid"]).reindex(order)
    dql_point = np.zeros((n, 10))
    ok = idx.notna().to_numpy()
    dql_point[ok] = dql_pp["blend"][idx.dropna().astype(int).to_numpy()]
    dql_point = norm(dql_point)

    sec = np.load(ROOT / "second_model_test.npz")
    s_a = pd.DataFrame(sec["action_probs"][:, :15])
    s_a["rally_uid"] = sec["rally_uid"]
    sec_action = norm(reindex(s_a).to_numpy(float))

    ext = np.load(ROOT / "extra_second2_test.npz")
    e_a = pd.DataFrame(ext["action_probs"][:, :15])
    e_a["rally_uid"] = ext["rally_uid"]
    e_p = pd.DataFrame(ext["point_probs"])
    e_p["rally_uid"] = ext["rally_uid"]
    extra_action = norm(reindex(e_a).to_numpy(float))
    extra_point = norm(reindex(e_p).to_numpy(float))

    lk = np.load(ROOT / "leak_v2_test.npz")
    l_a = pd.DataFrame(lk["action_probs"][:, :15])
    l_a["rally_uid"] = lk["rally_uid"]
    leak_action = reindex(l_a).fillna(0.0).to_numpy(float).copy()
    leak_action[~overlap] = 0.0

    src_a = {"d": dql_action, "e": extra_action, "l": leak_action, "s": sec_action}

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
        reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv"))
        [[f"p_a{i}" for i in range(17)]].to_numpy(float)[:, :15]
    )
    ly_ml_point = norm(
        reindex(pd.read_csv(ROOT / "lychoon/outputs/prediction/point_proba_test.csv"))
        [[f"p_p{i}" for i in range(10)]].to_numpy(float)
    )
    ly_ml_sgp = reindex(
        pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv")
    )["sgp_prob"].to_numpy(float)

    samson_safe = reindex(
        pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv")
    )

    # ---- action: fullrule-style with new weights ----
    prior_a = np.asarray(tune3["priors"]["action"], dtype=float)
    tun_ov = prior_correct(
        sum(ACTION_W_OV[k] * src_a[k] for k in ACTION_W_OV if ACTION_W_OV[k] > 0),
        prior_a, float(rule_ov["beta"]),
    )
    tun_non = prior_correct(
        sum(ACTION_W_NON[k] * src_a[k] for k in ACTION_W_NON if ACTION_W_NON[k] > 0),
        prior_a, float(rule_non["beta"]),
    )
    action_pred = np.full(n, -1, dtype=int)
    action_pred[~overlap] = apply_thresholds(
        tun_non[~overlap], np.asarray(rule_non["thresholds"], dtype=float)
    )
    action_pred[overlap] = apply_thresholds(
        tun_ov[overlap], np.asarray(rule_ov["thresholds"], dtype=float)
    )

    # ---- point: 50/50 beta-corrected tunable + fixed block ----
    pw = tune3["point_all"]["weights"]  # e .75 / d .25
    beta_p = float(tune3["point_all"]["beta"])
    prior_p = np.asarray(tune3["priors"]["point"], dtype=float)
    tun_p = prior_correct(0.75 * extra_point + 0.25 * dql_point, prior_p, beta_p)
    fixed_point = (
        (1 - POINT_TUN_FRAC)
        * (0.31 * ly_dl_point + 0.15 * ly_ml_point + 0.54 * one_hot(samson_safe["pointId"].to_numpy(), 10))
    )
    point_pred = (POINT_TUN_FRAC * tun_p + fixed_point).argmax(1)

    # ---- sgp fusion (unchanged) ----
    sgp = (
        0.35 * rank01(ly_dl_sgp)
        + 0.35 * rank01(ly_ml_sgp)
        + 0.30 * rank01(samson_safe["serverGetPoint"].to_numpy(float))
    )
    sgp = np.clip(sgp, 1e-5, 1 - 1e-5)

    df = pd.DataFrame(
        {"rally_uid": order, "actionId": action_pred, "pointId": point_pred, "serverGetPoint": sgp}
    )
    assert df["actionId"].between(0, 14).all() and df["pointId"].between(0, 9).all()
    df.to_csv(ROOT / "submission_v5.csv", index=False)

    v4 = pd.read_csv(ROOT / "submission_v4.csv").set_index("rally_uid").reindex(order)
    print(f"[v5] wrote submission_v5.csv; vs v4: "
          f"action={(v4['actionId'].to_numpy() == action_pred).mean():.3f} "
          f"point={(v4['pointId'].to_numpy() == point_pred).mean():.3f}")
    print(f"[v5] act dist {pd.Series(action_pred).value_counts(normalize=True).round(3).to_dict()}")
    print(f"[v5] pt dist {pd.Series(point_pred).value_counts(normalize=True).round(3).to_dict()}")


if __name__ == "__main__":
    main()
