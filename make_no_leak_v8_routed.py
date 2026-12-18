"""Prefix-routed no-leak ensemble using train-only OOF."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from make_no_leak_v7 import (
    DATA,
    ROOT,
    apply_thresholds,
    load_oof,
    norm,
    one_hot,
    prior_correct,
    rank01,
    choose,
)


def route(prefix: np.ndarray) -> np.ndarray:
    return np.select(
        [prefix == 1, prefix == 2, (prefix >= 3) & (prefix <= 5)],
        [0, 1, 2],
        default=3,
    )


def load_test_sources(order: np.ndarray):
    n = len(order)

    def aligned_npz(path: Path, key: str, classes: int) -> np.ndarray:
        z = np.load(path)
        df = pd.DataFrame(z[key][:, :classes])
        df["rally_uid"] = z["rally_uid"]
        return norm(df.set_index("rally_uid").reindex(order).to_numpy())

    dql_a = aligned_npz(
        ROOT / "dql/outputs/weights_run/reports/action_pointback/"
        "submission_action_pointback_fttoken_focalmix_probabilities.npz",
        "blended_action",
        15,
    )
    z = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz",
        allow_pickle=True,
    )
    dql_p = pd.DataFrame(z["blend"])
    dql_p["rally_uid"] = z["rally_uid"]
    dql_p = norm(dql_p.set_index("rally_uid").reindex(order).to_numpy())

    def model_npz(name: str):
        z = np.load(ROOT / name)
        a = pd.DataFrame(z["action_probs"][:, :15])
        a["rally_uid"] = z["rally_uid"]
        p = pd.DataFrame(z["point_probs"])
        p["rally_uid"] = z["rally_uid"]
        return (
            norm(a.set_index("rally_uid").reindex(order).to_numpy()),
            norm(p.set_index("rally_uid").reindex(order).to_numpy()),
        )

    sec_a, sec_p = model_npz("second_model_test.npz")
    ext_a, ext_p = model_npz("extra_second_test.npz")

    actions, points, sgps = [], [], []
    for path in sorted(glob.glob(str(ROOT / "lychoon/outputs/prediction/final_probs_*.npz"))):
        z = np.load(path, allow_pickle=True)
        idx = pd.Series(np.arange(len(z["rally_uid"])), index=z["rally_uid"]).reindex(order)
        ok = idx.notna().to_numpy()
        pos = idx.dropna().astype(int).to_numpy()
        a = np.zeros((n, 19))
        p = np.zeros((n, 10))
        s = np.full(n, np.nan)
        a[ok] = z["action_probs"][pos]
        p[ok] = z["point_probs"][pos]
        s[ok] = z["sgp_prob"][pos]
        actions.append(a)
        points.append(p)
        sgps.append(s)

    ly_a = norm(np.mean(actions, axis=0)[:, :15])
    ly_p = norm(np.mean(points, axis=0))
    ly_s = np.nanmean(np.stack(sgps), axis=0)
    ml_a = pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv")
    ml_a = norm(ml_a.set_index("rally_uid").reindex(order)[[f"p_a{i}" for i in range(15)]].to_numpy())
    ml_p = pd.read_csv(ROOT / "lychoon/outputs/prediction/point_proba_test.csv")
    ml_p = norm(ml_p.set_index("rally_uid").reindex(order)[[f"p_p{i}" for i in range(10)]].to_numpy())
    ml_s = pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv")
    ml_s = ml_s.set_index("rally_uid").reindex(order)["sgp_prob"].to_numpy()
    sam = pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv")
    sam = sam.set_index("rally_uid").reindex(order)
    return (dql_a, ext_a, sec_a), (dql_p, ext_p, sec_p), (ly_a, ly_p, ly_s, ml_a, ml_p, ml_s, sam)


def routed_configs(frame, weights, target):
    prefix_route = route(frame["prefix_len"].to_numpy())
    global_cfg = choose(frame, weights, target)
    configs = []
    for group in range(4):
        mask = prefix_route == group
        cfg = choose(frame.loc[mask].reset_index(drop=True), weights[mask] / weights[mask].sum(), target)
        configs.append(cfg)
    return global_cfg, configs


def main() -> None:
    frame, weights, _ = load_oof()
    a_global, a_cfg = routed_configs(frame, weights, "a")
    p_global, p_cfg = routed_configs(frame, weights, "p")
    print("routed action weights:", [tuple(round(x, 2) for x in c["weights"]) for c in a_cfg])
    print("routed point weights:", [tuple(round(x, 2) for x in c["weights"]) for c in p_cfg])

    test = pd.read_csv(DATA / "test_new.csv")
    order = test["rally_uid"].drop_duplicates().to_numpy()
    prefix = test.groupby("rally_uid").size().reindex(order).to_numpy()
    groups = route(prefix)
    actions, points, fixed = load_test_sources(order)

    a_tun = np.zeros((len(order), 15))
    p_tun = np.zeros((len(order), 10))
    for group in range(4):
        mask = groups == group
        aw = a_cfg[group]["weights"]
        pw = p_cfg[group]["weights"]
        a_tun[mask] = sum(w * x[mask] for w, x in zip(aw, actions))
        p_tun[mask] = sum(w * x[mask] for w, x in zip(pw, points))

    a_prior = frame["y_action"].value_counts(normalize=True).reindex(range(15), fill_value=1e-6).to_numpy()
    p_prior = frame["y_point"].value_counts(normalize=True).reindex(range(10), fill_value=1e-6).to_numpy()
    a_pred_rule = apply_thresholds(
        prior_correct(a_tun, a_prior, a_global["beta"]),
        np.asarray(a_global["thresholds"]),
    )
    p_pred_rule = apply_thresholds(
        prior_correct(p_tun, p_prior, p_global["beta"]),
        np.asarray(p_global["thresholds"]),
    )
    ly_a, ly_p, ly_s, ml_a, ml_p, ml_s, sam = fixed
    action = (
        0.50 * one_hot(a_pred_rule, 15, 0.0)
        + 0.12 * ly_a + 0.08 * ml_a
        + 0.30 * one_hot(sam["actionId"].to_numpy(), 15)
    ).argmax(1)
    point = (
        0.35 * one_hot(p_pred_rule, 10, 0.0)
        + 0.20 * ly_p + 0.10 * ml_p
        + 0.35 * one_hot(sam["pointId"].to_numpy(), 10)
    ).argmax(1)
    sgp = np.clip(
        0.35 * rank01(ly_s) + 0.35 * rank01(ml_s)
        + 0.30 * rank01(sam["serverGetPoint"].to_numpy()),
        1e-5, 1 - 1e-5,
    )
    out = pd.DataFrame({"rally_uid": order, "actionId": action, "pointId": point, "serverGetPoint": sgp})
    assert out["rally_uid"].is_unique and not out.isna().any().any()
    assert out["actionId"].between(0, 14).all() and out["pointId"].between(0, 9).all()
    out.to_csv(ROOT / "submission_no_leak_v8_routed.csv", index=False)
    print(f"wrote submission_no_leak_v8_routed.csv rows={len(out)}")


if __name__ == "__main__":
    main()
