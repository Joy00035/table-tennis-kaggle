"""Build a no-leak ensemble from train-only OOF and test features.

No old-test labels, direct target labels, or overlap routing are used.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"
sys.path.insert(0, str(ROOT / "samson"))
from scripts.postprocess import apply_thresholds, prior_correct  # noqa: E402
from tune_v2 import nested_rule, wmacro_f1  # noqa: E402


def norm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p / p.sum(axis=1, keepdims=True)


def rank01(p: np.ndarray) -> np.ndarray:
    return (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)


def one_hot(labels: np.ndarray, n_cls: int, eps: float = 0.10) -> np.ndarray:
    out = np.full((len(labels), n_cls), eps / n_cls)
    out[np.arange(len(labels)), labels.astype(int)] = 1.0 - eps + eps / n_cls
    return out


def load_oof() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    v2 = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet")
    sec = np.load(ROOT / "second_model_oof.npz")
    ext = np.load(ROOT / "extra_second_oof.npz")

    frame = pd.DataFrame(
        {
            "rally_uid": v2["rally_uid"],
            "prefix_len": v2["prefix_len"],
            "match": v2["match"],
            "y_action": v2["y_actionId"],
            "y_point": v2["y_pointId"],
        }
    )
    for c in range(15):
        frame[f"s_a{c}"] = sec["action_probs"][:, c]
        frame[f"e_a{c}"] = ext["action_probs"][:, c]
    for c in range(10):
        frame[f"s_p{c}"] = sec["point_probs"][:, c]
        frame[f"e_p{c}"] = ext["point_probs"][:, c]

    dql_a = pd.read_csv(
        ROOT / "dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv"
    )
    dql_a = dql_a[dql_a["context_start"] == 0].drop_duplicates(
        ["rally_uid", "prefix_len"]
    )
    dql_a = dql_a.rename(
        columns={
            f"final_action_action_prob_{c}": f"d_a{c}" for c in range(15)
        }
    )
    frame = frame.merge(
        dql_a[["rally_uid", "prefix_len"] + [f"d_a{c}" for c in range(15)]],
        on=["rally_uid", "prefix_len"],
        how="inner",
    )

    meta = pd.read_csv(
        ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_metadata.csv"
    )
    probs = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz"
    )
    dql_p = 0.35 * probs["prob_baseline"] + 0.20 * probs["prob_hgt_lite"]
    dql_p += 0.45 * probs["prob_interaction_fm"]
    for c in range(10):
        meta[f"d_p{c}"] = dql_p[:, c]
    frame = frame.merge(
        meta[["rally_uid", "prefix_len"] + [f"d_p{c}" for c in range(10)]],
        on=["rally_uid", "prefix_len"],
        how="inner",
    )
    cols = [f"{s}_{t}{c}" for s in ("d", "e", "s") for t, n in (("a", 15), ("p", 10)) for c in range(n)]
    frame = frame.dropna(subset=cols).reset_index(drop=True)

    test = pd.read_csv(DATA / "test_new.csv")
    test_dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    frame_dist = frame["prefix_len"].value_counts(normalize=True)
    weights = (
        frame["prefix_len"].map(test_dist).fillna(0.0)
        / frame["prefix_len"].map(frame_dist)
    ).to_numpy().copy()
    weights /= weights.sum()
    return frame, weights, test_dist.to_numpy()


def choose(frame: pd.DataFrame, weights: np.ndarray, target: str) -> dict:
    n_cls = 15 if target == "a" else 10
    y = frame[f"y_{'action' if target == 'a' else 'point'}"].to_numpy()
    mats = {
        s: frame[[f"{s}_{target}{c}" for c in range(n_cls)]].to_numpy(float)
        for s in ("d", "e", "s")
    }
    best = (-1.0, None)
    for wd in np.arange(0.0, 1.001, 0.05):
        for we in np.arange(0.0, 1.001 - wd, 0.05):
            ws = 1.0 - wd - we
            p = wd * mats["d"] + we * mats["e"] + ws * mats["s"]
            score = wmacro_f1(y, p.argmax(1), weights, n_cls)
            if score > best[0]:
                best = (score, (wd, we, ws))
    blend = sum(w * mats[s] for w, s in zip(best[1], ("d", "e", "s")))
    rule = nested_rule(blend, y, weights, frame["match"].to_numpy(), n_cls)
    print(
        f"{target}: weights d/e/s={tuple(round(x, 2) for x in best[1])} "
        f"raw={best[0]:.4f} honest={rule['honest_wf1']:.4f}",
        flush=True,
    )
    return {"weights": best[1], "beta": rule["beta"], "thresholds": rule["thresholds"]}


def main() -> None:
    frame, weights, _ = load_oof()
    action_cfg = choose(frame, weights, "a")
    point_cfg = choose(frame, weights, "p")

    test = pd.read_csv(DATA / "test_new.csv")
    order = test["rally_uid"].drop_duplicates().to_numpy()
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
    dql_pz = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz",
        allow_pickle=True,
    )
    dql_p = pd.DataFrame(dql_pz["blend"])
    dql_p["rally_uid"] = dql_pz["rally_uid"]
    dql_p = norm(dql_p.set_index("rally_uid").reindex(order).to_numpy())

    sec = np.load(ROOT / "second_model_test.npz")
    sec_a = pd.DataFrame(sec["action_probs"][:, :15])
    sec_a["rally_uid"] = sec["rally_uid"]
    sec_a = norm(sec_a.set_index("rally_uid").reindex(order).to_numpy())
    sec_p = pd.DataFrame(sec["point_probs"])
    sec_p["rally_uid"] = sec["rally_uid"]
    sec_p = norm(sec_p.set_index("rally_uid").reindex(order).to_numpy())

    ext = np.load(ROOT / "extra_second_test.npz")
    ext_a = pd.DataFrame(ext["action_probs"][:, :15])
    ext_a["rally_uid"] = ext["rally_uid"]
    ext_a = norm(ext_a.set_index("rally_uid").reindex(order).to_numpy())
    ext_p = pd.DataFrame(ext["point_probs"])
    ext_p["rally_uid"] = ext["rally_uid"]
    ext_p = norm(ext_p.set_index("rally_uid").reindex(order).to_numpy())

    ly_actions, ly_points, ly_sgp = [], [], []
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
        ly_actions.append(a)
        ly_points.append(p)
        ly_sgp.append(s)
    ly_a = norm(np.mean(ly_actions, axis=0)[:, :15])
    ly_p = norm(np.mean(ly_points, axis=0))
    ly_s = np.nanmean(np.stack(ly_sgp), axis=0)

    ly_ml_a = pd.read_csv(ROOT / "lychoon/outputs/prediction/action_proba_test.csv")
    ly_ml_a = norm(
        ly_ml_a.set_index("rally_uid").reindex(order)[[f"p_a{i}" for i in range(15)]].to_numpy()
    )
    ly_ml_p = pd.read_csv(ROOT / "lychoon/outputs/prediction/point_proba_test.csv")
    ly_ml_p = norm(
        ly_ml_p.set_index("rally_uid").reindex(order)[[f"p_p{i}" for i in range(10)]].to_numpy()
    )
    ly_ml_s = pd.read_csv(ROOT / "lychoon/outputs/prediction/sgp_proba_test.csv")
    ly_ml_s = ly_ml_s.set_index("rally_uid").reindex(order)["sgp_prob"].to_numpy()
    sam = pd.read_csv(ROOT / "samson/artifacts/submission_FINAL_safe_perrow.csv")
    sam = sam.set_index("rally_uid").reindex(order)

    a_tun = sum(
        w * p for w, p in zip(action_cfg["weights"], (dql_a, ext_a, sec_a))
    )
    p_tun = sum(
        w * p for w, p in zip(point_cfg["weights"], (dql_p, ext_p, sec_p))
    )
    a_prior = frame["y_action"].value_counts(normalize=True).reindex(range(15), fill_value=1e-6).to_numpy()
    p_prior = frame["y_point"].value_counts(normalize=True).reindex(range(10), fill_value=1e-6).to_numpy()
    a_rule = apply_thresholds(prior_correct(a_tun, a_prior, action_cfg["beta"]), np.asarray(action_cfg["thresholds"]))
    p_rule = apply_thresholds(prior_correct(p_tun, p_prior, point_cfg["beta"]), np.asarray(point_cfg["thresholds"]))

    action = (
        0.50 * one_hot(a_rule, 15, 0.0)
        + 0.12 * ly_a
        + 0.08 * ly_ml_a
        + 0.30 * one_hot(sam["actionId"].to_numpy(), 15)
    ).argmax(1)
    point = (
        0.35 * one_hot(p_rule, 10, 0.0)
        + 0.20 * ly_p
        + 0.10 * ly_ml_p
        + 0.35 * one_hot(sam["pointId"].to_numpy(), 10)
    ).argmax(1)
    sgp = np.clip(
        0.35 * rank01(ly_s) + 0.35 * rank01(ly_ml_s)
        + 0.30 * rank01(sam["serverGetPoint"].to_numpy()),
        1e-5,
        1 - 1e-5,
    )

    out = pd.DataFrame(
        {"rally_uid": order, "actionId": action, "pointId": point, "serverGetPoint": sgp}
    )
    assert out["rally_uid"].is_unique and not out.isna().any().any()
    assert out["actionId"].between(0, 14).all() and out["pointId"].between(0, 9).all()
    out.to_csv(ROOT / "submission_no_leak_v7.csv", index=False)
    print(
        f"wrote submission_no_leak_v7.csv rows={len(out)} "
        f"action_dist={pd.Series(action).value_counts(normalize=True).round(3).to_dict()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
