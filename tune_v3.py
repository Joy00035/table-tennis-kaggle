"""v3 tuning: point WITHOUT leak (full test dist), action with leak (overlap).

Sources (OOF): d=dql, e=extra_second2 (another_data + test-prefix pairs),
l=leak_v2 (action overlap only), s=second model.

Outputs tune_v3.json:
  point_all    - tunable blend (e/d/s) + nested-honest rule (beta + thresholds)
  action_ov    - tunable blend (d/e/l/s, leak allowed) + nested-honest rule
  action_non   - tunable blend (d/e/s) + nested-honest rule
  priors       - frame label priors (point 10, action 15)
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"

sys.path.insert(0, str(ROOT / "samson"))
from scripts.decision_rule import WIDE_GRID  # noqa: E402
from scripts.postprocess import apply_thresholds, prior_correct  # noqa: E402
from tune_v2 import nested_rule, wmacro_f1  # noqa: E402

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
POINT_FAM_W = {"baseline": 0.35, "hgt": 0.20, "interaction": 0.45}


def main() -> None:
    test = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    old_uids = set(old["rally_uid"].unique())
    tlen = test.groupby("rally_uid").size()
    dist_all = tlen.value_counts(normalize=True)
    dist_ov = tlen[tlen.index.isin(old_uids)].value_counts(normalize=True)
    dist_non = tlen[~tlen.index.isin(old_uids)].value_counts(normalize=True)

    v2 = pd.read_parquet(ROOT / "samson" / "artifacts" / "prefix_train_v2.parquet")

    def aligned(npz_path, keys):
        z = np.load(npz_path)
        assert np.array_equal(z["rally_uid"], v2["rally_uid"].to_numpy()), npz_path
        return {k: z[k] for k in keys}

    sec = aligned(ROOT / "second_model_oof.npz", ["action_probs", "point_probs"])
    ext = aligned(ROOT / "extra_second2_oof.npz", ["action_probs", "point_probs"])
    lk = aligned(ROOT / "leak_v2_oof.npz", ["oof_action", "oof_point"])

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
    for c in range(10):
        m[f"sp_{c}"] = sec["point_probs"][:, c]
        m[f"ep_{c}"] = ext["point_probs"][:, c]
        m[f"lp_{c}"] = lk["oof_point"][:, c]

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

    dm = pd.read_csv(
        ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_metadata.csv"
    )
    pz = np.load(
        ROOT / "dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz"
    )
    blend = (
        POINT_FAM_W["baseline"] * pz["prob_baseline"]
        + POINT_FAM_W["hgt"] * pz["prob_hgt_lite"]
        + POINT_FAM_W["interaction"] * pz["prob_interaction_fm"]
    )
    for c in range(10):
        dm[f"dp_{c}"] = blend[:, c]
    m = m.merge(
        dm[["rally_uid", "prefix_len"] + [f"dp_{c}" for c in range(10)]],
        on=["rally_uid", "prefix_len"], how="left",
    )
    m = m.dropna(
        subset=[f"da_{c}" for c in range(15)] + [f"dp_{c}" for c in range(10)]
    ).reset_index(drop=True)
    print(f"[tune3] frame rows={len(m)}", flush=True)

    N = {"a": 15, "p": 10}
    YCOL = {"a": "y_action", "p": "y_point"}
    MATS = {
        tgt: {s: m[[f"{s}{tgt}_{c}" for c in range(N[tgt])]].to_numpy(np.float32)
              for s in ("s", "e", "l", "d")}
        for tgt in ("a", "p")
    }
    YARR = {tgt: m[YCOL[tgt]].to_numpy() for tgt in ("a", "p")}
    MATCH = m["match"].to_numpy()

    def make_w(df, dist):
        pc = df["prefix_len"].value_counts(normalize=True)
        raw = df["prefix_len"].map(dist).fillna(0.0) / df["prefix_len"].map(pc)
        raw = raw.fillna(0.0)
        return (raw / raw.sum()).to_numpy()

    w_all = make_w(m, dist_all)
    w_ov = make_w(m, dist_ov)
    w_non = make_w(m, dist_non)

    def probs_of(tgt, sources, weights):
        out = None
        for s, wgt in zip(sources, weights):
            if wgt > 0:
                out = MATS[tgt][s] * wgt if out is None else out + MATS[tgt][s] * wgt
        return out

    def simplex(n, step=0.05):
        vals = np.arange(0, 1 + 1e-9, step)
        return [c for c in itertools.product(vals, repeat=n)
                if abs(sum(c) - 1.0) < 1e-9]

    def sweep(tgt, sources, wts):
        y = YARR[tgt]
        results = []
        for combo in simplex(len(sources)):
            sc = wmacro_f1(y, probs_of(tgt, sources, combo).argmax(1), wts, N[tgt])
            results.append((sc, combo))
        results.sort(key=lambda r: -r[0])
        return results

    report = {"rows": int(len(m))}

    # ---- per-source references (full-test weights) ----
    for tgt in ("a", "p"):
        for s in ("s", "e", "l", "d"):
            report[f"{tgt}_{s}_all_raw"] = wmacro_f1(
                YARR[tgt], MATS[tgt][s].argmax(1), w_all, N[tgt]
            )
    print("[tune3] per-source (w_all):",
          {k: round(v, 4) for k, v in report.items() if k.endswith("_all_raw")},
          flush=True)

    def run_target(tgt, sources, wts, label):
        results = sweep(tgt, sources, wts)
        best = results[0]
        combo = best[1]
        p = probs_of(tgt, sources, combo)
        rule = nested_rule(p, YARR[tgt], wts, MATCH, N[tgt])
        out = {
            "weights": {k: float(v) for k, v in zip(sources, combo)},
            "raw_wf1": best[0],
            "beta": rule["beta"],
            "thresholds": rule["thresholds"],
            "rule_honest_wf1": rule["honest_wf1"],
        }
        print(f"[tune3] {label}: {out['weights']} raw={out['raw_wf1']:.4f} "
              f"rule_honest={out['rule_honest_wf1']:.4f} beta={out['beta']}", flush=True)
        # runner-ups for robustness check
        for i, (sc, cb) in enumerate(results[1:4], 1):
            print(f"   runner-up{i} {dict(zip(sources, [float(x) for x in cb]))} "
                  f"-> {sc:.4f}", flush=True)
        return out

    point_all = run_target("p", ["e", "d", "s"], w_all, "point_all(no leak)")
    action_ov = run_target("a", ["d", "e", "l", "s"], w_ov, "action_ov(leak)")
    action_non = run_target("a", ["d", "e", "s"], w_non, "action_non")

    prior_p = np.bincount(YARR["p"], minlength=10)[:10].astype(float)
    prior_p = np.where(prior_p > 0, prior_p / prior_p.sum(), 1e-6)
    prior_a = np.bincount(YARR["a"], minlength=15)[:15].astype(float)
    prior_a = np.where(prior_a > 0, prior_a / prior_a.sum(), 1e-6)

    out = {
        "report": report,
        "priors": {"point": prior_p.tolist(), "action": prior_a.tolist()},
        "point_all": point_all,
        "action_ov": action_ov,
        "action_non": action_non,
        "fixed_blocks": {
            "action": {"ly_dl": 0.12, "ly_ml": 0.08, "samson": 0.30, "tunable_total": 0.50},
            "point": {"ly_dl": 0.20, "ly_ml": 0.10, "samson": 0.35, "tunable_total": 0.35},
        },
    }
    (ROOT / "tune_v3.json").write_text(json.dumps(out, indent=2))
    print("[tune3] wrote tune_v3.json", flush=True)


if __name__ == "__main__":
    main()
