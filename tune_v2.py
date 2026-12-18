"""OOF tuning for the v2 ensemble (weights + decision rules), honest nested protocol.

Regimes
-------
- overlap  (1,236 test rallies with true serverGetPoint): point = leak-blend +
  prior_correct(beta) + additive thresholds (nested 2-fold honest evaluation);
  action = tuned tunable-source blend (+ fixed ly/samson block at deployment).
- non-overlap (609 rallies): tuned tunable-source blend + fixed block (raw
  argmax; leak model unavailable).

All metrics are weighted macro-F1 with make_w weights (test prefix dist /
frame prefix dist). Action space = 15 classes (actionIds 0..14), matching the
submission space. Output: tune_v2.json consumed by ensemble_final_v2.py.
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

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
POINT_FAM_W = {"baseline": 0.35, "hgt": 0.20, "interaction": 0.45}


def wmacro_f1(y: np.ndarray, pred: np.ndarray, w: np.ndarray, n_cls: int) -> float:
    y = np.asarray(y)
    pred = np.asarray(pred)
    y_safe = np.where(y < n_cls, y, n_cls)
    key = y_safe.astype(np.int64) * n_cls + pred
    cnt = np.bincount(key, weights=w, minlength=(n_cls + 1) * n_cls)
    cmat = cnt.reshape(n_cls + 1, n_cls)
    tp = np.diag(cmat[:n_cls]).astype(float)
    fp = cmat.sum(axis=0) - tp
    fn = cmat[:n_cls].sum(axis=1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)
    return float(f1.mean())


def wtune_thresholds(probs, y, w, n_cls, grid=WIDE_GRID, max_passes=2):
    thr = np.zeros(n_cls)

    def score(t):
        return wmacro_f1(y, apply_thresholds(probs, t), w, n_cls)

    best = score(thr)
    for _ in range(max_passes):
        moved = False
        for c in range(n_cls):
            best_v, best_local = thr[c], best
            for v in grid:
                t = thr.copy()
                t[c] = v
                s = score(t)
                if s > best_local + 1e-9:
                    best_local, best_v = s, v
            if best_v != thr[c]:
                thr[c], best, moved = best_v, best_local, True
        if not moved:
            break
    return thr, best


def nested_rule(probs, y, w, groups, n_cls, betas=BETAS):
    """Honest nested score (2-fold by match) + deployment rule fit on all rows."""
    preds = np.full(len(y), -1, dtype=int)
    gkf = GroupKFold(n_splits=2)
    for tr, te in gkf.split(probs, y, groups):
        prior = np.bincount(y[tr], minlength=n_cls)[:n_cls].astype(float)
        prior = np.where(prior > 0, prior / max(prior.sum(), 1.0), 1e-6)
        best = (-1.0, None, None)
        for beta in betas:
            corr = prior_correct(probs[tr], prior, beta)
            thr, s = wtune_thresholds(corr, y[tr], w[tr], n_cls)
            if s > best[0]:
                best = (s, beta, thr)
        _, beta, thr = best
        ct = prior_correct(probs[te], prior, beta)
        preds[te] = apply_thresholds(ct, thr)
    honest = wmacro_f1(y, preds, w, n_cls)
    # deployment fit (all rows)
    prior = np.bincount(y, minlength=n_cls)[:n_cls].astype(float)
    prior = np.where(prior > 0, prior / max(prior.sum(), 1.0), 1e-6)
    best = (-1.0, None, None)
    for beta in betas:
        corr = prior_correct(probs, prior, beta)
        thr, s = wtune_thresholds(corr, y, w, n_cls)
        if s > best[0]:
            best = (s, beta, thr)
    _, beta, thr = best
    return {"honest_wf1": honest, "beta": float(beta), "thresholds": thr.tolist()}


def main() -> None:
    test = pd.read_csv(DATA / "test_new.csv")
    train = pd.read_csv(DATA / "train.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    old_uids = set(old["rally_uid"].unique())
    tlen = test.groupby("rally_uid").size()
    dist_all = tlen.value_counts(normalize=True)
    dist_ov = tlen[tlen.index.isin(old_uids)].value_counts(normalize=True)
    dist_non = tlen[~tlen.index.isin(old_uids)].value_counts(normalize=True)
    print(f"[tune] test rallies={len(tlen)} overlap={tlen.index.isin(old_uids).sum()}", flush=True)

    v2 = pd.read_parquet(ROOT / "samson" / "artifacts" / "prefix_train_v2.parquet")

    def aligned(npz_path, keys):
        z = np.load(npz_path)
        assert np.array_equal(z["rally_uid"], v2["rally_uid"].to_numpy()), npz_path
        return {k: z[k] for k in keys}

    sec = aligned(ROOT / "second_model_oof.npz", ["action_probs", "point_probs"])
    ext = aligned(ROOT / "extra_second_oof.npz", ["action_probs", "point_probs"])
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

    # ---- DQL action OOF (context_start==0, 15 classes) ----
    da = pd.read_csv(
        ROOT / "dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv",
        usecols=["rally_uid", "fold", "context_start", "prefix_len"]
        + [f"final_action_action_prob_{c}" for c in range(15)],
    )
    da = da[da["context_start"] == 0].drop_duplicates(["rally_uid", "prefix_len"])
    da = da.rename(columns={f"final_action_action_prob_{c}": f"da_{c}" for c in range(15)})
    m = m.merge(
        da[["rally_uid", "prefix_len"] + [f"da_{c}" for c in range(15)]],
        on=["rally_uid", "prefix_len"], how="left",
    )
    cov_a = m[[f"da_{c}" for c in range(15)]].notna().all(1).mean()
    print(f"[tune] dql action join coverage={cov_a:.4f}", flush=True)

    # ---- DQL point OOF (families blended like the test-side blend) ----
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
    cov_p = m[[f"dp_{c}" for c in range(10)]].notna().all(1).mean()
    print(f"[tune] dql point join coverage={cov_p:.4f}", flush=True)
    m = m.dropna(subset=[f"da_{c}" for c in range(15)] + [f"dp_{c}" for c in range(10)])
    m = m.reset_index(drop=True)
    print(f"[tune] OOF frame rows={len(m)}", flush=True)

    def make_w(df, dist):
        pc = df["prefix_len"].value_counts(normalize=True)
        raw = df["prefix_len"].map(dist).fillna(0.0) / df["prefix_len"].map(pc)
        raw = raw.fillna(0.0)
        return (raw / raw.sum()).to_numpy()

    w_ov = make_w(m, dist_ov)
    w_non = make_w(m, dist_non)

    def probs_of(prefix, sources, weights):
        return sum(w * m[[f"{s}{prefix}_{c}" for c in range(N[prefix])]].to_numpy()
                   for s, w in zip(sources, weights) if w > 0)

    N = {"a": 15, "p": 10}
    YCOL = {"a": "y_action", "p": "y_point"}
    MATS = {
        tgt: {s: m[[f"{s}{tgt}_{c}" for c in range(N[tgt])]].to_numpy(np.float32)
              for s in ("s", "e", "l", "d")}
        for tgt in ("a", "p")
    }
    YARR = {tgt: m[YCOL[tgt]].to_numpy() for tgt in ("a", "p")}
    MATCH = m["match"].to_numpy()

    def probs_of(tgt, sources, weights):
        out = None
        for s, wgt in zip(sources, weights):
            if wgt > 0:
                out = MATS[tgt][s] * wgt if out is None else out + MATS[tgt][s] * wgt
        return out

    report = {"coverage_action": float(cov_a), "coverage_point": float(cov_p),
              "rows": int(len(m))}

    # ---- per-source reference scores ----
    for tgt, wts in (("a", w_ov), ("p", w_ov)):
        y = YARR[tgt]
        for s in ("s", "e", "l", "d"):
            p = probs_of(tgt, [s], [1.0])
            report[f"{tgt}_{s}_ov_raw"] = wmacro_f1(y, p.argmax(1), wts, N[tgt])
    print("[tune] per-source overlap raw:", {k: round(v, 4) for k, v in report.items()
                                              if k.endswith("_ov_raw")}, flush=True)

    def simplex(n, step=0.05):
        vals = np.arange(0, 1 + 1e-9, step)
        out = []
        for combo in itertools.product(vals, repeat=n):
            if abs(sum(combo) - 1.0) < 1e-9:
                out.append(combo)
        return out

    def sweep(tgt, sources, wts):
        y = YARR[tgt]
        results = []
        for combo in simplex(len(sources)):
            p = probs_of(tgt, sources, combo)
            sc = wmacro_f1(y, p.argmax(1), wts, N[tgt])
            results.append((sc, combo))
        results.sort(key=lambda r: -r[0])
        return results, y

    def jsonable(res):
        return {"honest_wf1": res["honest_wf1"], "beta": res["beta"],
                "thresholds": res["thresholds"]}

    # ============ POINT, overlap regime (leak valid) ============
    psrc = ["l", "e", "d", "s"]
    presults, y_p = sweep("p", psrc, w_ov)
    print("[tune] point overlap top blends (raw):", flush=True)
    for sc, combo in presults[:6]:
        print(f"   {dict(zip(psrc, combo))} -> {sc:.4f}", flush=True)
    point_overlap = {}
    for label, combo in [("best", presults[0][1])] + [
        (f"top{i+1}", r[1]) for i, r in enumerate(presults[1:5])
    ] + [("leak70_extra30", (0.7, 0.3, 0.0, 0.0)), ("leak_alone", (1.0, 0.0, 0.0, 0.0))]:
        p = probs_of("p", psrc, combo)
        res = nested_rule(p, y_p, w_ov, MATCH, 10)
        raw = wmacro_f1(y_p, p.argmax(1), w_ov, 10)
        point_overlap[label] = {"weights": {k: float(v) for k, v in zip(psrc, combo)},
                                "raw_wf1": raw, **jsonable(res)}
        print(f"[tune] point_ov {label} {point_overlap[label]['weights']}: "
              f"raw={raw:.4f} rule_honest={res['honest_wf1']:.4f} beta={res['beta']}",
              flush=True)

    # ============ POINT, non-overlap regime (no leak) ============
    psrc_n = ["e", "d", "s"]
    presults_n, _ = sweep("p", psrc_n, w_non)
    point_non = {"weights": dict(zip(psrc_n, presults_n[0][1])),
                 "raw_wf1": presults_n[0][0]}
    print(f"[tune] point_non best {point_non['weights']} -> {point_non['raw_wf1']:.4f}",
          flush=True)
    # optional beta prior-correction check on the tunable blend
    y_pn = YARR["p"]
    pn_blend = probs_of("p", psrc_n, presults_n[0][1])
    best_beta = (0.0, point_non["raw_wf1"])
    prior = np.bincount(y_pn, minlength=10).astype(float)
    prior = prior / prior.sum()
    for beta in BETAS:
        corr = prior_correct(pn_blend, prior, beta)
        sc = wmacro_f1(y_pn, corr.argmax(1), w_non, 10)
        if sc > best_beta[1]:
            best_beta = (float(beta), sc)
    point_non["beta"] = best_beta[0]
    point_non["beta_wf1"] = best_beta[1]
    print(f"[tune] point_non beta={best_beta[0]} -> {best_beta[1]:.4f}", flush=True)

    # ============ ACTION, overlap regime (leak allowed) ============
    asrc = ["d", "e", "l", "s"]
    aresults, y_a = sweep("a", asrc, w_ov)
    action_overlap = {"weights": dict(zip(asrc, aresults[0][1])),
                      "raw_wf1": aresults[0][0]}
    print(f"[tune] action_ov best {action_overlap['weights']} -> "
          f"{action_overlap['raw_wf1']:.4f}", flush=True)

    # ============ ACTION, non-overlap regime ============
    asrc_n = ["d", "e", "s"]
    aresults_n, y_an = sweep("a", asrc_n, w_non)
    action_non = {"weights": dict(zip(asrc_n, aresults_n[0][1])),
                  "raw_wf1": aresults_n[0][0]}
    print(f"[tune] action_non best {action_non['weights']} -> "
          f"{action_non['raw_wf1']:.4f}", flush=True)

    # ---- choose point_overlap primary by honest score ----
    best_label = max(point_overlap, key=lambda k: point_overlap[k]["honest_wf1"])
    primary = {k: v for k, v in point_overlap[best_label].items()}
    prior_p = np.bincount(YARR["p"], minlength=10)[:10].astype(float)
    prior_p = np.where(prior_p > 0, prior_p / prior_p.sum(), 1e-6)
    prior_a = np.bincount(YARR["a"], minlength=15)[:15].astype(float)
    prior_a = np.where(prior_a > 0, prior_a / prior_a.sum(), 1e-6)
    out = {
        "report": report,
        "per_source_overlap_raw": {k: v for k, v in report.items()
                                    if k.endswith("_ov_raw")},
        "priors": {"point": prior_p.tolist(), "action": prior_a.tolist()},
        "point_overlap": primary,
        "point_overlap_best_label": best_label,
        "point_overlap_variants": point_overlap,
        "point_nonoverlap": point_non,
        "action_overlap": action_overlap,
        "action_nonoverlap": action_non,
        "fixed_blocks": {
            "action": {"ly_dl": 0.12, "ly_ml": 0.08, "samson": 0.30, "tunable_total": 0.50},
            "point": {"ly_dl": 0.20, "ly_ml": 0.10, "samson": 0.35, "tunable_total": 0.35},
        },
    }
    (ROOT / "tune_v2.json").write_text(json.dumps(out, indent=2))
    print(f"[tune] primary point_overlap = {best_label} "
          f"(honest {primary['honest_wf1']:.4f})", flush=True)
    print("[tune] wrote tune_v2.json", flush=True)


if __name__ == "__main__":
    main()
