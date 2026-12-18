"""Apply the verified winner-dependent end odds to each voter in the point ensemble."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

import evaluate_point_outcome_update as previous
import run_point_upgrades as exp
from evaluate_zone_rerank import load_npz

ROOT = exp.ROOT
OUT = ROOT / "point_vote_outcome"
BASELINE = ROOT / "action_outcome_likelihood/submission_action_outcome.csv"


def update_end(p, delta, known):
    result = p.copy()
    end = expit(logit(np.clip(p[known, 0], 1e-7, 1-1e-7)) + delta)
    result[known, 0] = end
    result[known, 1:] = (1-end[:, None])*exp.base.norm(p[known, 1:])
    return result


def forecasts(c, cfg, raw, known, sam_folds, sam_rules):
    old = previous.predict(c, cfg, raw, known, "end_full")
    delta = (logit(raw["conditioned"][known, 0].clip(1e-7, 1-1e-7))
             - logit(raw["control"][known, 0].clip(1e-7, 1-1e-7)))
    core = exp.base.mixture([c[k + "_1"] for k in ("d", "e", "s")], cfg)
    core = update_end(core, delta, known)
    sam = update_end(c["sam_1"], delta, known)
    sam_pred = c["sam_pred_1"].copy()
    for fold in np.unique(sam_folds):
        mask = sam_folds == fold
        rule = sam_rules[int(fold)]
        assert np.array_equal(exp.base.decide(c["sam_1"][mask], rule), sam_pred[mask])
        sam_pred[mask] = exp.base.decide(sam[mask], rule)
    dl = update_end(c["dl_1"], delta, known)
    ml = update_end(c["ml_1"], delta, known)
    config = {"weights": [1., 0., 0.], "rule": cfg["rule"]}
    candidate = exp.base.finish_block([core]*3, config, dl, ml, sam, sam_pred, 1, "hard").argmax(1)
    assert np.array_equal(candidate[~known], old[~known])
    return old, candidate


def main():
    OUT.mkdir(exist_ok=True)
    assert exp.sha(BASELINE) == exp.read(ROOT / "action_outcome_likelihood/scores.json")["sha256"]
    c = load_npz("clean_recipe_postcal/oof_components.npz")
    idx = c.pop("v2_index")
    frame = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet").iloc[idx].reset_index(drop=True)
    raw = load_npz("point_upgrades/oof.npz")
    assert np.array_equal(raw["rally_uid"][idx], frame.rally_uid)
    assert np.array_equal(raw["prefix_len"][idx], frame.prefix_len)
    raw = {k: raw[k][idx] for k in ("conditioned", "control")}
    match_folds = pd.read_csv(ROOT / "clean_experiments/validation_samples.csv",
                              usecols=["match", "fold"]).drop_duplicates().set_index("match")
    assert match_folds.index.is_unique
    sam_folds = match_folds.loc[frame.match].fold.to_numpy()
    sam_rules = {int(k): v[1] for k, v in exp.read(ROOT / "clean_round2/outer_calibration_rules.json").items()}
    cfg = exp.read(ROOT / "clean_recipe/original_point_diagnostic.json")
    availability = pd.read_csv(ROOT / "point_upgrades/validation_availability_mask.csv").set_index("rally_uid")
    known = availability.loc[frame.rally_uid].simulated_known.to_numpy()
    matches = np.unique(frame.match)
    available_matches = np.random.default_rng(216080).permutation(matches)[:round(len(matches)*55/79)]
    match_known = frame.match.isin(available_matches).to_numpy()
    test = pd.read_csv(exp.base.ref.first.DATA / "test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    length = frame.prefix_len.to_numpy()
    y = frame.y_pointId.to_numpy(int)
    w = exp.base.weights(length, dist)
    fixed, new, stress_fixed, stress_new = [np.empty_like(y) for _ in range(4)]
    folds = []
    for fold, (_, va) in enumerate(GroupKFold(2).split(frame, groups=frame.match)):
        comp = {k: v[va] for k, v in c.items() if k.endswith("_1")}
        local = {k: v[va] for k, v in raw.items()}
        config = cfg["outer_configs"][str(fold)]
        fixed[va], new[va] = forecasts(comp, config, local, known[va], sam_folds[va], sam_rules)
        stress_fixed[va], stress_new[va] = forecasts(comp, config, local, match_known[va], sam_folds[va], sam_rules)
        fw = exp.base.weights(length[va], dist)
        folds.append([exp.base.wf1(y[va], p[va], fw, 10) for p in (fixed, new)])
    reference = load_npz("end_specialist/recipe_predictions.npz")
    assert np.array_equal(idx, reference["v2_index"]) and np.array_equal(fixed, reference["0.0"])
    ci = exp.match_ci(frame, y, {"old": fixed, "candidate": new}, [w], "old", 216082)["candidate"]
    unique = ~frame.duplicated(["rally_uid", "prefix_len"]).to_numpy()
    uw = exp.base.weights(length[unique], dist)
    unique_scores = [exp.base.wf1(y[unique], p[unique], uw, 10) for p in (fixed, new)]
    stress_scores = [exp.base.wf1(y, p, w, 10) for p in (stress_fixed, stress_new)]
    passed = all(b > a for a, b in folds) and ci[0] > 0 and unique_scores[1] > unique_scores[0] and stress_scores[1] > stress_scores[0]
    summary = {"baseline_online_score_user_screenshot": .40645, "baseline_sha256": exp.sha(BASELINE),
               "point_f1_previous_candidate": [exp.base.wf1(y, p, w, 10) for p in (fixed, new)],
               "paired_95pct": ci, "folds": folds, "unique_prefix": unique_scores,
               "match_availability": stress_scores, "passed": bool(passed),
               "warning": "Reused development data, simulated availability and upstream DQL dependence."}
    if passed:
        tc = load_npz("clean_recipe_postcal/test_components.npz")
        tm = load_npz("point_upgrades/test_raw.npz")
        uid = tc["rally_uid"]
        known_test = tm["known_test"]
        verified = pd.read_csv(ROOT / "known_sgp_training/verified_known_labels.csv")
        assert len(uid) == len(np.unique(uid)) == 1845 and len(verified) == 1236
        assert np.array_equal(uid, tm["rally_uid"]) and np.array_equal(known_test, np.isin(uid, verified.rally_uid))
        deploy = exp.read(ROOT / "clean_round2/deployment_rules.json")[1]
        old, pred = forecasts(tc, cfg["deployment"], tm, known_test, np.zeros(len(uid), int), {0: deploy})
        baseline = pd.read_csv(BASELINE, float_precision="round_trip").set_index("rally_uid")
        assert set(uid) == set(baseline.index) and baseline.index.is_unique
        assert np.array_equal(old, baseline.loc[uid].pointId)
        output = baseline.copy()
        output.loc[uid, "pointId"] = pred
        path = OUT / "submission_point_vote_outcome.csv"
        output.to_csv(path, lineterminator="\n")
        check = pd.read_csv(path, float_precision="round_trip").set_index("rally_uid")
        pd.testing.assert_frame_equal(check, output, check_exact=True)
        pd.testing.assert_frame_equal(check.drop(columns="pointId"), baseline.drop(columns="pointId"), check_exact=True)
        summary.update(changed_points=int((pred != old).sum()), sha256=exp.sha(path))
    exp.save(OUT / "scores.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
