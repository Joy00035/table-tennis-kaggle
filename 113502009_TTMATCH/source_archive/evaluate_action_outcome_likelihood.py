"""Transfer a match-held-out action/outcome likelihood from official rally transitions."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import run_point_upgrades as exp
from evaluate_zone_rerank import load_npz

ROOT = exp.ROOT
OUT = ROOT / "action_outcome_likelihood"


def context(length, last):
    # Distinguish serve returns, the next two strokes, then longer exchanges by parity.
    phase = np.where(length <= 3, length, 4 + length % 2)
    return phase, phase * 20 + last


def counts(keys, actions, aligned, size):
    pair = keys * 15 + actions
    count = np.bincount(pair, minlength=size * 15).reshape(size, 15)
    wins = np.bincount(pair, weights=aligned, minlength=size * 15).reshape(size, 15)
    return count, wins


def likelihood(train):
    length = train.strikeNumber.to_numpy(int)
    aligned = train.serverGetPoint.to_numpy() == length % 2
    actions = train.next_action.to_numpy(int)
    phase, fine = context(length, train.actionId.to_numpy(int))
    cnt, wins = counts(phase, actions, aligned, 6)
    # The table entries estimate P(winner agrees with prefix parity | action, context).
    pooled = (wins.sum(0) + 1) / (cnt.sum(0) + 2)
    by_phase = (wins + 30 * pooled) / (cnt + 30)
    cnt, wins = counts(fine, actions, aligned, 120)
    return (wins + 30 * by_phase[np.arange(120) // 20]) / (cnt + 30)


def forecast(c, config, table, length, last, winner, known):
    core = exp.base.mixture([c[k + "_0"] for k in ("d", "e", "s")], config)
    baseline = exp.base.decide(core, config["rule"])
    _, key = context(length[known], last[known])
    agree = winner[known] == length[known] % 2
    factor = np.where(agree[:, None], table[key], 1 - table[key])
    # A fixed half-strength update limits dependence on the coarse context table.
    core[known] = exp.base.norm(core[known] * np.sqrt(factor))
    pred = exp.base.decide(core, config["rule"])
    assert np.array_equal(baseline[~known], pred[~known])
    return baseline, pred


def interval(y, old, new, weights, matches):
    ids, ix = np.unique(matches, return_inverse=True)
    matrices = []
    for pred in (old, new):
        cm = np.zeros((len(ids), 19, 19))
        np.add.at(cm, (ix, y, pred), weights)
        matrices.append(cm)
    rng = np.random.default_rng(216079)
    gains = []
    for _ in range(1000):
        sample = rng.integers(len(ids), size=len(ids))
        f1 = []
        for block in matrices:
            cm = block[sample].sum(0)
            den = cm.sum(0) + cm.sum(1)
            f1.append(np.divide(2 * cm.diagonal(), den, out=np.zeros(19), where=den > 0).mean())
        gains.append(f1[1] - f1[0])
    return np.quantile(gains, [.025, .975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(exp.base.ref.first.DATA / "train.csv").sort_values(["rally_uid", "strikeNumber"])
    raw["next_action"] = raw.groupby("rally_uid").actionId.shift(-1)
    train = raw.loc[raw.next_action.between(0, 14)].copy()
    assert raw.actionId.between(0, 18).all()
    test = pd.read_csv(exp.base.ref.first.DATA / "test_new.csv")
    sizes = test.groupby("rally_uid").size()
    dist = sizes.value_counts(normalize=True)
    c = load_npz("clean_recipe_postcal/oof_components.npz")
    idx = c.pop("v2_index")
    frame = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet").iloc[idx].reset_index(drop=True)
    av = pd.read_csv(ROOT / "point_upgrades/validation_availability_mask.csv").set_index("rally_uid")
    known = av.loc[frame.rally_uid].simulated_known.to_numpy()
    unique_matches = np.unique(frame.match)
    held_known = np.random.default_rng(216080).permutation(unique_matches)[:round(len(unique_matches) * 55/79)]
    match_mask = frame.match.isin(held_known).to_numpy()
    cfg = exp.read(ROOT / "clean_recipe/deployment.json")
    lengths = frame.prefix_len.to_numpy(int)
    y = frame.y_actionId.to_numpy(int)
    raw_index = raw.set_index(["rally_uid", "strikeNumber"])
    keys = pd.MultiIndex.from_arrays([frame.rally_uid, lengths])
    aligned_raw = raw_index.loc[keys]
    assert np.array_equal(aligned_raw.actionId, frame.last1_actionId)
    assert np.array_equal(aligned_raw.next_action, y)
    assert np.array_equal(aligned_raw.serverGetPoint, frame.y_serverGetPoint)
    old = np.empty_like(y)
    new = np.empty_like(y)
    stress = np.empty_like(y)
    by_fold = []
    for fold, (_, va) in enumerate(GroupKFold(2).split(frame, groups=frame.match)):
        fit = train.loc[~train.match.isin(frame.match.iloc[va])]
        assert set(fit.match).isdisjoint(frame.match.iloc[va])
        table = likelihood(fit)
        local = {key: c[key][va] for key in ("d_0", "e_0", "s_0")}
        args = (local, cfg["nested_folds"][f"0_{fold}"], table, lengths[va],
                frame.last1_actionId.to_numpy(int)[va], frame.y_serverGetPoint.to_numpy()[va])
        old[va], new[va] = forecast(*args, known[va])
        _, stress[va] = forecast(*args, match_mask[va])
        w = exp.base.weights(lengths[va], dist)
        by_fold.append([exp.base.wf1(y[va], p[va], w, 19) for p in (old, new)])
    reference = load_npz("clean_recipe_phase/nested_predictions.npz")
    assert np.array_equal(idx, reference["v2_index"]) and np.array_equal(old, reference["uploaded_0"])
    w = exp.base.weights(lengths, dist)
    different = ~frame.duplicated(["rally_uid", "prefix_len"]).to_numpy()

    def compare(mask, classes, alternative):
        wt = exp.base.weights(lengths[mask], dist)
        return [exp.base.wf1(y[mask], p[mask], wt, classes) for p in (old, alternative)]

    all_rows = np.ones(len(y), bool)
    gains = interval(y, old, new, w, frame.match)
    unique_scores = compare(different, 19, new)
    stress_scores = compare(all_rows, 19, stress)
    passed = all(b > a for a, b in by_fold) and gains[0] > 0 and unique_scores[1] > unique_scores[0] and stress_scores[1] > stress_scores[0]
    result = {"action_F1_19_previous_then_new": compare(all_rows, 19, new),
              "action_F1_15": compare(all_rows, 15, new), "folds_F1_19": by_fold,
              "bootstrap_95pct_gain_F1_19": gains, "deduplicated_F1_19": unique_scores,
              "whole_match_availability_F1_19": stress_scores, "passed": bool(passed),
              "oof_rows": len(y), "matches": len(unique_matches), "table_transitions": len(train),
              "limitation": "Previously reused development matches; availability simulated. Fixed half-strength."}
    if passed:
        tc = load_npz("clean_recipe_postcal/test_components.npz")
        uid = tc["rally_uid"]
        verified = pd.read_csv(ROOT / "known_sgp_training/verified_known_labels.csv").set_index("rally_uid")
        labels = verified.y_serverGetPoint.reindex(uid)
        known_test = labels.notna().to_numpy()
        assert len(uid) == 1845 and known_test.sum() == 1236 and verified.index.is_unique
        last = test.sort_values("strikeNumber").groupby("rally_uid").tail(1).set_index("rally_uid").loc[uid]
        assert np.array_equal(last.strikeNumber, sizes.loc[uid])
        previous, candidate = forecast(tc, cfg["core"][0], likelihood(train), sizes.loc[uid].to_numpy(),
            last.actionId.to_numpy(int), labels.to_numpy(), known_test)
        baseline = pd.read_csv(ROOT / "point_outcome_update/submission_outcome_update.csv",
                               float_precision="round_trip").set_index("rally_uid")
        assert baseline.index.is_unique and set(uid) == set(baseline.index)
        assert np.array_equal(previous, baseline.loc[uid].actionId)
        output = baseline.copy()
        output.loc[uid, "actionId"] = candidate
        path = OUT / "submission_action_outcome.csv"
        output.to_csv(path, lineterminator="\n")
        check = pd.read_csv(path, float_precision="round_trip").set_index("rally_uid")
        pd.testing.assert_frame_equal(output, check, check_exact=True)
        pd.testing.assert_frame_equal(check.drop(columns="actionId"), baseline.drop(columns="actionId"), check_exact=True)
        result.update(test_changes=int(np.sum(previous != candidate)), sha256=exp.sha(path))
        online_base = pd.read_csv(ROOT / "known_sgp_training/submission_known_sgp_blend.csv",
                                  float_precision="round_trip").set_index("rally_uid")
        assert online_base.index.equals(baseline.index) and np.array_equal(online_base.actionId, baseline.actionId)
        isolated = online_base.assign(actionId=check.actionId)
        control_path = OUT / "submission_action_only_vs_0398.csv"
        isolated.to_csv(control_path, lineterminator="\n")
        readback = pd.read_csv(control_path, float_precision="round_trip").set_index("rally_uid")
        pd.testing.assert_frame_equal(readback, isolated, check_exact=True)
        pd.testing.assert_frame_equal(readback.drop(columns="actionId"), online_base.drop(columns="actionId"), check_exact=True)
        result["action_only_sha256"] = exp.sha(control_path)
    exp.save(OUT / "scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
