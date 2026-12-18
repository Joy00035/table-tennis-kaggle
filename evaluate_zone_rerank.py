"""Cross-fit a class-aware court-zone decoder while preserving the ending decision."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import evaluate_point_outcome_update as previous
import run_point_upgrades as exp

ROOT = exp.ROOT
OUT = ROOT / "zone_rerank"


def load_npz(path):
    with np.load(ROOT / path) as archive:
        return dict(archive)


def inputs(components, lengths):
    # These three models have both tasks available for every validation and test row.
    blocks = []
    for source in ("sam", "ml", "dl"):
        for task in (0, 1):
            logp = np.log(components[f"{source}_{task}"].clip(.001, 1))
            blocks.append(logp - logp.mean(axis=1, keepdims=True))
    blocks.append(np.column_stack([lengths == 1, lengths == 2, lengths % 2]))
    return np.column_stack(blocks)


def decode(prob, gate, mass, half_f1):
    utility = (prob[:, 1:] - half_f1[1:]) / mass[1:]
    return np.where(gate == 0, 0, 1 + utility.argmax(axis=1))


def fit_decoder(x, y, w, gate):
    classifier = LogisticRegression(C=.03, max_iter=1800, tol=1e-5)
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(x, y, logisticregression__sample_weight=w * len(w))
    assert np.array_equal(model.classes_, np.arange(10)) and classifier.n_iter_.max() < classifier.max_iter
    prob = model.predict_proba(x)
    truth_mass = w @ prob
    current = gate
    # For class j the macro-F1 marginal utility is proportional to
    # (P(j | x) - F1_j/2) / (true_mass_j + predicted_mass_j).
    for step in range(50):
        proposed_mass = truth_mass + np.bincount(current, weights=w, minlength=10)
        tp = np.bincount(current, weights=w * prob[np.arange(len(w)), current], minlength=10)
        if step == 0:
            mass, matched = proposed_mass, tp
        else:
            mass = .8 * mass + .2 * proposed_mass
            matched = .8 * matched + .2 * tp
        half_f1 = matched / mass
        current = decode(prob, gate, mass, half_f1)
    return model, mass, half_f1


def baseline_gate(c, raw, known, cfg):
    return previous.predict(c, cfg, raw, known, "end_full")


def main():
    OUT.mkdir(exist_ok=True)
    c = load_npz("clean_recipe_postcal/oof_components.npz")
    idx = c.pop("v2_index")
    frame = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet").iloc[idx].reset_index(drop=True)
    lengths = frame.prefix_len.to_numpy()
    y = frame.y_pointId.to_numpy()
    raw = load_npz("point_upgrades/oof.npz")
    assert np.array_equal(raw["rally_uid"][idx], frame.rally_uid)
    assert np.array_equal(raw["prefix_len"][idx], lengths)
    multi = {k: raw[k][idx] for k in ("control", "conditioned")}
    availability = pd.read_csv(ROOT / "point_upgrades/validation_availability_mask.csv").set_index("rally_uid")
    known = availability.loc[frame.rally_uid].simulated_known.to_numpy()
    configs = exp.read(ROOT / "clean_recipe/original_point_diagnostic.json")
    test = pd.read_csv(exp.base.ref.first.DATA / "test_new.csv")
    sizes = test.groupby("rally_uid").size()
    dist = sizes.value_counts(normalize=True)
    x = inputs(c, lengths)
    fixed = np.empty(len(frame), int)
    new = np.empty_like(fixed)
    by_fold = []
    for fold, (tr, va) in enumerate(GroupKFold(2).split(frame, groups=frame.match)):
        assert set(frame.match.iloc[tr]).isdisjoint(frame.match.iloc[va])
        cfg = configs["outer_configs"][str(fold)]
        # Apply the same outer-training rule to both halves within this fit.
        gate = baseline_gate(c, multi, known, cfg)
        model, mass, half = fit_decoder(x[tr], y[tr], exp.base.weights(lengths[tr], dist), gate[tr])
        fixed[va] = gate[va]
        new[va] = decode(model.predict_proba(x[va]), gate[va], mass, half)
        weights = exp.base.weights(lengths[va], dist)
        by_fold.append([exp.base.wf1(y[va], p[va], weights, 10) for p in (fixed, new)])
    reference = load_npz("end_specialist/recipe_predictions.npz")
    assert np.array_equal(idx, reference["v2_index"]) and np.array_equal(fixed, reference["0.0"])
    assert np.array_equal(fixed == 0, new == 0)
    predictions = {"previous": fixed, "zone": new}
    w = exp.base.weights(lengths, dist)
    ci = exp.match_ci(frame, y, predictions, [w], "previous", 216078)["zone"]
    unique = ~frame.duplicated(["rally_uid", "prefix_len"]).to_numpy()

    def scores(mask):
        weights = exp.base.weights(lengths[mask], dist)
        return {k: exp.base.wf1(y[mask], p[mask], weights, 10) for k, p in predictions.items()}

    overall = scores(np.ones(len(frame), bool))
    single = scores(unique)
    passed = all(b > a for a, b in by_fold) and ci[0] > 0 and single["zone"] > single["previous"]
    result = {"scores": overall, "folds_previous_then_zone": by_fold, "paired_match_95pct": ci,
              "deduplicated": single, "unique_prefixes": int(unique.sum()), "matches": int(frame.match.nunique()),
              "simulated_known": scores(known), "simulated_unknown": scores(~known),
              "per_class": {k: f1_score(y, p, labels=range(10), average=None, sample_weight=w,
                                         zero_division=0).tolist() for k, p in predictions.items()},
              "oof_rows": len(frame), "passed": bool(passed),
              "limitation": "Reused development matches and existing upstream OOF dependence in the ending gate."}
    if passed:
        baseline = pd.read_csv(ROOT / "point_outcome_update/submission_outcome_update.csv",
                               float_precision="round_trip").set_index("rally_uid")
        target = load_npz("clean_recipe_postcal/test_components.npz")
        target_uid = target.pop("rally_uid")
        tm = load_npz("point_upgrades/test_raw.npz")
        assert np.array_equal(tm["rally_uid"], target_uid)
        assert baseline.index.is_unique and set(baseline.index) == set(target_uid)
        gate = baseline_gate(target, tm, tm["known_test"], configs["deployment"])
        assert np.array_equal(gate, baseline.loc[target_uid].pointId)
        full_gate = baseline_gate(c, multi, known, configs["deployment"])
        model, mass, half = fit_decoder(x, y, w, full_gate)
        tp = model.predict_proba(inputs(target, sizes.loc[target_uid].to_numpy()))
        new_test = decode(tp, gate, mass, half)
        assert np.array_equal(new_test == 0, gate == 0)
        output = baseline.copy()
        output.loc[target_uid, "pointId"] = new_test
        path = OUT / "submission_zone_rerank.csv"
        output.to_csv(path, lineterminator="\n")
        check = pd.read_csv(path, float_precision="round_trip").set_index("rally_uid")
        pd.testing.assert_frame_equal(check, output, check_exact=True)
        pd.testing.assert_frame_equal(check.drop(columns="pointId"), baseline.drop(columns="pointId"), check_exact=True)
        assert len(check) == 1845 and check.pointId.isin(range(10)).all()
        result.update(test_changes=int((gate != new_test).sum()), submission_sha256=exp.sha(path))
    exp.save(OUT / "scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
