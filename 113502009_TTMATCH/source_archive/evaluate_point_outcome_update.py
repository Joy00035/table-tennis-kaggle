"""Use paired point estimators to transfer only their winner-dependent signal."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

import run_point_upgrades as exp

ROOT = exp.ROOT
OUT = ROOT / "point_outcome_update"
METHODS = {"previous15": ("mix", .15), "mix30": ("mix", .30), "mix50": ("mix", .5),
           "end_half": ("end", .5), "end_full": ("end", 1.),
           "all_half": ("all", .5), "all_full": ("all", 1.)}


def predict(components, config, raw, available, method):
    base = exp.base
    core = base.mixture([components[key + "_1"] for key in ("d", "e", "s")], config)
    prior = core[available]
    cond = raw["conditioned"][available].clip(1e-7, 1-1e-7)
    ctrl = raw["control"][available].clip(1e-7, 1-1e-7)
    kind, strength = METHODS[method]
    if kind == "mix":
        updated = (1-strength)*prior + strength*cond
    elif kind == "end":
        shift = logit(cond[:, 0])-logit(ctrl[:, 0])
        p0 = expit(logit(prior[:, 0].clip(1e-7, 1-1e-7)) + strength*shift)
        updated = np.column_stack([p0, (1-p0[:, None])*base.norm(prior[:, 1:])])
    else:
        updated = prior*(cond/ctrl)**strength
    core[available] = base.norm(updated)
    pure = {"weights": [1., 0., 0.], "rule": config["rule"]}
    return base.finish_block([core]*3, pure, components["dl_1"], components["ml_1"],
                             components["sam_1"], components["sam_pred_1"], 1, "hard").argmax(1)


def main():
    OUT.mkdir(exist_ok=True)
    parent = ROOT/"point_upgrades"
    configs = exp.read(ROOT/"clean_recipe/original_point_diagnostic.json")
    c = np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
    vi = c["v2_index"]
    v = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet").iloc[vi].reset_index(drop=True)
    z = np.load(parent/"oof.npz")
    assert np.array_equal(z["rally_uid"][vi], v.rally_uid) and np.array_equal(z["prefix_len"][vi], v.prefix_len)
    mask = pd.read_csv(parent/"validation_availability_mask.csv").set_index("rally_uid").loc[v.rally_uid].simulated_known.to_numpy()
    test = pd.read_csv(exp.base.ref.first.DATA/"test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = exp.base.weights(v.prefix_len.to_numpy(), dist)
    y = v.y_pointId.to_numpy()
    groups = list(GroupKFold(2).split(v, groups=v.match))
    pred = {k:np.zeros(len(v), int) for k in METHODS}
    for i, (_, va) in enumerate(groups):
        local = {k:c[k][va] for k in c.files if k.endswith("_1")}
        raw = {k:z[k][vi[va]] for k in ("conditioned", "control")}
        for name in METHODS:
            pred[name][va] = predict(local, configs["outer_configs"][str(i)], raw, mask[va], name)
    assert np.array_equal(pred["previous15"], np.load(parent/"recipe_predictions.npz")["conditioned"])
    def score(name, rows):
        return exp.base.wf1(y[rows], pred[name][rows], w[rows], 10)
    all_rows = np.arange(len(v))
    results = {name:score(name, all_rows) for name in METHODS}
    cv = np.zeros(len(v), int)
    picks = []
    for tr, va in groups:
        pick = max(METHODS, key=lambda k:score(k, tr))
        picks.append(pick)
        cv[va] = pred[pick][va]
    selected = max(results, key=results.get)
    pred["cross_selected"] = cv
    ci = exp.match_ci(v,y,pred,[w],"previous15",216062)
    header = {"previous_recipe_baseline":exp.read(parent/"recipe_scores.json")["scores"]["baseline"]["wf1"],
              "scores":results, "fold_choices":picks, "full_choice":selected,
              "cross_selected":exp.base.wf1(y,cv,w,10), "paired_delta_vs_previous15":ci,
              "warning":"Decision-layer comparison on reused development matches; upstream DQL validation dependence remains."}
    target = np.load(ROOT/"clean_recipe_postcal/test_components.npz")
    raw = np.load(parent/"test_raw.npz")
    assert np.array_equal(raw["rally_uid"], target["rally_uid"])
    known = raw["known_test"]
    old = pd.read_csv(parent/"submission_conditioned_point_only.csv",float_precision="round_trip").set_index("rally_uid")
    assert old.index.is_unique and set(old.index)==set(target["rally_uid"])
    original = old.loc[target["rally_uid"]]
    assert np.array_equal(predict(target,configs["deployment"],raw,known,"previous15"),original.pointId)
    candidate = predict(target,configs["deployment"],raw,known,selected)
    assert np.array_equal(candidate[~known],original.pointId.to_numpy()[~known])
    out = original.assign(pointId=candidate).loc[old.index]
    path = OUT/"submission_outcome_update.csv"
    out.to_csv(path,lineterminator="\n")
    readback = pd.read_csv(path,float_precision="round_trip").set_index("rally_uid")
    pd.testing.assert_frame_equal(readback,out,check_exact=True)
    header["changes_vs_previous15"] = int(out.pointId.ne(old.pointId).sum())
    header["known_rallies"] = int(known.sum())
    header["changes_vs_0398"] = int(out.pointId.ne(pd.read_csv(ROOT/"known_sgp_training/submission_known_sgp_blend.csv").set_index("rally_uid").loc[out.index].pointId).sum())
    header["sha256"] = exp.sha(path)
    exp.save(OUT/"scores.json",header)
    print(json.dumps(header,indent=2))


if __name__=="__main__":
    main()
