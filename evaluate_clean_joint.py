"""Choose the deployment branch per task on development folds; audit the locked result."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import run_clean_joint as joint


def paired_interval(valid, base, candidate, base_dec, candidate_dec):
    # Resample whole matches with the same multiplicity across all three cuts and both models.
    groups = np.unique(valid.match, return_inverse=True)[1]
    count = groups.max()+1
    seeds = [valid[f"seed_{s}"].to_numpy() for s in (11,22,33)]
    y = valid[joint.ref.LABELS].to_numpy()
    combos = [[y[:,i]*n+d[i] for i,n in enumerate((19,10))] for d in (base_dec,candidate_dec)]
    rng = np.random.default_rng(10031)
    diff = []
    for _ in range(300):
        w = np.bincount(rng.integers(count,size=count),minlength=count)[groups]
        delta = 0.
        for keep in seeds:
            weights = w[keep]
            for j, probs in enumerate((base,candidate)):
                score = .2*roc_auc_score(y[keep,2],probs[2][keep],sample_weight=weights)
                for n, pairs in zip((19,10),combos[j]):
                    cm = np.bincount(pairs[keep],weights=weights,minlength=n*n).reshape(n,n)
                    denom = cm.sum(0)+cm.sum(1)
                    score += .4*np.divide(2*cm.diagonal(),denom,out=np.zeros(n),where=denom>0).mean()
                delta += score if j else -score
        diff.append(delta/len(seeds))
    return np.quantile(diff,[.025,.975]).tolist()


def main():
    torch.set_num_threads(3)
    report = joint.read(joint.OUT/"scores.json")
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    old = np.load(joint.R2/"selected_oof.npz")
    new = np.load(joint.OUT/"oof.npz")
    assert np.array_equal(old["row_index"], new["row_index"]) and np.array_equal(new["row_index"], valid.index)
    keys = ["action_f1_19", "point_f1", "server_auc"]
    names = joint.ref.NAMES
    base = [old[k] for k in names]
    net = [new[k] for k in names]
    branches = {"round2":base, "blend":joint.combine(base,net), "joint":net}
    choice = [max(branches, key=lambda b: report["development"][b]["mean"][key]) for key in keys]
    probs = [branches[b][i] for i,b in enumerate(choice)]
    rule = joint.read(joint.R2/"outer_calibration_rules.json")
    fold = pd.read_csv(joint.ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    fold_id = valid.rally_uid.map(fold).to_numpy()
    pred = [np.zeros(len(valid),dtype=int) for _ in range(2)]
    for f in range(5):
        mask = fold_id == f
        for dest, vals in zip(pred,joint.decisions([p[mask] for p in probs],rule[str(f)])):
            dest[mask] = vals
    development = joint.ref.seed_scores(valid,probs,pred)
    interval = paired_interval(valid,base,probs,[old["action_prediction"],old["point_prediction"]],pred)
    monitor = {key:report["monitor"][b][key] for key,b in zip(keys,choice)}
    monitor["overall"] = .4*monitor[keys[0]]+.4*monitor[keys[1]]+.2*monitor[keys[2]]
    # All branches evaluated on the exact same held-out matches; each term is separable.
    diagnostic = {}
    for label, cut in [("serve",valid.prefix_len==1),("third",valid.prefix_len==2),("later",valid.prefix_len>=3)]:
        mask = (valid.seed_11 & cut).to_numpy()
        def score(p,d):
            return joint.ref.evaluate(valid.loc[mask], [v[mask] for v in p], [v[mask] for v in d])
        diagnostic[label] = {"n":int(mask.sum()), "selected":score(probs,pred),
                             "round2":score(base,[old["action_prediction"],old["point_prediction"]])}
    # Rebuild predictions using the final model and verify against the fixed fusion CSV.
    checkpoint = torch.load(joint.OUT/"final.pt", map_location="cpu", weights_only=True)
    model = joint.JointStroke(checkpoint["model"]["seen"])
    model.load_state_dict(checkpoint["model"])
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    xt,mt = joint.encode(test,False)
    net = joint.predict((model.eval(),checkpoint["priors"]),xt,torch.arange(len(mt)))
    z = np.load(joint.R2/"test_predictions.npz")
    assert np.array_equal(z["rally_uid"],mt.rally_uid)
    base = [z[k] for k in names]
    branches = {"round2":base, "blend":joint.combine(base,net), "joint":net}
    deploy = joint.read(joint.R2/"deployment_rules.json")
    def submission(probs):
        a,p = joint.decisions(probs,deploy)
        frame = pd.DataFrame({"rally_uid":mt.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
        return frame.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    fixed = submission(branches["blend"])
    pd.testing.assert_frame_equal(fixed, pd.read_csv(joint.OUT/"submission_joint_blend.csv"),check_exact=False)
    selected = submission([branches[b][i] for i,b in enumerate(choice)])
    assert selected.rally_uid.is_unique and len(selected)==1845 and selected.serverGetPoint.between(0,1).all()
    if len(set(choice)) == 1 and choice[0] in ("round2","blend"):
        path = joint.R2/"submission_round2.csv" if choice[0]=="round2" else joint.OUT/"submission_joint_blend.csv"
        pd.testing.assert_frame_equal(selected, pd.read_csv(path),check_exact=False)
    else:
        path = joint.OUT/"submission_selected.csv"
        selected.to_csv(path,index=False,lineterminator="\n")
    result = {"branch_by_task":dict(zip(names,choice)), "development":development,"monitor":monitor,
              "submission":str(path.relative_to(joint.ROOT)), "seed11_by_phase":diagnostic,
              "development_paired_match_bootstrap_95pct":interval}
    joint.ref.first.write_json(joint.OUT/"branch_selection.json",result)
    print(choice,development["mean"],monitor)


if __name__ == "__main__":
    main()
