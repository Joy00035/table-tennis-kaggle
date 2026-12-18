"""Match-excluded serve retrieval, evaluated against the existing joint blend."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_clean_joint as joint

ROOT = joint.ROOT
OUT = ROOT / "clean_retrieval"
NAMES = joint.ref.NAMES
KEYS = ["action_f1_19", "point_f1", "server_auc"]
SPECS = [(64, 1.), (256, 1.), (256, 2.)]
FRACTIONS = [0., .15, .3, .5]
FIELDS = ["spinId","strengthId","pointId","actionId","handId","positionId","sex",
          "gamePlayerOtherId","gamePlayerId"]


def save(name, value):
    joint.ref.first.write_json(OUT/name, value)


def log(message):
    print(message,flush=True)


def retrieval(bank, query, spec):
    """Use the same nonnegative neighbor weights for all three supervised outcomes."""
    k, identity_cost = spec
    b = bank[FIELDS].to_numpy()
    q = query[FIELDS].to_numpy()
    targets = bank[joint.ref.LABELS].to_numpy(dtype=int)
    label = np.column_stack([np.eye(19)[targets[:,0]],np.eye(10)[targets[:,1]],targets[:,2]])
    # Hamming distances preserve categorical semantics. Nearby court zones get partial credit.
    weights = np.array([1.5,.7,1.,1.2,.7,.3,.5,identity_cost,identity_cost/2])
    counts = [np.bincount(targets[:,i],minlength=n).astype(float)+1 for i,n in enumerate((19,10))]
    prior = [v/v.sum() for v in counts]
    smooth = np.r_[prior[0],prior[1],targets[:,2].mean()]
    predictions, support, local_priors = [], [], [[], []]
    for start in range(0,len(q),128):
        qb = q[start:start+128]
        qp = [np.tile(v,(len(qb),1)) for v in prior]
        smooth_batch = np.tile(smooth,(len(qb),1))
        query_matches = query.match.to_numpy()[start:start+len(qb)]
        for match in np.unique(query_matches):
            same = bank.match.to_numpy()==match
            if not same.any():
                continue
            rows = query_matches==match
            for task,n in enumerate((19,10)):
                counts = np.bincount(targets[~same,task],minlength=n).astype(float)+1
                qp[task][rows] = counts/counts.sum()
            smooth_batch[rows] = np.column_stack([qp[0][rows],qp[1][rows],
                                                  np.full(rows.sum(),targets[~same,2].mean())])
        distance = np.zeros((len(qb),len(bank)))
        for col,weight in enumerate(weights):
            distance += weight*(qb[:,None,col]!=b[None,:,col])
        qpoint,bpoint = qb[:,None,2], b[None,:,2]
        inplay = (qpoint>0)&(bpoint>0)
        spatial = (np.abs((qpoint-1)%3-(bpoint-1)%3)+np.abs((qpoint-1)//3-(bpoint-1)//3))/4
        distance -= .5*((qpoint!=bpoint)&inplay)
        distance += .5*spatial*inplay
        # A match never contributes to its own query, including possible future training queries.
        distance[query.match.to_numpy()[start:start+len(qb),None]==bank.match.to_numpy()[None]] = np.inf
        assert np.isfinite(distance).sum(1).min()>=k
        neighbor = np.argpartition(distance,k-1,axis=1)[:,:k]
        dist = np.take_along_axis(distance,neighbor,axis=1)
        kernel = np.exp(-dist)
        mass = kernel.sum(1)
        p = (np.einsum("bk,bkc->bc",kernel,label[neighbor])+8*smooth_batch)/(mass[:,None]+8)
        predictions.append(p)
        support.append(mass)
        for dest,values in zip(local_priors,qp):
            dest.append(values)
    p = np.concatenate(predictions)
    output = [p[:,:19],p[:,19:29],p[:,29]]
    for i in range(2):
        output[i] /= np.sqrt(np.concatenate(local_priors[i]))
        output[i] /= output[i].sum(1,keepdims=True)
    assert all(np.isfinite(v).all() and (v>=0).all() for v in output)
    return output, np.concatenate(support)


def serve_frame(raw, training):
    first = raw.sort_values(["rally_uid","strikeNumber"]).groupby("rally_uid",sort=True).head(1)
    assert first.strikeNumber.eq(1).all()
    result = first.drop(columns=["serverGetPoint"],errors="ignore").set_index("rally_uid")
    if training:
        target = raw.loc[raw.strikeNumber==2].set_index("rally_uid")
        assert result.index.equals(target.sort_index().index)
        result[joint.ref.LABELS] = target[["actionId","pointId","serverGetPoint"]].rename(
            columns=dict(zip(["actionId","pointId","serverGetPoint"],joint.ref.LABELS)))
    return result


def align(meta,frame):
    index = pd.MultiIndex.from_frame(meta[["rally_uid","target_strikeNumber"]])
    positions = index.get_indexer(pd.MultiIndex.from_frame(frame[["rally_uid","target_strikeNumber"]]))
    assert positions.min()>=0
    return torch.tensor(positions)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    rawpath = joint.ref.first.DATA/"train.csv"
    manifest = {"train_sha256":hashlib.sha256(rawpath.read_bytes()).hexdigest(),
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "joint_code_sha256":hashlib.sha256((ROOT/"run_clean_joint.py").read_bytes()).hexdigest(),
                "specs":SPECS,"fractions":FRACTIONS,"smoothing_mass":8,
                "policy":"official train only; serve-only retrieval; same match excluded from neighbors"}
    audit = joint.read(joint.OUT/"verification.json")
    assert manifest["train_sha256"]==audit["official_train_sha256"]
    assert manifest["joint_code_sha256"]==audit["training_code_sha256"]
    save("manifest.json",manifest)
    raw = pd.read_csv(rawpath)
    bank = serve_frame(raw,True)
    x,meta,y,w = joint.encode(raw,True)
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    z = np.load(joint.R2/"selected_oof.npz")
    n = np.load(joint.OUT/"oof.npz")
    assert np.array_equal(z["row_index"],valid.index) and np.array_equal(n["row_index"],valid.index)
    baseline = joint.combine([z[k] for k in NAMES],[n[k] for k in NAMES])
    foldmap = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    folds = valid.rally_uid.map(foldmap).to_numpy()
    sourcefold = bank.index.map(foldmap).fillna(-1).to_numpy()
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    base_decisions = [np.zeros(len(valid),int) for _ in range(2)]
    retrieved = [[v.copy() for v in baseline] for _ in SPECS]
    support = np.zeros((len(SPECS),len(valid)))
    for f in range(5):
        mask = folds==f
        for dest,pred in zip(base_decisions,joint.decisions([v[mask] for v in baseline],rules[str(f)])):
            dest[mask] = pred
        wanted = mask & valid.prefix_len.eq(1).to_numpy()
        query = bank.loc[valid.loc[wanted,"rally_uid"]]
        train = bank.loc[(sourcefold>=0)&(sourcefold!=f)]
        assert set(train.match).isdisjoint(query.match)
        assert np.array_equal(query[joint.ref.LABELS],valid.loc[wanted,joint.ref.LABELS])
        for j,spec in enumerate(SPECS):
            pred,mass = retrieval(train,query,spec)
            support[j,wanted] = mass
            for dest,prob in zip(retrieved[j],pred):
                dest[wanted] = prob
        log(f"Serve retrieval fold {f+1}/5 complete")
    baseline_score = joint.ref.seed_scores(valid,baseline,base_decisions)
    assert abs(baseline_score["mean"]["overall"]-joint.read(joint.OUT/"scores.json")["development"]["blend"]["mean"]["overall"])<1e-10
    report = {"baseline":baseline_score}
    options = []
    for j,spec in enumerate(SPECS):
        for fraction in FRACTIONS[1:]:
            name = f"k{spec[0]}_id{spec[1]}_blend{fraction}"
            probs = [(1-fraction)*b+fraction*p for b,p in zip(baseline,retrieved[j])]
            decisions = [np.zeros(len(valid),int) for _ in range(2)]
            for f in range(5):
                mask = folds==f
                for dest,pred in zip(decisions,joint.decisions([v[mask] for v in probs],rules[str(f)])):
                    dest[mask] = pred
            report[name] = joint.ref.seed_scores(valid,probs,decisions)
            options.append((name,j,fraction))
    choices = []
    for key in KEYS:
        name = max(report,key=lambda n:report[n]["mean"][key])
        choices.append(None if name=="baseline" else next((j,f) for n,j,f in options if n==name))
    selected = [baseline[t].copy() if c is None else (1-c[1])*baseline[t]+c[1]*retrieved[c[0]][t]
                for t,c in enumerate(choices)]
    longer = valid.prefix_len.ne(1).to_numpy()
    for dest,source in zip(selected,baseline):
        dest[longer] = source[longer]
    pred = [np.zeros(len(valid),int) for _ in range(2)]
    for f in range(5):
        mask = folds==f
        for dest,value in zip(pred,joint.decisions([v[mask] for v in selected],rules[str(f)])):
            dest[mask] = value
    report["selected"] = joint.ref.seed_scores(valid,selected,pred)
    save("selection.json",{"task_choices":dict(zip(NAMES,choices)),
                         "note":"selected on development folds; selection optimism remains"})
    save("scores.json",{"development":report})
    np.savez_compressed(OUT/"selected_oof.npz",row_index=valid.index,**dict(zip(NAMES,selected)),
                        action_prediction=pred[0],point_prediction=pred[1],neighbor_mass=support)
    log(f"Development choices {choices}; {report['selected']['mean']}")
    # Lock all choices before computing historical monitoring results.
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    enriched = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet").merge(
        pd.read_parquet(joint.R2/"extra_features.parquet"),on=["rally_uid","target_strikeNumber"],validate="one_to_one").iloc[hold.row_index]
    assert np.array_equal(enriched.rally_uid,hold.rally_uid)
    base_h = [joint.previous_model_predictions(enriched,"monitor",t) for t in range(3)]
    dev_ids = joint.ids(meta.rally_uid.map(foldmap).notna().to_numpy())
    model = joint.fit(x,y,w,dev_ids,"retrieval_monitor")
    net_h = joint.predict(model,x,align(meta,hold))
    monitor = joint.combine(base_h,net_h)
    deployrules = joint.read(joint.R2/"deployment_rules.json")
    baseline_h = joint.ref.evaluate(hold,monitor,joint.decisions(monitor,deployrules))
    assert abs(baseline_h["overall"]-joint.read(joint.OUT/"scores.json")["monitor"]["blend"]["overall"])<1e-8
    def apply(base,target,train):
        out = [p.copy() for p in base]
        mask = target.prefix_len.eq(1).to_numpy()
        query = target.loc[mask].set_index("rally_uid")
        cache = {}
        for t,c in enumerate(choices):
            if c is None:
                continue
            j,fraction = c
            if j not in cache:
                cache[j] = retrieval(train,query,SPECS[j])[0]
            out[t][mask] = (1-fraction)*out[t][mask]+fraction*cache[j][t]
        return out
    hm = bank.loc[hold.rally_uid].reset_index()
    hm["prefix_len"] = hold.prefix_len.to_numpy()
    updated = apply(monitor,hm,bank.loc[sourcefold>=0])
    mon = joint.ref.evaluate(hold,updated,joint.decisions(updated,deployrules))
    save("scores.json",{"development":report,"historical_monitor_baseline":baseline_h,"historical_monitor_selected":mon})
    log(f"Historical monitor {mon}")
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    xt,mt = joint.encode(test,False)
    checkpoint = torch.load(joint.OUT/"final.pt",map_location="cpu",weights_only=True)
    model = joint.JointStroke(checkpoint["model"]["seen"])
    model.load_state_dict(checkpoint["model"])
    net = joint.predict((model.eval(),checkpoint["priors"]),xt,torch.arange(len(mt)))
    bt = np.load(joint.R2/"test_predictions.npz")
    assert np.array_equal(mt.rally_uid,bt["rally_uid"])
    base = joint.combine([bt[k] for k in NAMES],net)
    target = serve_frame(test,False).loc[mt.rally_uid].reset_index()
    target["prefix_len"] = test.groupby("rally_uid").size().reindex(mt.rally_uid).to_numpy()
    probs = apply(base,target,bank)
    a,p = joint.decisions(probs,deployrules)
    submission = pd.DataFrame({"rally_uid":mt.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    submission = submission.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(submission)==1845 and submission.rally_uid.is_unique and not submission.isna().any().any()
    assert submission.actionId.between(0,18).all() and submission.pointId.between(0,9).all() and submission.serverGetPoint.between(0,1).all()
    for arr in probs[:2]:
        assert np.isfinite(arr).all() and (arr>=0).all() and np.allclose(arr.sum(1),1,atol=1e-5)
    submission.to_csv(OUT/"submission_retrieval.csv",index=False,lineterminator="\n")
    np.savez_compressed(OUT/"test_predictions.npz",rally_uid=mt.rally_uid,**dict(zip(NAMES,probs)))
    save("verification.json",{"audit":"PASS","rows":len(submission),"raw_sha256":manifest["train_sha256"],
                             "code_sha256":manifest["script_sha256"],"baseline_reproduced":True,
                             "bank_rallies":len(bank),"bank_query_match_disjoint":True})
    log("Saved and verified full-training retrieval submission")


if __name__=="__main__":
    main()
