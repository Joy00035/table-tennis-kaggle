"""DQL-inspired point-to-action stacking with nested match-held-out point forecasts."""
import hashlib
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import run_clean_round2 as ref
import run_clean_sequence as seq
import run_clean_joint as joint

ROOT = joint.ROOT
OUT = ROOT/"clean_pointback"
FRACTIONS = [0.,.15,.3,.5]
SOURCE = "https://github.com/DQL-3264/AICUP-2026/blob/main/action_point_final/train_action_pointback.py"


def save(name,value):
    ref.first.write_json(OUT/name,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def inputs(frame):
    return ref.first.inputs(frame.drop(columns=["seed_11","seed_22","seed_33"],errors="ignore"))


def features(frame,point=None):
    x = inputs(frame)
    if point is None:
        return x
    for i in range(10):
        x[f"point_forecast_{i}"] = point[:,i]
    x["point_forecast_entropy"] = -(point*np.log(point.clip(1e-12))).sum(1)
    return x


def fit(frame,task,tag,point=None):
    path = OUT/f"{tag}.joblib"
    if path.exists():
        return joblib.load(path)
    x = features(frame,point)
    w = ref.weights(frame)
    y = frame[ref.LABELS[task]].to_numpy()
    n = (19,10)[task]
    counts = np.bincount(y,weights=w,minlength=n)
    cw = {int(c):float(np.sqrt(w.sum()/(n*counts[c]))) for c in np.unique(y)}
    model = lgb.LGBMClassifier(n_estimators=480 if task==0 else 240,learning_rate=.035,num_leaves=31,
        min_child_samples=30,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,
        random_state=20261119,verbosity=-1,deterministic=True,force_col_wise=True,class_weight=cw)
    model.fit(x,y,sample_weight=w)
    joblib.dump(model,path,compress=3)
    return model


def predict(model,frame,size,point=None):
    p = np.zeros((len(frame),size))
    p[:,model.classes_.astype(int)] = model.predict_proba(features(frame,point))
    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
    return p


def stacked(train,target,tag,outer_point):
    cache = OUT/f"{tag}_inner_point.npz"
    if cache.exists():
        z = np.load(cache)
        assert np.array_equal(z["index"],train.index)
        oof = z["point"]
    else:
        oof = np.zeros((len(train),10))
        for i,(tr,va) in enumerate(GroupKFold(3).split(train,groups=train.match)):
            assert set(train.iloc[tr].match).isdisjoint(train.iloc[va].match)
            model = fit(train.iloc[tr],1,f"{tag}_inner{i}")
            oof[va] = predict(model,train.iloc[va],10)
            log(f"{tag}: inner point fold {i+1}/3")
        np.savez_compressed(cache,index=train.index,point=oof)
    assert np.allclose(oof.sum(1),1)
    point = ref.predict(outer_point,target,1,"enriched_lgb")
    model = fit(train,0,f"{tag}_pointback",oof)
    new = predict(model,target,19,point)
    control = predict(fit(train,0,f"{tag}_control"),target,19)
    return new,control


def make_test(test):
    rows = []
    for uid,g in test.groupby("rally_uid",sort=False):
        g = g.sort_values("strikeNumber")
        rows.append({**ref.first.add_prefix_features(g,int(g.strikeNumber.max())+1),
                     **ref.displacement_features(g),**ref.ngram_features(g)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rawpath = ref.first.DATA/"train.csv"
    manifest = {"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_sha256":hashlib.sha256(rawpath.read_bytes()).hexdigest(),"source":SOURCE,
        "inner_folds":3,"action_trees":480,"point_trees":240,"fractions":FRACTIONS,
        "sequence_code_sha256":hashlib.sha256((ROOT/"run_clean_sequence.py").read_bytes()).hexdigest(),
        "policy":"official train only; point estimates for training rows exclude their whole match"}
    assert manifest["train_sha256"]==joint.read(joint.R2/"manifest.json")["train_sha256"]
    if (OUT/"manifest.json").exists():
        assert joint.read(OUT/"manifest.json")==manifest,"Changed run configuration"
    save("manifest.json",manifest)
    extra = pd.read_parquet(joint.R2/"extra_features.parquet")
    frame = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    frame["row_index"] = frame.index
    frame = frame.merge(extra,on=["rally_uid","target_strikeNumber"],validate="one_to_one").set_index("row_index").sort_index()
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    foldmap = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    dev = frame.loc[frame.rally_uid.isin(foldmap.index)]
    z = np.load(ROOT/"clean_sequence/selected_oof.npz")
    assert np.array_equal(z["row_index"],valid.index)
    baseline = [z[k] for k in joint.ref.NAMES]
    predictions = {k:np.zeros((len(valid),19)) for k in ("pointback","control")}
    for f in range(5):
        train = dev.loc[dev.rally_uid.map(foldmap)!=f]
        mask = valid.rally_uid.map(foldmap).eq(f).to_numpy()
        target = frame.loc[valid.index[mask]]
        assert set(train.match).isdisjoint(target.match)
        outer_point = joblib.load(joint.R2/f"models/outer{f}_enriched_lgb_1.joblib")
        pointback,control = stacked(train,target,f"outer{f}",outer_point)
        predictions["pointback"][mask] = pointback
        predictions["control"][mask] = control
        log(f"Outer pointback fold {f+1}/5 complete")
    report = {"baseline":ref.seed_scores(valid,baseline,[z["action_prediction"],z["point_prediction"]])}
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    options = []
    for variant in predictions:
        for fraction in FRACTIONS[1:]:
            name = f"{variant}_{fraction}"
            p = (1-fraction)*baseline[0]+fraction*predictions[variant]
            d = np.zeros(len(valid),int)
            for f in range(5):
                mask = valid.rally_uid.map(foldmap).eq(f).to_numpy()
                d[mask] = ref.decision(p[mask],rules[str(f)][0])
            report[name] = ref.seed_scores(valid,[p,*baseline[1:]],[d,z["point_prediction"]])
            options.append((name,variant,fraction,p,d))
    winner = max(report,key=lambda k:report[k]["mean"]["action_f1_19"])
    if winner=="baseline":
        variant,fraction,p,d = None,0.,baseline[0],z["action_prediction"]
    else:
        _,variant,fraction,p,d = next(v for v in options if v[0]==winner)
    report["selected"] = report[winner]
    save("selection.json",{"winner":winner,"variant":variant,"fraction":fraction})
    save("scores.json",{"development":report})
    np.savez_compressed(OUT/"selected_oof.npz",row_index=valid.index,action=p,point=baseline[1],server=baseline[2],
                        action_prediction=d,point_prediction=z["point_prediction"])
    for name,p in predictions.items():
        np.savez_compressed(OUT/f"{name}_oof.npz",row_index=valid.index,action=p)
    log(f"Selected {winner}: {report[winner]['mean']}")
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    target = frame.loc[hold.row_index]
    base_h = np.load(ROOT/"clean_sequence/monitor_predictions.npz")
    hp = [base_h[k] for k in ref.NAMES]
    deploy = joint.read(joint.R2/"deployment_rules.json")
    control_score = ref.evaluate(hold,hp,joint.decisions(hp,deploy))
    assert abs(control_score["overall"]-joint.read(ROOT/"clean_sequence/scores.json")["historical_monitor_selected"]["overall"])<1e-8
    if variant:
        outer_point = joblib.load(joint.R2/"models/monitor_enriched_lgb_1.joblib")
        new,ctrl = stacked(dev,target,"monitor",outer_point)
        hp[0] = (1-fraction)*hp[0]+fraction*({"pointback":new,"control":ctrl}[variant])
    monitor = ref.evaluate(hold,hp,joint.decisions(hp,deploy))
    save("scores.json",{"development":report,"historical_monitor_baseline":control_score,"historical_monitor_selected":monitor})
    log(f"Monitor {monitor}")
    test = pd.read_csv(ref.first.DATA/"test_new.csv")
    target = make_test(test)
    bt = np.load(ROOT/"clean_sequence/test_predictions.npz")
    aligned = target.set_index("rally_uid").loc[bt["rally_uid"]].reset_index()
    tp = [bt[k] for k in ref.NAMES]
    if variant:
        outer_point = joblib.load(joint.R2/"models/final_enriched_lgb_1.joblib")
        new,ctrl = stacked(frame,aligned,"final",outer_point)
        tp[0] = (1-fraction)*tp[0]+fraction*({"pointback":new,"control":ctrl}[variant])
    a,p = joint.decisions(tp,deploy)
    out = pd.DataFrame({"rally_uid":aligned.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":tp[2]})
    out = out.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
    assert out.actionId.between(0,18).all() and out.pointId.between(0,9).all() and out.serverGetPoint.between(0,1).all()
    out.to_csv(OUT/"submission_pointback.csv",index=False,lineterminator="\n")
    np.savez_compressed(OUT/"test_predictions.npz",rally_uid=aligned.rally_uid,**dict(zip(ref.NAMES,tp)))
    save("verification.json",{"audit":"PASS","rows":len(out),"train_sha256":manifest["train_sha256"],
         "script_sha256":manifest["script_sha256"],"baseline_reproduced":True,"nested_point_folds":3})
    log("Pointback candidate saved and verified")


if __name__=="__main__":
    main()
