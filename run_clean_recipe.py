"""Test the requested weighted OOF recipe using source-audited components."""
import hashlib
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import run_clean_round2 as ref
import run_clean_joint as joint
import run_clean_sequence as seq
from scripts.make_lgbm_submission import build_test_dataset

ROOT = joint.ROOT
OUT = ROOT/"clean_recipe"
BETAS = [0.,.25,.5,.75,1.,1.25]
THRESHOLDS = np.round(np.arange(-.30,.301,.02),2)


def save(name,value):
    ref.first.write_json(OUT/name,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def norm(p):
    p = np.asarray(p,dtype=float)
    assert np.isfinite(p).all() and (p>=-1e-8).all()
    p = np.maximum(p,0)
    assert (p.sum(1)>0).all()
    return p/p.sum(1,keepdims=True)


def weights(length,dist):
    count = pd.Series(length).value_counts(normalize=True)
    out = pd.Series(length).map(dist).fillna(0).to_numpy()/pd.Series(length).map(count).to_numpy()
    return out/out.sum()


def wf1(y,pred,w,n):
    y = np.where(y<n,y,n)
    cm = np.bincount(y*n+pred,weights=w,minlength=(n+1)*n).reshape(n+1,n)
    tp = np.diag(cm[:n])
    denominator = cm[:n].sum(1)+cm.sum(0)
    return float(np.divide(2*tp,denominator,out=np.zeros(n),where=denominator>0).mean())


def tune_rule(p,y,w):
    n = p.shape[1]
    prior = np.bincount(y,minlength=n)[:n].astype(float)
    prior = np.where(prior>0,prior/max(prior.sum(),1),1e-6)
    best_score,best_rule = -1,None
    for beta in BETAS:
        q = norm(p/prior[None]**beta)
        threshold = np.zeros(n)
        value = wf1(y,q.argmax(1),w,n)
        for _ in range(2):
            changed = False
            for c in range(n):
                others = q-threshold
                others[:,c] = -np.inf
                other = others.argmax(1)
                maximum = others[np.arange(len(q)),other]
                best_t,local = threshold[c],value
                for t in THRESHOLDS:
                    score = q[:,c]-t
                    choose = (score>maximum)|((score==maximum)&(c<other))
                    pred = np.where(choose,c,other)
                    score = wf1(y,pred,w,n)
                    if score>local+1e-10:
                        best_t,local = float(t),score
                changed |= best_t!=threshold[c]
                threshold[c],value = best_t,local
            if not changed:
                break
        if value>best_score:
            best_score = value
            best_rule = {"prior":prior.tolist(),"beta":beta,"thresholds":threshold.tolist()}
    return best_rule


def correct(p,rule):
    return norm(p/np.asarray(rule["prior"])[None]**rule["beta"])


def decide(p,rule):
    return (correct(p,rule)-np.asarray(rule["thresholds"])).argmax(1)


def fit_grid(matrices,y,w):
    best_score,choice = -1,None
    for d in range(21):
        for e in range(21-d):
            coefficient = np.array([d,e,20-d-e])/20
            p = sum(c*m for c,m in zip(coefficient,matrices))
            value = wf1(y,p.argmax(1),w,p.shape[1])
            if value>best_score+1e-12:
                best_score,choice = value,coefficient
    p = sum(c*m for c,m in zip(choice,matrices))
    return {"weights":choice.tolist(),"rule":tune_rule(p,y,w),"raw_training_wf1":best_score}


def mixture(matrices,config):
    return norm(sum(c*m for c,m in zip(config["weights"],matrices)))


def extra_fit(x,y,task,tag):
    path = OUT/f"{tag}_{task}.joblib"
    if path.exists():
        return joblib.load(path)
    n = [19,10][task]
    count = np.bincount(y,minlength=n)
    cw = {int(c):float(np.sqrt(len(y)/(n*count[c]))) for c in np.unique(y)}
    model = lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=30,
        subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,class_weight=cw,
        n_jobs=6,verbosity=-1,random_state=2026+1000*task+(int(tag[4:]) if tag.startswith("fold") else 0),
        deterministic=True,force_col_wise=True)
    model.fit(x,y)
    temporary = path.with_suffix(".tmp")
    joblib.dump(model,temporary,compress=3)
    temporary.replace(path)
    return model


def aligned(model,x,n):
    p = np.zeros((len(x),n))
    p[:,model.classes_.astype(int)] = model.predict_proba(x)
    return norm(p)


def onehot(label,n,epsilon=0):
    p = np.full((len(label),n),epsilon/n)
    p[np.arange(len(label)),label] += 1-epsilon
    return p


def finish_block(matrices,config,dl,ml,sam,sam_pred,task,mode):
    p = mixture(matrices,config)
    if mode=="hard":
        p = onehot(decide(p,config["rule"]),p.shape[1])
        sam = onehot(sam_pred,p.shape[1],.10)
    else:
        p = correct(p,config["rule"])
    coefficients = [.50,.12,.08,.30] if task==0 else [.35,.20,.10,.35]
    return norm(sum(c*a for c,a in zip(coefficients,[p,dl,ml,sam])))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    audit = joint.read(OUT/"source_audit.json")
    manifest = {"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_hashes":audit["input_hashes"],"preparation_code_sha256":audit["preparation_code_sha256"],
        "policy":"No old test winners; no contaminated extra matches; independent external player namespace",
        "source_adaptation":{"action_d":"DQL baseline OOF and matching test_prob_mean",
            "point_d":"0.35 clean GRU + 0.20 clean HGT-lite + 0.45 clean FM",
            "fixed_dl":"clean LSTM/RelGAT","fixed_ml":"clean CatBoost","fixed_samson":"clean FT-token ensemble"}}
    if (OUT/"manifest.json").exists():
        assert joint.read(OUT/"manifest.json")==manifest,"Different cached recipe"
    save("manifest.json",manifest)
    test = pd.read_csv(ref.first.DATA/"test_new.csv")
    test_features = build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    v2 = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    fresh = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    names = [c for c in ref.first.inputs(v2) if c in test_features]
    assert len(names)==193 and not any(c.startswith(("te_","plr_")) for c in names)
    source_index = pd.MultiIndex.from_frame(fresh[["rally_uid","target_strikeNumber"]])
    positions = source_index.get_indexer(pd.MultiIndex.from_frame(v2[["rally_uid","target_strikeNumber"]]))
    assert positions.min()>=0 and np.array_equal(v2[ref.LABELS],fresh.iloc[positions][ref.LABELS])
    assert np.allclose(v2[names],fresh.iloc[positions][names],equal_nan=True)
    second = np.load(ROOT/"second_model_oof.npz")
    assert np.array_equal(second["rally_uid"],v2.rally_uid) and np.array_equal(second["target_strikeNumber"],v2.target_strikeNumber)
    folds = np.full(len(v2),-1)
    splits = list(GroupKFold(5).split(v2,groups=v2.match))
    for f,(_,va) in enumerate(splits):
        folds[va] = f
    save("second_source_verification.json",{"features":names,"stateless_features_equal":True,
        "actual_fold_agreement_with_stored_field":float(np.mean(folds==second["fold"])),
        "note":"Stored fold was copied from the feature cache; actual fit split recovered from training code"})
    external = pd.read_parquet(OUT/"external_features.parquet")
    official_x = v2[names].astype(np.float32)
    external_x = external[names].astype(np.float32)
    output = [np.zeros((len(v2),n)) for n in (19,10)]
    for f,(tr,va) in enumerate(splits):
        assert set(v2.iloc[tr].match).isdisjoint(v2.iloc[va].match)
        x = pd.concat([official_x.iloc[tr],external_x],ignore_index=True)
        for task,n in enumerate((19,10)):
            y = np.r_[v2.iloc[tr][ref.LABELS[task]],external[ref.LABELS[task]]].astype(int)
            model = extra_fit(x,y,task,f"fold{f}")
            output[task][va] = aligned(model,official_x.iloc[va],n)
        log(f"Filtered extra_second fold {f+1}/5 complete")
    np.savez_compressed(OUT/"extra_oof.npz",rally_uid=v2.rally_uid,target_strikeNumber=v2.target_strikeNumber,
                        actual_fold=folds,action=output[0],point=output[1])
    full_x = pd.concat([official_x,external_x],ignore_index=True)
    extra_test = []
    for task,n in enumerate((19,10)):
        y = np.r_[v2[ref.LABELS[task]],external[ref.LABELS[task]]].astype(int)
        model = extra_fit(full_x,y,task,"final")
        extra_test.append(aligned(model,test_features[names].astype(np.float32),n))
    np.savez_compressed(OUT/"extra_test.npz",rally_uid=test_features.rally_uid,action=extra_test[0],point=extra_test[1])
    valid = pd.read_parquet(ROOT/"clean_round2/validation_samples.parquet")
    valid_index = pd.MultiIndex.from_frame(valid[["rally_uid","target_strikeNumber"]])
    ni = valid_index.get_indexer(pd.MultiIndex.from_frame(v2[["rally_uid","target_strikeNumber"]]))
    da = pd.read_csv(ROOT/"dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv")
    da = da.loc[da.context_start.eq(0)].drop_duplicates(["rally_uid","prefix_len"])
    dindex = pd.MultiIndex.from_frame(da[["rally_uid","prefix_len"]])
    di = dindex.get_indexer(pd.MultiIndex.from_frame(v2[["rally_uid","prefix_len"]]))
    covered = (ni>=0)&(di>=0)
    frame = v2.loc[covered].reset_index(drop=True)
    np.savez_compressed(OUT/"evaluation_row_map.npz",v2_index=np.flatnonzero(covered),clean_index=ni[covered],dql_index=di[covered])
    ni,di = ni[covered],di[covered]
    source = {name:np.load(ROOT/path) for name,path in {
        "seq":"clean_sequence/sequence_oof.npz","hgt":"clean_method_suite/hgt/raw_oof.npz",
        "fm":"clean_method_suite/fm/raw_oof.npz","dl":"clean_method_suite/dual/raw_oof.npz",
        "ml":"clean_round2/enriched_cat_oof.npz","sam":"clean_fttoken/selected_oof.npz"}.items()}
    assert all(np.array_equal(z["row_index"],valid.index) for z in source.values())
    core = [[norm(da.iloc[di][[f"final_action_action_prob_{c}" for c in range(15)]].to_numpy()),
             norm(output[0][covered,:15]),norm(second["action_probs"][covered,:15])],
            [norm(.35*source["seq"]["point"][ni]+.20*source["hgt"]["point"][ni]+.45*source["fm"]["point"][ni]),
             norm(output[1][covered]),norm(second["point_probs"][covered])]]
    dl = [norm(source["dl"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    ml = [norm(source["ml"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    sam = [norm(source["sam"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    sam_pred = [source["sam"][k+"_prediction"][ni].copy() for k in ("action","point")]
    for t,n in enumerate((15,10)):
        bad = sam_pred[t]>=n
        sam_pred[t][bad] = sam[t][bad].argmax(1)
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = weights(frame.prefix_len.to_numpy(),dist)
    report,deploy,outer_config = {},[],{}
    nested = {mode:[np.zeros(len(frame),int) for _ in range(2)] for mode in ("core","hard","soft")}
    for task,n in enumerate((15,10)):
        y = frame[ref.LABELS[task]].to_numpy()
        for fold,(tr,va) in enumerate(GroupKFold(2).split(frame,groups=frame.match)):
            assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
            config = fit_grid([m[tr] for m in core[task]],y[tr],weights(frame.iloc[tr].prefix_len.to_numpy(),dist))
            outer_config[f"{task}_{fold}"] = config
            matrices = [m[va] for m in core[task]]
            nested["core"][task][va] = decide(mixture(matrices,config),config["rule"])
            for mode in ("hard","soft"):
                p = finish_block(matrices,config,dl[task][va],ml[task][va],sam[task][va],sam_pred[task][va],task,mode)
                nested[mode][task][va] = p.argmax(1)
            log(f"Nested decision task {task} fold {fold+1}/2 complete")
        deploy.append(fit_grid(core[task],y,w))
    for mode,decisions in nested.items():
        report[mode] = {"action_wf1_15":wf1(frame.y_actionId.to_numpy(),decisions[0],w,15),
                        "action_wf1_19":wf1(frame.y_actionId.to_numpy(),decisions[0],w,19),
                        "point_wf1":wf1(frame.y_pointId.to_numpy(),decisions[1],w,10)}
    report["baseline"] = {"action_wf1_15":wf1(frame.y_actionId.to_numpy(),sam_pred[0],w,15),
        "action_wf1_19":wf1(frame.y_actionId.to_numpy(),sam_pred[0],w,19),
        "point_wf1":wf1(frame.y_pointId.to_numpy(),sam_pred[1],w,10)}
    mode = max(("hard","soft"),key=lambda m:report[m]["action_wf1_15"]+report[m]["point_wf1"])
    rank = lambda p:(rankdata(p,method="average")-.5)/len(p)
    rank_server = .35*rank(source["dl"]["server"][ni])+.35*rank(source["ml"]["server"][ni])+.30*rank(source["sam"]["server"][ni])
    report["server"] = {"rank_auc":float(roc_auc_score(frame.y_serverGetPoint,rank_server,sample_weight=w)),
                        "baseline_auc":float(roc_auc_score(frame.y_serverGetPoint,source["sam"]["server"][ni],sample_weight=w))}
    save("scores.json",report)
    save("deployment.json",{"core":deploy,"chosen_fixed_block":mode,"nested_folds":outer_config,
                            "evaluation_rows":len(frame),"original_rows":len(v2)})
    # Test-side D action matches its baseline OOF, avoiding the original baseline/pointback mismatch.
    order = test_features.rally_uid.to_numpy()
    dt = pd.read_csv(ROOT/"dql/outputs/weights_run/reports/action_hidden/test_prob_mean.csv").set_index("rally_uid").loc[order]
    second_test = np.load(ROOT/"second_model_test.npz")
    si = pd.Index(second_test["rally_uid"]).get_indexer(order)
    test_sources = {name:np.load(ROOT/path) for name,path in {
        "hgt":"clean_method_suite/hgt/raw_test.npz","fm":"clean_method_suite/fm/raw_test.npz",
        "dl":"clean_method_suite/dual/raw_test.npz","sam":"clean_fttoken/test_predictions.npz"}.items()}
    for z in test_sources.values():
        assert np.array_equal(z["rally_uid"],order)
    # Recover the raw GRU forecast from the saved checkpoint through its normal entry point.
    rawtest_x,_,rawtest_len,rawtest_meta = seq.dataset(test,False)
    state = torch.load(ROOT/"clean_sequence/final.pt",map_location="cpu",weights_only=True)
    model = seq.SequenceModel(state["seen"]);model.load_state_dict(state)
    target = rawtest_meta.assign(prefix_len=rawtest_len.numpy())
    seq_test = seq.predict(model.eval(),rawtest_x,rawtest_len,rawtest_meta,target)
    assert np.array_equal(rawtest_meta.rally_uid,order)
    enriched = pd.DataFrame([{**ref.first.add_prefix_features(g.sort_values("strikeNumber"),int(g.strikeNumber.max())+1),
        **ref.displacement_features(g.sort_values("strikeNumber")),**ref.ngram_features(g.sort_values("strikeNumber"))}
        for _,g in test.groupby("rally_uid",sort=False)])
    enriched = enriched.set_index("rally_uid").loc[order].reset_index().copy()
    ml_test = []
    for task in range(3):
        path = ROOT/f"clean_round2/models/final_enriched_cat_{task}.joblib"
        if not path.exists():
            path = ROOT/f"clean_method_suite/stacking/final_enriched_cat_{task}.joblib"
        ml_test.append(ref.predict(joblib.load(path),enriched,task,"enriched_cat"))
    core_test = [[norm(dt[[f"final_action_action_prob_{c}" for c in range(15)]].to_numpy()),
                  norm(extra_test[0][:,:15]),norm(second_test["action_probs"][si,:15])],
                 [norm(.35*seq_test[1]+.20*test_sources["hgt"]["point"]+.45*test_sources["fm"]["point"]),
                  norm(extra_test[1]),norm(second_test["point_probs"][si])]]
    predictions = []
    for t,(k,n) in enumerate((("action",15),("point",10))):
        ps = norm(test_sources["sam"][k][:,:n])
        baseline_pred = ps.argmax(1)
        if t==0:
            baseline_pred = pd.read_csv(ROOT/"clean_fttoken/submission_fttoken.csv").set_index("rally_uid").loc[order,"actionId"].to_numpy()
        else:
            baseline_pred = pd.read_csv(ROOT/"clean_fttoken/submission_fttoken.csv").set_index("rally_uid").loc[order,"pointId"].to_numpy()
        p = finish_block(core_test[t],deploy[t],norm(test_sources["dl"][k][:,:n]),
                         norm(ml_test[t][:,:n]),ps,baseline_pred,t,mode)
        predictions.append(p.argmax(1))
    winner = .35*rank(test_sources["dl"]["server"])+.35*rank(ml_test[2])+.30*rank(test_sources["sam"]["server"])
    for suffix,p in (("rank",winner),("keepwin",test_sources["sam"]["server"])):
        out = pd.DataFrame({"rally_uid":order,"actionId":predictions[0],"pointId":predictions[1],"serverGetPoint":p})
        out = out.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
        assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
        assert out.actionId.between(0,14).all() and out.pointId.between(0,9).all() and out.serverGetPoint.between(0,1).all()
        out.to_csv(OUT/f"submission_recipe_{suffix}.csv",index=False,lineterminator="\n")
    np.savez_compressed(OUT/"nested_decisions.npz",v2_index=np.flatnonzero(covered),**{
        f"{m}_{t}":p[t] for m,p in nested.items() for t in range(2)})
    save("verification.json",{"audit":"PASS","rows":1845,"evaluated_rows":len(frame),
        "extra_pairs":len(external),"source_audit":"source_audit.json",
        "matched_baseline_action_test_to_oof":True,"actual_second_fold_recovered":True,
        "source_adaptations":manifest["source_adaptation"],"script_sha256":manifest["script_sha256"]})
    log(f"Finished recipe: {report}; selected fixed block={mode}")


if __name__=="__main__":
    main()
