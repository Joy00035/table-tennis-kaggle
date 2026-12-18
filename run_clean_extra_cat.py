"""Train categorical CatBoost on the same audited augmentation as extra_second."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GroupKFold

import run_clean_recipe as recipe

ROOT = recipe.ROOT
OUT = ROOT/"clean_extra_cat"
ITERATIONS = 600
SHARES = [0.,.25,.5,1.]


def save(name,value):
    recipe.ref.first.write_json(OUT/name,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def categorical_columns(names):
    return [c for c in names if ("Player" in c or c in ("sex","phase","phase_last_action","phase_last_point")
        or c.startswith(("obs","last")) and c.endswith(("Id","point","spin","strength")))]


def features(frame,names,categories):
    x = frame[names].copy()
    assert not x.isna().any().any()
    for column in categories:
        x[column] = x[column].astype(np.int64).astype(str)
    return x


def fit(x,y,categories,task,tag):
    path = OUT/f"{tag}_{task}.cbm"
    if path.exists():
        model = CatBoostClassifier()
        model.load_model(path)
        return model
    n = (19,10)[task]
    counts = np.bincount(y,minlength=n)
    cw = np.zeros(n)
    present = np.flatnonzero(counts)
    cw[present] = np.sqrt(len(y)/(n*counts[present]))
    weight = cw[y]
    model = CatBoostClassifier(iterations=ITERATIONS,depth=6,learning_rate=.05,loss_function="MultiClass",
        l2_leaf_reg=6,random_seed=2026+task*1000+(int(tag[4:]) if tag.startswith("fold") else 0),
        thread_count=6,allow_writing_files=False,one_hot_max_size=255,max_ctr_complexity=1,
        leaf_estimation_iterations=1,verbose=100)
    model.fit(Pool(x,label=y,weight=weight,cat_features=categories))
    temporary = path.with_suffix(".tmp")
    model.save_model(str(temporary),format="cbm")
    temporary.replace(path)
    return model


def predict(model,x,n,categories):
    p = np.zeros((len(x),n))
    p[:,np.asarray(model.classes_,dtype=int)] = model.predict_proba(Pool(x,cat_features=categories))
    return recipe.norm(p)


def model_stage():
    OUT.mkdir(exist_ok=True)
    audit = recipe.joint.read(ROOT/"clean_recipe/source_audit.json")
    for relative,checksum in audit["input_hashes"].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==checksum
    names = recipe.joint.read(ROOT/"clean_recipe/second_source_verification.json")["features"]
    categories = categorical_columns(names)
    external_path = ROOT/"clean_recipe/external_features.parquet"
    official_path = ROOT/"samson/artifacts/prefix_train_v2.parquet"
    manifest = {"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "external_features_sha256":hashlib.sha256(external_path.read_bytes()).hexdigest(),
        "official_features_sha256":hashlib.sha256(official_path.read_bytes()).hexdigest(),
        "input_hashes":audit["input_hashes"],"features":names,"categorical":categories,
        "iterations":ITERATIONS,"depth":6,"learning_rate":.05,"one_hot_max_size":255,"max_ctr_complexity":1,
        "leaf_estimation_iterations":1,"l2_leaf_reg":6,"shares":SHARES,"grouping":"match GroupKFold(5)",
        "policy":"same quarantined and namespaced 19409 external pairs; no external winner labels",
        "upstream_warning":"DQL point OOF dependence affects decision-layer diagnostics"}
    if (OUT/"manifest.json").exists():
        assert recipe.joint.read(OUT/"manifest.json")==manifest,"Different cached CatBoost recipe"
    save("manifest.json",manifest)
    v2 = pd.read_parquet(official_path)
    external = pd.read_parquet(external_path)
    assert len(external)==audit["retained_training_pairs"]
    assert not set(external.match-3000000).intersection(audit["quarantined_external_matches"])
    xoff,xext = features(v2,names,categories),features(external,names,categories)
    probabilities = [np.zeros((len(v2),n)) for n in (19,10)]
    actual_fold = np.full(len(v2),-1)
    for fold,(tr,va) in enumerate(GroupKFold(5).split(v2,groups=v2.match)):
        assert set(v2.iloc[tr].match).isdisjoint(v2.iloc[va].match)
        x = pd.concat([xoff.iloc[tr],xext],ignore_index=True)
        for task,n in enumerate((19,10)):
            path = OUT/f"fold{fold}_{task}.npz"
            if path.exists():
                z = np.load(path)
                assert np.array_equal(z["positions"],va)
                probabilities[task][va] = z["probability"]
            else:
                log(f"Training CatBoost fold {fold+1}/5 task {task}, rows={len(x)}, categorical={len(categories)}")
                y = np.r_[v2.iloc[tr][recipe.ref.LABELS[task]],external[recipe.ref.LABELS[task]]].astype(int)
                model = fit(x,y,categories,task,f"fold{fold}")
                p = predict(model,xoff.iloc[va],n,categories)
                probabilities[task][va] = p
                np.savez_compressed(path,positions=va,probability=p)
        actual_fold[va] = fold
        log(f"CatBoost outer fold {fold+1}/5 complete")
    np.savez_compressed(OUT/"extra_cat_oof.npz",rally_uid=v2.rally_uid,target_strikeNumber=v2.target_strikeNumber,
        actual_fold=actual_fold,action=probabilities[0],point=probabilities[1])
    xfull = pd.concat([xoff,xext],ignore_index=True)
    test = pd.read_csv(recipe.ref.first.DATA/"test_new.csv")
    target = recipe.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    xtest = features(target,names,categories)
    test_p = []
    for task,n in enumerate((19,10)):
        log(f"Training full CatBoost task {task}, rows={len(xfull)}")
        y = np.r_[v2[recipe.ref.LABELS[task]],external[recipe.ref.LABELS[task]]].astype(int)
        test_p.append(predict(fit(xfull,y,categories,task,"final"),xtest,n,categories))
    np.savez_compressed(OUT/"extra_cat_test.npz",rally_uid=target.rally_uid,action=test_p[0],point=test_p[1])
    log("CatBoost five-fold and full fitting complete")


def decision_stage():
    v2 = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    z = np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
    frame = v2.iloc[z["v2_index"]].reset_index(drop=True)
    cat = np.load(OUT/"extra_cat_oof.npz")
    assert np.array_equal(cat["rally_uid"],v2.rally_uid) and np.array_equal(cat["target_strikeNumber"],v2.target_strikeNumber)
    vi = z["v2_index"]
    test = pd.read_csv(recipe.ref.first.DATA/"test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = recipe.weights(frame.prefix_len.to_numpy(),dist)
    previous_action = recipe.joint.read(ROOT/"clean_recipe/deployment.json")
    previous_point = recipe.joint.read(ROOT/"clean_recipe/original_point_diagnostic.json")
    old = [[previous_action["nested_folds"][f"0_{fold}"],previous_point["outer_configs"][str(fold)]] for fold in range(2)]
    pred = {str(share):[np.zeros(len(frame),int) for _ in range(2)] for share in SHARES}
    rules,byfold = {},{}
    for fold,(tr,va) in enumerate(GroupKFold(2).split(frame,groups=frame.match)):
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
        for task,n in enumerate((15,10)):
            y = frame[recipe.ref.LABELS[task]].to_numpy()
            cat_p = recipe.norm(cat[["action","point"][task]][vi,:n])
            for share in SHARES:
                extra = recipe.norm((1-share)*z[f"e_{task}"]+share*cat_p)
                matrices = [z[f"d_{task}"],extra,z[f"s_{task}"]]
                if share==0:
                    config = old[fold][task]
                else:
                    config = recipe.fit_grid([p[tr] for p in matrices],y[tr],
                                             recipe.weights(frame.iloc[tr].prefix_len.to_numpy(),dist))
                rules[f"{share}_{task}_{fold}"] = config
                p = recipe.finish_block([a[va] for a in matrices],config,z[f"dl_{task}"][va],z[f"ml_{task}"][va],
                    z[f"sam_{task}"][va],z[f"sam_pred_{task}"][va],task,"hard")
                pred[str(share)][task][va] = p.argmax(1)
            byfold[f"{task}_{fold}"] = {str(s):recipe.wf1(y[va],p[task][va],
                recipe.weights(frame.iloc[va].prefix_len.to_numpy(),dist),n) for s,p in ((s,pred[str(s)]) for s in SHARES)}
            log(f"Decision-layer comparison task {task} fold {fold+1}/2 complete")
    scores = {share:{"action_wf1_15":recipe.wf1(frame.y_actionId.to_numpy(),p[0],w,15),
                    "point_wf1":recipe.wf1(frame.y_pointId.to_numpy(),p[1],w,10)} for share,p in pred.items()}
    expected = recipe.joint.read(ROOT/"clean_recipe_postcal/scores.json")["mean"]["uploaded"]
    assert all(abs(scores["0.0"][key]-value)<1e-12 for key,value in expected.items())
    choice = [max(pred,key=lambda s:scores[s][key]) for key in ("action_wf1_15","point_wf1")]
    save("scores.json",{"nested":scores,"by_fold":byfold,"task_choice":choice})
    save("outer_rules.json",rules)
    np.savez_compressed(OUT/"nested_predictions.npz",v2_index=vi,
        **{f"share_{s}_{t}":p[t] for s,p in pred.items() for t in range(2)})
    log(f"CatBoost diagnostic choice={choice}, scores={scores}")
    tz = np.load(ROOT/"clean_recipe_postcal/test_components.npz")
    ct = np.load(OUT/"extra_cat_test.npz")
    assert np.array_equal(tz["rally_uid"],ct["rally_uid"])
    baseline = pd.read_csv(ROOT/"clean_recipe/submission_dqlpoint_keepwin.csv")
    out = baseline.set_index("rally_uid").loc[tz["rally_uid"]].copy()
    deployment = {}
    for task,share_text in enumerate(choice):
        share = float(share_text)
        if share==0:
            continue
        n = (15,10)[task]
        cp = recipe.norm(cat[["action","point"][task]][vi,:n])
        extra = recipe.norm((1-share)*z[f"e_{task}"]+share*cp)
        config = recipe.fit_grid([z[f"d_{task}"],extra,z[f"s_{task}"]],frame[recipe.ref.LABELS[task]].to_numpy(),w)
        deployment[str(task)] = {"cat_share":share,"core":config}
        ep = recipe.norm((1-share)*tz[f"e_{task}"]+share*recipe.norm(ct[["action","point"][task]][:,:n]))
        p = recipe.finish_block([tz[f"d_{task}"],ep,tz[f"s_{task}"]],config,
            tz[f"dl_{task}"],tz[f"ml_{task}"],tz[f"sam_{task}"],tz[f"sam_pred_{task}"],task,"hard")
        out[["actionId","pointId"][task]] = p.argmax(1)
    save("deployment.json",deployment)
    variants = {}
    if any(float(s)>0 for s in choice):
        result = out.loc[test.rally_uid.unique()].reset_index()
        pd.testing.assert_series_equal(result.serverGetPoint,baseline.serverGetPoint)
        assert len(result)==1845 and result.rally_uid.is_unique and not result.isna().any().any()
        assert result.actionId.between(0,14).all() and result.pointId.between(0,9).all()
        result.to_csv(OUT/"submission_extra_cat_selected.csv",index=False,lineterminator="\n")
        variants["selected"] = {k:int(result[k].ne(baseline[k]).sum()) for k in ("actionId","pointId")}
        if float(choice[0])>0 and float(choice[1])>0:
            point = baseline.copy()
            point.pointId = result.pointId
            point.to_csv(OUT/"submission_extra_cat_point.csv",index=False,lineterminator="\n")
            variants["point"] = {"actionId":0,"pointId":variants["selected"]["pointId"]}
    save("verification.json",{"audit":"TRAINING_COMPLETE","rows":1845,"baseline_diagnostic_reproduced":True,
        "candidate_changes":variants,"winner_identical":True,"task_choice":choice,
        "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "warning":"decision-layer diagnostics; original DQL point upstream OOF dependence remains"})
    log(f"CatBoost candidates complete, changes={variants}")


if __name__=="__main__":
    model_stage()
    decision_stage()
