"""Sequential FM, nested blending, typed graph, dual graph/LSTM and three-level distillation."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import run_clean_joint as joint
import run_clean_fttoken as ft
import run_clean_round2 as ref
from clean_method_models import make_model
from evaluate_clean_joint import paired_interval

ROOT = joint.ROOT
OUT = ROOT/"clean_method_suite"
STAGES = ["fm","stacking","hgt","dual","distill"]
TEACHERS = ["fm","hgt","dual"]
EPOCHS = 16
FRACTIONS = [0.,.15,.3,.5]
BASES = ["enriched_lgb","enriched_cat","enriched_extra"]
SIZES = [19,10,1]


def save(path,value):
    joint.ref.first.write_json(path,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def load_model(kind,tag):
    state = torch.load(OUT/kind/f"{tag}.pt",map_location="cpu",weights_only=True)
    model = make_model(kind,state["seen"])
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def neural_raw(model,x,ids):
    probabilities,features,logits = [],[],[]
    for batch in ids.split(1024):
        raw,h = model(*(v[batch] for v in x))
        probabilities.append(torch.cat([raw[0].softmax(1),raw[1].softmax(1),raw[2].sigmoid()],1).numpy())
        logits.append(torch.cat(raw,1))
        features.append(h)
    p = np.concatenate(probabilities)
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1.00001).all()
    assert np.allclose(p[:,:19].sum(1),1,atol=1e-5) and np.allclose(p[:,19:29].sum(1),1,atol=1e-5)
    return [p[:,:19],p[:,19:29],p[:,29]],torch.cat(logits),torch.cat(features)


def train(kind,tag,x,y,w,ids):
    path = OUT/kind/f"{tag}.pt"
    if path.exists():
        return load_model(kind,tag)
    torch.manual_seed(27123)
    seen = torch.zeros(int(x[1][ids].max())+1,dtype=torch.bool)
    seen[x[1][ids].unique()] = True
    model = make_model(kind,seen)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS,eta_min=.0002)
    weight = w/w[ids].mean()
    factors = []
    for t,n in enumerate((19,10)):
        count = torch.bincount(y[ids,t],weights=weight[ids],minlength=n)
        f = count.clamp_min(.05).rsqrt()
        factors.append(f/((f*count).sum()/count.sum()))
    teacher_logits,teacher_features = None,None
    if kind=="distill":
        # Every teacher checkpoint has exactly the student's training-match scope.
        logits,features = [],[]
        for teacher in TEACHERS:
            _,raw,h = neural_raw(load_model(teacher,tag),x,ids)
            logits.append(raw)
            features.append(F.normalize(h,dim=1))
        teacher_logits = torch.stack(logits,1)
        teacher_features = torch.stack(features,1)
        log(f"distill {tag}: cached three teachers on {len(ids)} training prefixes")
    for epoch in range(EPOCHS):
        model.train()
        total = 0.
        for positions in torch.randperm(len(ids)).split(512):
            batch = ids[positions]
            raw,h = model(*(v[batch] for v in x))
            loss = sum(F.cross_entropy(raw[t],y[batch,t],weight=factors[t],reduction="none") for t in (0,1))
            loss += .6*F.binary_cross_entropy_with_logits(raw[2].flatten(),y[batch,2].float(),reduction="none")
            relation = torch.tensor(0.)
            if kind=="distill":
                tl = teacher_logits[positions]
                targets = [tl[:,:,:19].div(2).softmax(2).mean(1),
                           tl[:,:,19:29].div(2).softmax(2).mean(1),tl[:,:,29].div(2).sigmoid().mean(1)]
                soft = sum(-(p*F.log_softmax(raw[t]/2,1)).sum(1) for t,p in enumerate(targets[:2]))
                soft += .6*F.binary_cross_entropy_with_logits(raw[2].flatten()/2,targets[2],reduction="none")
                projection = torch.stack([F.normalize(layer(h),dim=1) for layer in model.distill_projection],1)
                feature = (projection-teacher_features[positions]).square().mean((1,2))
                loss = loss+.3*4*soft+.5*feature
                sample = min(len(batch),64)
                student = F.normalize(h[:sample],dim=1)
                teachers = teacher_features[positions[:sample]]
                target_relation = torch.einsum("btd,ctd->bc",teachers,teachers)/3
                relation = F.mse_loss(student@student.T,target_relation)*.1
            value = (loss*weight[batch]).mean()+relation
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            total += float(value.detach())*len(batch)
        schedule.step()
        if (epoch+1)%4==0:
            log(f"{kind} {tag}: epoch {epoch+1}/{EPOCHS}, loss {total/len(ids):.4f}")
    torch.save(model.state_dict(),path)
    return model.eval()


def base_predictions(frame,tag,task,train_frame=None):
    frame = frame.drop(columns=["seed_11","seed_22","seed_33"],errors="ignore")
    out = []
    for name in BASES:
        path = joint.R2/f"models/{tag}_{name}_{task}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            # Earlier rounds calibrated two classification heads. Fit the missing binary heads here.
            local = OUT/"stacking"/f"{tag}_{name}_{task}.joblib"
            if local.exists():
                model = joblib.load(local)
            else:
                template = joblib.load(joint.R2/f"models/outer0_{name}_{task}.joblib")
                model = clone(template)
                x = ref.first.inputs(train_frame)
                weights = ref.weights(train_frame)
                if task<2:
                    labels = train_frame[ref.LABELS[task]].to_numpy()
                    counts = np.bincount(labels,weights=weights,minlength=SIZES[task])
                    factors = {int(c):float(np.sqrt(weights.sum()/(SIZES[task]*counts[c]))) for c in np.unique(labels)}
                    if name=="enriched_cat":
                        weights = weights*np.array([factors[int(c)] for c in labels])
                    else:
                        model.set_params(class_weight=factors)
                kwargs = {}
                if name=="enriched_cat":
                    categorical = template.get_cat_feature_indices()
                    for i in categorical:
                        x[x.columns[i]] = x.iloc[:,i].astype(int).astype(str)
                    kwargs["cat_features"] = categorical
                model.fit(x,train_frame[ref.LABELS[task]],sample_weight=weights,**kwargs)
                joblib.dump(model,local,compress=3)
        out.append(ref.predict(model,frame,task,name))
    return out


def meta_inputs(probs,task):
    if task==2:
        return np.column_stack([np.log(p.clip(1e-5,1-1e-5)/(1-p).clip(1e-5)) for p in probs])
    return np.concatenate([np.log(p.clip(1e-5)) for p in probs],1)


def meta_fit(probs,y,task,tag):
    path = OUT/"stacking"/f"{tag}_meta{task}.joblib"
    if path.exists():
        return joblib.load(path)
    count = np.bincount(y,minlength=19 if task==0 else 10 if task==1 else 2)
    cw = {int(c):float(np.sqrt(len(y)/(len(count)*count[c]))) for c in np.unique(y)} if task<2 else None
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,class_weight=cw))
    with threadpool_limits(limits=3):
        model.fit(meta_inputs(probs,task),y)
    if model.named_steps["logisticregression"].n_iter_.max()>=2000:
        raise RuntimeError("Meta learner needs more optimization iterations")
    joblib.dump(model,path)
    return model


def meta_predict(model,probs,task):
    size = SIZES[task] if task<2 else 2
    out = np.zeros((len(probs[0]),size))
    out[:,model.classes_.astype(int)] = model.predict_proba(meta_inputs(probs,task))
    return out[:,1] if task==2 else out


def complete(kind,valid,raw_oof,monitor_raw,test_raw,baseline,baseline_monitor,baseline_test,folds,hold,test_meta,test):
    directory = OUT/kind
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    report,decisions = {},{}
    for fraction in FRACTIONS:
        p = [(1-fraction)*b+fraction*n for b,n in zip(baseline,raw_oof)]
        d = [np.zeros(len(valid),int) for _ in range(2)]
        for fold in range(5):
            mask = folds==fold
            for dest,pred in zip(d,joint.decisions([v[mask] for v in p],rules[str(fold)])):
                dest[mask] = pred
        report[str(fraction)] = ref.seed_scores(valid,p,d)
        decisions[fraction] = d
    reference = joint.read(ROOT/"clean_fttoken/scores.json")
    assert abs(report["0.0"]["mean"]["overall"]-reference["development"]["selected"]["mean"]["overall"])<1e-10
    fraction = [max(FRACTIONS,key=lambda f:report[str(f)]["mean"][k]) for k in ("action_f1_19","point_f1","server_auc")]
    selected = [(1-f)*b+f*n for b,n,f in zip(baseline,raw_oof,fraction)]
    pred = [decisions[f][i] for i,f in enumerate(fraction[:2])]
    report["selected"] = ref.seed_scores(valid,selected,pred)
    deploy = joint.read(joint.R2/"deployment_rules.json")
    monitor = [(1-f)*b+f*n for b,n,f in zip(baseline_monitor,monitor_raw,fraction)]
    monitor_score = ref.evaluate(hold,monitor,joint.decisions(monitor,deploy))
    control = ref.evaluate(hold,baseline_monitor,joint.decisions(baseline_monitor,deploy))
    assert abs(control["overall"]-reference["historical_monitor_selected"]["overall"])<1e-8
    tp = [(1-f)*b+f*n for b,n,f in zip(baseline_test,test_raw,fraction)]
    a,p = joint.decisions(tp,deploy)
    submission = pd.DataFrame({"rally_uid":test_meta.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":tp[2]})
    submission = submission.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(submission)==1845 and submission.rally_uid.is_unique and not submission.isna().any().any()
    assert submission.actionId.between(0,18).all() and submission.pointId.between(0,9).all() and submission.serverGetPoint.between(0,1).all()
    submission.to_csv(directory/f"submission_{kind}.csv",index=False,lineterminator="\n")
    np.savez_compressed(directory/"raw_oof.npz",row_index=valid.index,**dict(zip(ref.NAMES,raw_oof)))
    np.savez_compressed(directory/"selected_oof.npz",row_index=valid.index,**dict(zip(ref.NAMES,selected)),
                        action_prediction=pred[0],point_prediction=pred[1])
    np.savez_compressed(directory/"test_predictions.npz",rally_uid=test_meta.rally_uid,**dict(zip(ref.NAMES,tp)))
    np.savez_compressed(directory/"raw_test.npz",rally_uid=test_meta.rally_uid,**dict(zip(ref.NAMES,test_raw)))
    np.savez_compressed(directory/"monitor_predictions.npz",**dict(zip(ref.NAMES,monitor)))
    save(directory/"selection.json",dict(zip(ref.NAMES,fraction)))
    scores = {"development":report,"historical_monitor_baseline":control,"historical_monitor_selected":monitor_score}
    save(directory/"scores.json",scores)
    save(directory/"verification.json",{"audit":"PASS","rows":len(submission),"baseline_reproduced":True,
        "train_only":True,"schema_and_probabilities":True})
    log(f"FINISHED {kind}: fractions={fraction}; dev={report['selected']['mean']['overall']:.6f}, monitor={monitor_score['overall']:.6f}")
    return scores


def run_stacking(frame,dev,valid,foldmap):
    net = [np.zeros((len(valid),n)) if t<2 else np.zeros(len(valid)) for t,n in enumerate(SIZES)]
    for fold in range(5):
        train = dev.loc[dev.rally_uid.map(foldmap)!=fold]
        tr,ca = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=20261116).split(train,groups=train.match))
        inner = train.iloc[tr]
        cal_matches = train.iloc[ca].match.unique()
        calibration = valid.loc[valid.match.isin(cal_matches)&valid.seed_11]
        mask = valid.rally_uid.map(foldmap).eq(fold).to_numpy()
        target = frame.loc[valid.index[mask]]
        assert set(inner.match).isdisjoint(calibration.match)
        assert set(train.match).isdisjoint(target.match)
        for task in range(3):
            cp = base_predictions(calibration,f"calibration{fold}",task,inner)
            model = meta_fit(cp,calibration[ref.LABELS[task]].to_numpy(),task,f"outer{fold}")
            net[task][mask] = meta_predict(model,base_predictions(target,f"outer{fold}",task),task)
        log(f"stacking outer fold {fold+1}/5 complete")
    # Deployment meta learners use development OOF rows. All base forecasts excluded their whole match.
    primary = valid.seed_11.to_numpy()
    sources = [np.load(joint.R2/f"{name}_oof.npz") for name in BASES]
    assert all(np.array_equal(z["row_index"],valid.index) for z in sources)
    models = [meta_fit([z[ref.NAMES[t]][primary] for z in sources],
              valid.loc[primary,ref.LABELS[t]].to_numpy(),t,"deployment") for t in range(3)]
    return net,models


def main():
    OUT.mkdir(exist_ok=True)
    for stage in STAGES:
        (OUT/stage).mkdir(exist_ok=True)
    torch.set_num_threads(3)
    trainpath = ref.first.DATA/"train.csv"
    manifest = {"train_sha256":hashlib.sha256(trainpath.read_bytes()).hexdigest(),
        "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "models_sha256":hashlib.sha256((ROOT/"clean_method_models.py").read_bytes()).hexdigest(),
        "epochs":EPOCHS,"fractions":FRACTIONS,"seed":27123,"stages":STAGES,
        "baseline":"clean_fttoken","policy":"official train only; same match folds; three seeds scored separately",
        "distillation":"fixed three teachers with identical outer training scope; logit, projected feature and relation losses"}
    manifest["stacking"] = {"scaling":"training-only StandardScaler","max_iter":2000,"C":.1,
                           "class_weights":"recomputed on each base training scope"}
    assert manifest["train_sha256"]==joint.read(ROOT/"clean_fttoken/verification.json")["train_sha256"]
    if (OUT/"manifest.json").exists():
        assert joint.read(OUT/"manifest.json")==manifest,"Changed suite configuration"
    save(OUT/"manifest.json",manifest)
    raw = pd.read_csv(trainpath)
    x,meta,y,w = joint.encode(raw,True)
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    index = pd.MultiIndex.from_frame(meta[["rally_uid","target_strikeNumber"]])
    v = torch.tensor(index.get_indexer(pd.MultiIndex.from_frame(valid[["rally_uid","target_strikeNumber"]])))
    assert v.min()>=0 and np.array_equal(y[v,:3],valid[ref.LABELS].to_numpy())
    foldmap = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    folds = meta.rally_uid.map(foldmap).fillna(-1).to_numpy()
    vf = folds[v.numpy()]
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    h = torch.tensor(index.get_indexer(pd.MultiIndex.from_frame(hold[["rally_uid","target_strikeNumber"]])))
    assert h.min()>=0 and np.all(folds[h.numpy()]==-1) and np.array_equal(y[h,:3],hold[ref.LABELS].to_numpy())
    test = pd.read_csv(ref.first.DATA/"test_new.csv")
    xt,mt = joint.encode(test,False)
    bz = np.load(ROOT/"clean_fttoken/selected_oof.npz")
    bm = np.load(ROOT/"clean_fttoken/monitor_predictions.npz")
    bt = np.load(ROOT/"clean_fttoken/test_predictions.npz")
    assert np.array_equal(bz["row_index"],valid.index) and np.array_equal(bt["rally_uid"],mt.rally_uid)
    baseline = [bz[k] for k in ref.NAMES]
    baseline_monitor = [bm[k] for k in ref.NAMES]
    baseline_test = [bt[k] for k in ref.NAMES]
    probe = valid.iloc[::499].drop_duplicates("rally_uid")
    short = raw.merge(probe[["rally_uid","prefix_len"]],on="rally_uid")
    short = short.loc[short.strikeNumber<=short.prefix_len].drop(columns=["serverGetPoint"])
    replay,rm = joint.encode(short,False)
    pi = index.get_indexer(pd.MultiIndex.from_frame(probe[["rally_uid","target_strikeNumber"]]))
    assert np.array_equal(rm.rally_uid,probe.rally_uid) and all(torch.equal(a[pi],b) for a,b in zip(x,replay))
    results = {}
    for stage in STAGES:
        log(f"START {stage}")
        directory = OUT/stage
        if (directory/"verification.json").exists():
            results[stage] = joint.read(directory/"scores.json")
            log(f"Using completed {stage} checkpoints and verified outputs")
            continue
        if stage=="stacking":
            frame = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
            frame["row_index"] = frame.index
            frame = frame.merge(pd.read_parquet(joint.R2/"extra_features.parquet"),
                                on=["rally_uid","target_strikeNumber"],validate="one_to_one").set_index("row_index").sort_index()
            dev = frame.loc[frame.rally_uid.isin(foldmap.index)]
            net,models = run_stacking(frame,dev,valid,foldmap)
            mon = [meta_predict(models[t],base_predictions(frame.loc[hold.row_index],"monitor",t,dev),t) for t in range(3)]
            target = pd.DataFrame([{**ref.first.add_prefix_features(g.sort_values("strikeNumber"),int(g.strikeNumber.max())+1),
                **ref.displacement_features(g.sort_values("strikeNumber")),**ref.ngram_features(g.sort_values("strikeNumber"))}
                for _,g in test.groupby("rally_uid",sort=False)])
            target = target.set_index("rally_uid").loc[mt.rally_uid].reset_index().copy()
            tp = [meta_predict(models[t],base_predictions(target,"final",t,frame),t) for t in range(3)]
        else:
            net = [np.zeros_like(p) for p in baseline]
            for fold in range(5):
                train_mask = (folds>=0)&(folds!=fold)
                mask = vf==fold
                assert set(meta.loc[train_mask,"match"]).isdisjoint(valid.loc[mask,"match"])
                model = train(stage,f"fold{fold}",x,y,w,joint.ids(train_mask))
                for dest,p in zip(net,neural_raw(model,x,v[mask])[0]):
                    dest[mask] = p
            model = train(stage,"monitor",x,y,w,joint.ids(folds>=0))
            mon = neural_raw(model,x,h)[0]
            model = train(stage,"final",x,y,w,torch.arange(len(meta)))
            tp = neural_raw(model,xt,torch.arange(len(mt)))[0]
        results[stage] = complete(stage,valid,net,mon,tp,baseline,baseline_monitor,baseline_test,vf,hold,mt,test)
        save(OUT/"scores.json",results)
    save(OUT/"verification.json",{"audit":"PASS","stages_completed":STAGES,"prefix_replay":len(probe),
         "train_sha256":manifest["train_sha256"],"driver_sha256":manifest["driver_sha256"],
         "models_sha256":manifest["models_sha256"],"rows_per_submission":1845})
    log("ALL METHODS COMPLETED")


if __name__=="__main__":
    main()
