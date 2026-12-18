"""Evaluate player shot preferences from earlier matches and visible earlier rallies."""
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import run_point_upgrades as exp
from evaluate_action_outcome_likelihood import interval
from evaluate_zone_rerank import load_npz

ROOT = exp.ROOT
OUT = ROOT / "private_action_style"
SEEDS = (11, 22, 33)
OPTIONS = ("baseline", "history", "live", "both")


def transitions(raw):
    r = raw.sort_values(["match","numberGame","rally_id","strikeNumber"]).copy()
    r["incoming"] = r.groupby("rally_uid").actionId.shift()
    r["zone"] = r.groupby("rally_uid").pointId.shift()
    r = r.loc[r.incoming.notna() & r.actionId.between(1,14) & r.gamePlayerId.ne(r.gamePlayerOtherId)].copy()
    r["stage"] = np.minimum(r.strikeNumber,4)
    return r


def population(r):
    # Expected counts adjust for opportunities (e.g. number of serve returns).
    levels = [["stage"],["stage","incoming"],["stage","incoming","zone"]]
    tables = []
    for names in levels:
        count = r.groupby(names+["actionId"]).size().unstack(fill_value=0).reindex(columns=range(1,15),fill_value=0)
        table = {}
        for key, row in count.iterrows():
            key = key if isinstance(key,tuple) else (key,)
            parent = tables[-1].get(key[:-1]) if tables else np.ones(14)/14
            table[key]=(row.to_numpy()+20*parent)/(row.sum()+20)
        tables.append(table)
    return tables


def bank():
    return defaultdict(lambda: np.zeros((2,14)))


def observe(store, table, r):
    key = (r.stage,r.incoming,r.zone)
    expected = table[2].get(key,table[1].get(key[:2],table[0][key[:1]]))
    pair=store[(r.gamePlayerId,r.stage)]
    pair[0,int(r.actionId)-1]+=1
    pair[1]+=expected


def factor(store,key,table,support):
    if key not in store:
        return np.ones(14)
    observed, expected=store[key]
    prior=support*table[0][(key[1],)]
    return np.sqrt((observed+prior)/(expected+prior)).clip(.5,2.)


def signals(fit, visible_fit, visible_target, query):
    historic=bank()
    full_table=population(fit)
    live_table=population(visible_fit)
    for r in fit.itertuples():
        observe(historic,full_table,r)
    h=np.ones((len(query),14))
    v=h.copy()
    query=query.reset_index(drop=True)
    assert query.rally_uid.is_unique
    shots=defaultdict(list)
    for stroke in visible_target.itertuples():
        shots[stroke.rally_uid].append(stroke)
    # The query is scored before any stroke in its rally enters the bank.
    for _,match in query.sort_values(["match","numberGame","rally_id"]).groupby("match",sort=False):
        live=bank()
        for row in match.itertuples():
            key=(row.last_gamePlayerOtherId,min(4,row.prefix_len+1))
            if row.last_gamePlayerId != row.last_gamePlayerOtherId:
                h[row.Index]=factor(historic,key,full_table,50)
                v[row.Index]=factor(live,key,live_table,20)
            for stroke in shots[row.rally_uid]:
                observe(live,live_table,stroke)
    return h,v


def modify(p,h,v,option):
    if option=="baseline":
        return p
    scale={"history":h,"live":v,"both":h*v}[option]
    out=p.copy()
    out[:,1:] = (1-p[:,:1])*exp.base.norm(p[:,1:]*scale)
    return out


def proxy(fit,valid,names):
    fit=fit.drop_duplicates(["rally_uid","prefix_len"]).query("y_actionId < 15")
    y=fit.y_actionId
    weights=(len(y)/(15*y.value_counts()))**.5
    model=lgb.LGBMClassifier(n_estimators=145,num_leaves=31,learning_rate=.05,
        n_jobs=6,verbosity=-1,colsample_bytree=.9,random_state=216093)
    model.fit(fit[names],y,sample_weight=y.map(weights))
    p=np.zeros((len(valid),15))
    p[:,model.classes_.astype(int)]=model.predict_proba(valid[names])
    return p


def score(frame,preds,dist):
    result={}
    for key,p in preds.items():
        result[key]=[]
        for seed in SEEDS:
            m=frame.seed.eq(seed).to_numpy()
            w=exp.base.weights(frame.prefix_len.to_numpy()[m],dist)
            result[key].append(exp.base.wf1(frame.y_actionId.to_numpy()[m],p[m],w,19))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    data=exp.base.ref.first.DATA
    train=pd.read_csv(data/"train.csv")
    test=pd.read_csv(data/"test_new.csv")
    unknown=test.rally_uid.drop_duplicates().iloc[-615:]
    known=pd.read_csv(ROOT/"known_sgp_training/verified_known_labels.csv").rally_uid
    unknown=unknown[~unknown.isin(known)]
    assert len(unknown)==609
    dist=test.groupby("rally_uid").size().loc[unknown].value_counts(normalize=True)
    names=exp.read(ROOT/"clean_recipe/second_source_verification.json")["features"]
    frame=pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    cols=["match","rally_uid","numberGame","rally_id","prefix_len","last_gamePlayerOtherId","last_gamePlayerId"]
    rows=transitions(train)
    uid=train.rally_uid.drop_duplicates()
    seen=set(uid[np.random.default_rng(216089).random(len(uid))<.34])
    early,mid,late=np.array_split(np.sort(frame.match.unique()),3)
    visible={}
    for seed in SEEDS:
        cut=frame[frame.seed.eq(seed)].set_index("rally_uid").prefix_len
        visible[seed]=rows[rows.strikeNumber.le(rows.rally_uid.map(cut)) & rows.rally_uid.isin(seen)]
    report={}
    options=OPTIONS
    for label,tr,va in [("middle",early,mid),("last",np.r_[early,mid],late)]:
        fit=frame[frame.match.isin(tr)]
        valid=frame[frame.match.isin(va)&frame.seed.isin(SEEDS)].reset_index(drop=True)
        p=proxy(fit,valid,names)
        preds={k:np.empty(len(valid),int) for k in options}
        history=np.ones((len(valid),14))
        live=history.copy()
        for seed in SEEDS:
            m=valid.seed.eq(seed)
            obs=visible[seed]
            h,v=signals(rows[rows.match.isin(tr)],obs[obs.match.isin(tr)],obs[obs.match.isin(va)],valid.loc[m,cols])
            history[m]=h
            live[m]=v
            for k in options:
                preds[k][m]=modify(p[m],h,v,k).argmax(1)
        report[label]=score(valid,preds,dist)
        print(label,report[label],flush=True)
        if label=="middle":
            selected=max(options,key=lambda k:np.mean(report[label][k]))
            options=tuple(dict.fromkeys(("baseline",selected)))
    report["selected"]=selected
    if selected!="baseline":
        tail_weights=np.zeros(len(valid))
        for seed in SEEDS:
            m=valid.seed.eq(seed)
            tail_weights[m]=exp.base.weights(valid.loc[m,"prefix_len"].to_numpy(),dist)/3
        report["last_pooled_gain_interval"]=interval(valid.y_actionId.to_numpy(),preds["baseline"],
                                                     preds[selected],tail_weights,valid.match)
        # Secondary diagnostic on the deployed action ensemble, using its separate match folds.
        cfg=exp.read(ROOT/"clean_recipe/deployment.json")
        c=load_npz("clean_recipe_postcal/oof_components.npz")
        common=frame.iloc[c["v2_index"]].reset_index()
        ix=pd.Index(frame.index[frame.match.isin(late)&frame.seed.isin(SEEDS)]).get_indexer(common["index"])
        mask=ix>=0
        preds={k:np.zeros(len(common),int) for k in options}
        for fold,(_,va) in enumerate(GroupKFold(2).split(common,groups=common.match)):
            pos=va[mask[va]]
            rule=cfg["nested_folds"][f"0_{fold}"]
            p=exp.base.mixture([c[k+"_0"][pos] for k in ("d","e","s")],rule)
            for k in options:
                preds[k][pos]=exp.base.decide(modify(p,history[ix[pos]],live[ix[pos]],k),rule["rule"])
        subset=common[mask]
        report["ensemble"]=score(subset,{k:p[mask] for k,p in preds.items()},dist)
        # Pool three equally weighted cuts per seed, bootstrap by whole matches.
        weight=np.zeros(len(subset))
        for seed in SEEDS:
            m=subset.seed.eq(seed)
            weight[m]=exp.base.weights(subset.loc[m,"prefix_len"].to_numpy(),dist)/3
        report["ensemble_gain_interval"]=interval(subset.y_actionId.to_numpy(),preds["baseline"][mask],
                                                 preds[selected][mask],weight,subset.match)
        passed=(np.all(np.array(report["last"][selected])>report["last"]["baseline"])
                and report["ensemble_gain_interval"][0]>0)
        exploratory=(report["last_pooled_gain_interval"][0]>0 and
                     np.mean(report["ensemble"][selected])>np.mean(report["ensemble"]["baseline"]))
        if passed or exploratory:
            tc=load_npz("clean_recipe_postcal/test_components.npz")
            target=exp.base.build_test_dataset(test).set_index("rally_uid").loc[tc["rally_uid"]].reset_index()
            h,v=signals(rows,visible[SEEDS[0]],transitions(test),target[cols])
            rule=cfg["core"][0]
            p=exp.base.mixture([tc[k+"_0"] for k in ("d","e","s")],rule)
            cand=exp.base.decide(modify(p,h,v,selected),rule["rule"])
            out=pd.read_csv(ROOT/"private_match_strength/submission_private_strength.csv",float_precision="round_trip").set_index("rally_uid")
            m=target.rally_uid.isin(unknown)
            ids=target.loc[m,"rally_uid"]
            assert np.array_equal(exp.base.decide(p[m],rule["rule"]),out.loc[ids].actionId)
            report["changed"]=int(np.sum(cand[m]!=out.loc[ids].actionId))
            out.loc[ids,"actionId"]=cand[m]
            path=OUT/("submission_private_action_style.csv" if passed else "submission_private_action_style_experimental.csv")
            out.to_csv(path,lineterminator="\n")
            pd.testing.assert_frame_equal(out,pd.read_csv(path,float_precision="round_trip").set_index("rally_uid"),check_exact=True)
        report["passed"]=bool(passed)
    exp.save(OUT/"scores.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
