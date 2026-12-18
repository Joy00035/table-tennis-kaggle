"""Match-cross-fitted player style statistics and official-train-only boosting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import run_clean_round2 as previous

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "clean_style"
FRACTIONS = [0., .15, .3, .5]
CONTEXTS = {
    "server": ["first_gamePlayerId"],
    "receiver": ["first_gamePlayerOtherId"],
    "actor": ["next_gamePlayerId_inferred"],
    "opponent": ["next_gamePlayerOtherId_inferred"],
    "actor_phase": ["next_gamePlayerId_inferred", "phase"],
}
PROB_COLUMNS = [f"a{i}" for i in range(19)]+[f"p{i}" for i in range(10)]+["s0","s1"]
SEEDS = ["seed_11", "seed_22", "seed_33"]


def log(message):
    with (OUT / "progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")
    print(message,flush=True)


def record(name,value):
    previous.first.write_json(OUT/name,value)


def inputs(frame):
    return previous.first.inputs(frame.drop(columns=SEEDS,errors="ignore"))


def fit_statistics(train):
    w = previous.weights(train)
    targets = np.column_stack([np.eye(n)[train[label].to_numpy()] for n,label in zip(previous.SIZES,previous.LABELS)])
    counts = pd.DataFrame(targets*w[:,None],index=train.index,columns=PROB_COLUMNS)
    counts["support"] = w
    tables = {}
    for name,columns in {"sex_phase":["sex","phase"],**CONTEXTS}.items():
        tables[name] = pd.concat([train[columns],counts],axis=1).groupby(columns,observed=True).sum()
    return {"prior":(targets*w[:,None]).sum(0)/w.sum(),"tables":tables}


def lookup(table,frame,columns):
    index = pd.MultiIndex.from_frame(frame[columns]) if len(columns)>1 else pd.Index(frame[columns[0]])
    return table.reindex(index).fillna(0).to_numpy()


def transform_statistics(statistics,target):
    base = lookup(statistics["tables"]["sex_phase"],target,["sex","phase"])
    prior = (base[:,:-1]+20*statistics["prior"])/(base[:,-1,None]+20)
    columns = {}
    for name,keys in CONTEXTS.items():
        counts = lookup(statistics["tables"][name],target,keys)
        smoothed = (counts[:,:-1]+100*prior)/(counts[:,-1,None]+100)
        for index,prob in enumerate(PROB_COLUMNS):
            columns[f"style_{name}_{prob}"] = smoothed[:,index]
        columns[f"style_{name}_support"] = np.log1p(counts[:,-1])
    return pd.DataFrame(columns,index=target.index)


def encoded_train(train,tag):
    path = OUT/f"{tag}_encoded.parquet"
    stats_path = OUT/f"{tag}_statistics.joblib"
    if path.exists() and stats_path.exists():
        encoded = pd.read_parquet(path)
        assert np.array_equal(encoded.index,train.index)
        return encoded,joblib.load(stats_path)
    encoded = None
    for inner,(tr,va) in enumerate(GroupKFold(3).split(train,groups=train.match)):
        fit_rows,target = train.iloc[tr],train.iloc[va]
        assert set(fit_rows.match).isdisjoint(target.match)
        part = transform_statistics(fit_statistics(fit_rows),target)
        if encoded is None:
            encoded = pd.DataFrame(index=train.index,columns=part.columns,dtype=float)
        encoded.loc[target.index] = part
    assert encoded.notna().all().all()
    # This complete table is only projected to separate validation or test rows.
    statistics = fit_statistics(train)
    temporary_stats = stats_path.with_suffix(".tmp")
    joblib.dump(statistics,temporary_stats,compress=3)
    temporary_stats.replace(stats_path)
    temporary_encoded = path.with_suffix(".tmp")
    encoded.to_parquet(temporary_encoded)
    temporary_encoded.replace(path)
    return encoded,statistics


def train_predict(train,target,task,tag):
    encoded,statistics = encoded_train(train,tag)
    x = pd.concat([inputs(train),encoded],axis=1)
    xv = pd.concat([inputs(target),transform_statistics(statistics,target)],axis=1)
    path = OUT/"models"/f"{tag}_{task}.joblib"
    if path.exists():
        model = joblib.load(path)
    else:
        w = previous.weights(train)
        y = train[previous.LABELS[task]].to_numpy()
        class_weight = None
        if task<2:
            counts = np.bincount(y,weights=w,minlength=previous.SIZES[task])
            class_weight = {int(c):float(np.sqrt(w.sum()/(previous.SIZES[task]*counts[c]))) for c in np.unique(y)}
        model = lgb.LGBMClassifier(n_estimators=360,num_leaves=31,learning_rate=.035,
            min_child_samples=30,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,
            random_state=20261117,class_weight=class_weight,n_jobs=6,verbosity=-1,
            deterministic=True,force_col_wise=True)
        model.fit(x,y,sample_weight=w)
        temporary = path.with_suffix(".tmp")
        joblib.dump(model,temporary,compress=3)
        temporary.replace(path)
    p = np.zeros((len(target),previous.SIZES[task]))
    p[:,np.asarray(model.classes_,dtype=int)] = model.predict_proba(xv)
    return p[:,1] if task==2 else p


def baseline_predictions(frame,tag,task):
    config = json.loads((ROOT/"clean_round2/selection.json").read_text())[task]
    result = None
    for name,weight in [(config["source"],1-config["fraction"]),(config["other"],config["fraction"])]:
        model = joblib.load(ROOT/"clean_round2/models"/f"{tag}_{name}_{task}.joblib")
        p = previous.predict(model,frame.drop(columns=SEEDS,errors="ignore"),task,name)
        result = weight*p if result is None else result+weight*p
    return result


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/"models").mkdir(exist_ok=True)
    manifest = {"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_sha256":hashlib.sha256((previous.first.DATA/"train.csv").read_bytes()).hexdigest(),
        "round2_script_sha256":hashlib.sha256((ROOT/"run_clean_round2.py").read_bytes()).hexdigest(),
        "style_alpha":100,"backoff_alpha":20,"inner_folds":3,"fractions":FRACTIONS,
        "data_policy":"Official train only; statistics cross-fit by match even for model training rows"}
    old_manifest = json.loads((ROOT/"clean_round2/manifest.json").read_text(encoding="utf-8"))
    assert old_manifest["train_sha256"]==manifest["train_sha256"]
    assert old_manifest["script_sha256"]==manifest["round2_script_sha256"]
    path = OUT/"manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=manifest:
        raise ValueError("Cached configuration differs")
    record("manifest.json",manifest)
    extra = pd.read_parquet(ROOT/"clean_round2/extra_features.parquet")
    previous.EXTRA_COLUMNS = [c for c in extra if c not in ("rally_uid","target_strikeNumber")]
    frame = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    frame["row_index"] = frame.index
    frame = frame.merge(extra,on=["rally_uid","target_strikeNumber"],validate="one_to_one").set_index("row_index").sort_index()
    valid = pd.read_parquet(ROOT/"clean_round2/validation_samples.parquet")
    fold_of = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    dev = frame.loc[frame.rally_uid.isin(fold_of.index)]
    old_oof = np.load(ROOT/"clean_round2/selected_oof.npz")
    assert np.array_equal(old_oof["row_index"],valid.index)
    baseline = [old_oof[n] for n in previous.NAMES]
    baseline_decisions = [old_oof["action_prediction"],old_oof["point_prediction"]]
    raw_style = [np.zeros_like(p) for p in baseline]
    decisions = {f:[np.zeros(len(valid),dtype=int),np.zeros(len(valid),dtype=int)] for f in FRACTIONS}
    rules = {}
    for fold in range(5):
        train = dev.loc[dev.rally_uid.map(fold_of)!=fold]
        mask = valid.rally_uid.map(fold_of).to_numpy()==fold
        target = valid.loc[mask].drop(columns=SEEDS)
        assert set(train.match).isdisjoint(target.match)
        for task in range(3):
            log(f"Training/predicting outer{fold} {previous.NAMES[task]}")
            raw_style[task][mask] = train_predict(train,target,task,f"outer{fold}")
        tr,cal = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=20261116).split(train,groups=train.match))
        inner_train = train.iloc[tr]
        cal_matches = train.iloc[cal].match.unique()
        calibration = valid.loc[valid.match.isin(cal_matches)&valid.seed_11].drop(columns=SEEDS)
        assert set(inner_train.match).isdisjoint(calibration.match)
        assert set(calibration.match).isdisjoint(target.match)
        rules[str(fold)] = {}
        for task in range(2):
            log(f"Training/predicting calibration{fold} {previous.NAMES[task]}")
            cal_style = train_predict(inner_train,calibration,task,f"calibration{fold}")
            cal_base = baseline_predictions(calibration,f"calibration{fold}",task)
            for fraction in FRACTIONS:
                rule = previous.tune_rule((1-fraction)*cal_base+fraction*cal_style,calibration[previous.LABELS[task]].to_numpy(),previous.SIZES[task])
                p = (1-fraction)*baseline[task][mask]+fraction*raw_style[task][mask]
                decisions[fraction][task][mask] = previous.decision(p,rule)
                rules[str(fold)][f"{task}_{fraction}"] = rule
        record("fold_rules.json",rules)
        log(f"Outer fold {fold} complete")
    assert all(np.array_equal(a,b) for a,b in zip(decisions[0.],baseline_decisions))
    report = {}
    for fraction in FRACTIONS:
        p = [(1-fraction)*b+fraction*s for b,s in zip(baseline,raw_style)]
        report[str(fraction)] = previous.seed_scores(valid,p,decisions[fraction])
        np.savez_compressed(OUT/f"fraction_{fraction}_oof.npz",row_index=valid.index.to_numpy(),**dict(zip(previous.NAMES,p)),action_prediction=decisions[fraction][0],point_prediction=decisions[fraction][1])
    keys = ["action_f1_19","point_f1","server_auc"]
    chosen = [max(FRACTIONS,key=lambda f:report[str(f)]["mean"][key]) for key in keys]
    selected = [(1-f)*baseline[t]+f*raw_style[t] for t,f in enumerate(chosen)]
    selected_decisions = [decisions[chosen[t]][t] for t in range(2)]
    report["selected"] = previous.seed_scores(valid,selected,selected_decisions)
    record("scores.json",report)
    record("selection.json",dict(zip(previous.NAMES,chosen)))
    np.savez_compressed(OUT/"selected_oof.npz",row_index=valid.index.to_numpy(),**dict(zip(previous.NAMES,selected)),action_prediction=selected_decisions[0],point_prediction=selected_decisions[1])
    log(f"Development selection {chosen}: {report['selected']['mean']}")
    previous_rules = json.loads((ROOT/"clean_round2/deployment_rules.json").read_text())
    primary = valid.seed_11.to_numpy()
    deploy_rules = [previous.tune_rule(selected[t][primary],valid.loc[primary,previous.LABELS[t]].to_numpy(),previous.SIZES[t]) if chosen[t]>0 else previous_rules[t] for t in range(2)]
    record("deployment_rules.json",deploy_rules)
    hold = frame.loc[pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv").row_index]
    assert set(dev.match).isdisjoint(hold.match)
    hold_base = [baseline_predictions(hold,"monitor",t) for t in range(3)]
    old_hold_decisions = [previous.decision(hold_base[t],previous_rules[t]) for t in range(2)]
    report["historical_monitor_round2"] = previous.evaluate(hold,hold_base,old_hold_decisions)
    hold_selected = []
    for t,f in enumerate(chosen):
        p = hold_base[t]
        if f>0:
            log(f"Training/predicting monitor {previous.NAMES[t]}")
            p = (1-f)*p+f*train_predict(dev,hold,t,"monitor")
        hold_selected.append(p)
    hold_decisions = [previous.decision(hold_selected[t],deploy_rules[t]) for t in range(2)]
    report["historical_monitor_selected"] = previous.evaluate(hold,hold_selected,hold_decisions)
    record("scores.json",report)
    np.savez_compressed(OUT/"monitor_predictions.npz",rally_uid=hold.rally_uid.to_numpy(),**dict(zip(previous.NAMES,hold_selected)),action_prediction=hold_decisions[0],point_prediction=hold_decisions[1])
    log(f"Historical monitor: {report['historical_monitor_selected']}")
    test = pd.read_csv(previous.first.DATA/"test_new.csv")
    rows = []
    for _,group in test.groupby("rally_uid",sort=False):
        group = group.sort_values("strikeNumber")
        rows.append({**previous.first.add_prefix_features(group,int(group.strikeNumber.max())+1),**previous.displacement_features(group),**previous.ngram_features(group)})
    target = pd.DataFrame(rows)
    old_test = np.load(ROOT/"clean_round2/test_predictions.npz")
    assert np.array_equal(target.rally_uid,old_test["rally_uid"])
    test_p = []
    for t,f in enumerate(chosen):
        p = old_test[previous.NAMES[t]].copy()
        if f>0:
            log(f"Training/predicting final {previous.NAMES[t]}")
            p = (1-f)*p+f*train_predict(frame,target,t,"final")
        test_p.append(p)
    pred = [previous.decision(test_p[t],deploy_rules[t]) for t in range(2)]
    out = pd.DataFrame({"rally_uid":target.rally_uid,"actionId":pred[0],"pointId":pred[1],"serverGetPoint":test_p[2]})
    assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
    assert out.actionId.between(0,18).all() and out.pointId.between(0,9).all() and out.serverGetPoint.between(0,1).all()
    out.to_csv(OUT/"submission_style.csv",index=False)
    np.savez_compressed(OUT/"test_predictions.npz",rally_uid=target.rally_uid.to_numpy(),**dict(zip(previous.NAMES,test_p)),action_prediction=pred[0],point_prediction=pred[1])
    lines=["# 球員風格先驗訓練結果","","官方 train.csv 訓練。球員統計含動作、落點、勝負分布，按發球者、接發者、推測下一拍球員、對手與球員／階段建表，並回退至性別／階段先驗。模型訓練列的統計也以三折比賽分組交叉擬合，避免自身或同場標籤進入特徵。","","| 風格模型比例 | Action F1（19類） | Point F1 | AUC | 總分 |","|---|---:|---:|---:|---:|"]
    for name,item in report.items():
        if "mean" in item:
            s=item["mean"];lines.append(f"| {name} | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} |")
    lines += ["",f"各任務風格模型比例（動作／落點／勝負）為 {chosen}。其餘權重來自第二輪模型。","","## 固定歷史監測集","","44 場比賽曾於前幾輪使用，僅記錄固定配置的持續表現。","","```json",json.dumps({k:v for k,v in report.items() if k.startswith('historical')},ensure_ascii=False,indent=2),"```","","融合比例與是否採用風格模型依三組切點的開發集平均分數選擇。外層校準模型另留比賽產生門檻訓練機率；最終配置選擇仍有開發集選擇的樂觀偏差。"]
    (OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    log("Completed clean_style/submission_style.csv")


if __name__ == "__main__":
    main()
