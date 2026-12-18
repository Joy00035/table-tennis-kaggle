"""Official-train-only point experiments using spatial and rare-class heads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import run_clean_round2 as previous

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "clean_round3"
SEED_COLUMNS = ["seed_11", "seed_22", "seed_33"]
SPECS = ["terminal", "side", "depth", "rare1", "rare3", "rare4", "trees480", "leaves63"]
CANDIDATES = ["baseline"] + [f"{kind}_{weight}" for kind in ("spatial", "rare", "trees480", "leaves63") for weight in (15, 30, 50)]


def log(message):
    with (OUT / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")
    print(message, flush=True)


def record(name, value):
    previous.first.write_json(OUT / name, value)


def inputs(frame):
    return previous.first.inputs(frame.drop(columns=SEED_COLUMNS, errors="ignore"))


def fit_head(frame, spec, tag):
    path = OUT / "models" / f"{tag}_{spec}.joblib"
    if path.exists():
        return joblib.load(path)
    y = frame.y_pointId.to_numpy()
    w = previous.weights(frame)
    eligible = np.ones(len(frame), dtype=bool)
    positive_multiplier = 1.0
    if spec == "terminal":
        y = (y == 0).astype(int)
    elif spec in ("side", "depth"):
        eligible = y != 0
        y = (y - 1) % 3 if spec == "side" else (y - 1) // 3
    elif spec.startswith("rare"):
        y = (y == int(spec[4:])).astype(int)
        positive_multiplier = float(np.sqrt(w[y == 0].sum() / max(w[y == 1].sum(), 1e-9)))
        w = w * np.where(y == 1, positive_multiplier, 1.)
    else:
        counts = np.bincount(y, weights=w, minlength=10)
        factors = np.sqrt(w.sum() / (10 * np.maximum(counts, 1e-9)))
        w = w * factors[y]
    model = lgb.LGBMClassifier(n_estimators=480 if spec in ("trees480", "leaves63") else 240,
        num_leaves=63 if spec == "leaves63" else 31, learning_rate=.035,
        min_child_samples=30, colsample_bytree=.9, reg_alpha=.05, reg_lambda=.2,
        n_jobs=6, random_state=20261117, deterministic=True, force_col_wise=True, verbosity=-1)
    classes = np.unique(y[eligible])
    if len(classes) == 1:
        model = int(classes[0])
    else:
        model.fit(inputs(frame.loc[eligible]), y[eligible], sample_weight=w[eligible])
    bundle = {"model": model, "positive_multiplier": positive_multiplier}
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    return bundle


def predict_head(bundle, frame, spec):
    size = 10 if spec in ("trees480", "leaves63") else 3 if spec in ("side", "depth") else 2
    model = bundle["model"]
    out = np.zeros((len(frame), size))
    if isinstance(model, int):
        out[:, model] = 1
    else:
        out[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(inputs(frame))
    if spec.startswith("rare"):
        p = out[:, 1]
        # Undo the artificial binary class weighting before blending probabilities.
        return p / np.maximum(bundle["positive_multiplier"] * (1-p) + p, 1e-12)
    return out[:, 1] if spec == "terminal" else out


def train_predict_heads(train, target, tag, specs=SPECS):
    result = {}
    for spec in specs:
        log(f"Training/predicting {tag} {spec}")
        result[spec] = predict_head(fit_head(train, spec, tag), target, spec)
    return result


def point_candidate(baseline, heads, name):
    if name == "baseline":
        return baseline.copy()
    kind, fraction = name.split("_")
    fraction = int(fraction) / 100
    if kind == "spatial":
        nonzero = np.column_stack([heads["side"][:, (p-1) % 3] * heads["depth"][:, (p-1) // 3] for p in range(1,10)])
        nonzero /= nonzero.sum(1, keepdims=True)
        alternative = np.column_stack([heads["terminal"], (1-heads["terminal"][:, None])*nonzero])
    elif kind == "rare":
        alternative = baseline.copy()
        for cls in (1, 3, 4):
            alternative[:, cls] = heads[f"rare{cls}"]
        alternative /= alternative.sum(1, keepdims=True)
    else:
        alternative = heads[kind]
    out = (1-fraction)*baseline + fraction*alternative
    assert np.isfinite(out).all() and (out >= 0).all() and np.allclose(out.sum(1),1)
    return out


def previous_model_predictions(frame, tag, task):
    choices = json.loads((ROOT / "clean_round2/selection.json").read_text())
    config = choices[task]
    result = None
    for name, weight in [(config["source"],1-config["fraction"]),(config["other"],config["fraction"])]:
        model = joblib.load(ROOT / "clean_round2/models" / f"{tag}_{name}_{task}.joblib")
        prediction = previous.predict(model, frame.drop(columns=SEED_COLUMNS,errors="ignore"),task,name)
        result = weight*prediction if result is None else result+weight*prediction
    return result


def specs_for(name):
    if name == "baseline":
        return []
    kind = name.split("_")[0]
    return {"spatial":["terminal","side","depth"],"rare":["rare1","rare3","rare4"],"trees480":["trees480"],"leaves63":["leaves63"]}[kind]


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    manifest = {"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "round2_script_sha256":hashlib.sha256((ROOT/"run_clean_round2.py").read_bytes()).hexdigest(),
        "train_sha256":hashlib.sha256((previous.first.DATA/"train.csv").read_bytes()).hexdigest(),
        "candidates":CANDIDATES,"seeds":[11,22,33],"calibration_group_seed":20261116,
        "policy":"Official train only; point-head experiment; action and server fixed to round two"}
    old_manifest = json.loads((ROOT/"clean_round2/manifest.json").read_text(encoding="utf-8"))
    assert old_manifest["script_sha256"] == manifest["round2_script_sha256"]
    assert old_manifest["train_sha256"] == manifest["train_sha256"]
    path = OUT/"manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Cached configuration differs")
    record("manifest.json",manifest)
    extra = pd.read_parquet(ROOT/"clean_round2/extra_features.parquet")
    previous.EXTRA_COLUMNS = [c for c in extra if c not in ("rally_uid","target_strikeNumber")]
    frame = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    frame["row_index"] = frame.index
    frame = frame.merge(extra,on=["rally_uid","target_strikeNumber"],validate="one_to_one").set_index("row_index").sort_index()
    valid = pd.read_parquet(ROOT/"clean_round2/validation_samples.parquet")
    assert np.array_equal(frame.loc[valid.index,"rally_uid"],valid.rally_uid)
    fold_of = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    dev = frame.loc[frame.rally_uid.isin(fold_of.index)]
    second = np.load(ROOT/"clean_round2/selected_oof.npz")
    assert np.array_equal(second["row_index"],valid.index)
    fixed_probs = [second[n] for n in previous.NAMES]
    fixed_action = second["action_prediction"]
    baseline_point = second["point_prediction"]
    raw = {name:np.zeros((len(valid),10)) for name in CANDIDATES}
    predictions = {name:np.zeros(len(valid),dtype=int) for name in CANDIDATES}
    nested_prediction = np.zeros(len(valid),dtype=int)
    nested_raw = np.zeros((len(valid),10))
    nested_choices, rules, fold_scores = {}, {}, {}
    for fold in range(5):
        train = dev.loc[dev.rally_uid.map(fold_of) != fold]
        mask = valid.rally_uid.map(fold_of).to_numpy() == fold
        target = valid.loc[mask].drop(columns=SEED_COLUMNS)
        assert set(train.match).isdisjoint(target.match)
        tr,cal = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=20261116).split(train,groups=train.match))
        inner_train = train.iloc[tr]
        cal_matches = train.iloc[cal].match.unique()
        calibration = valid.loc[valid.match.isin(cal_matches) & valid.seed_11].drop(columns=SEED_COLUMNS)
        assert set(inner_train.match).isdisjoint(calibration.match)
        assert set(calibration.match).isdisjoint(target.match)
        outer_heads = train_predict_heads(train,target,f"outer{fold}")
        inner_heads = train_predict_heads(inner_train,calibration,f"calibration{fold}")
        cal_base = previous_model_predictions(calibration,f"calibration{fold}",1)
        outer_base = fixed_probs[1][mask]
        rules[str(fold)] = {}
        best = (-1,None)
        fold_scores[str(fold)] = {}
        for name in CANDIDATES:
            cal_p = point_candidate(cal_base,inner_heads,name)
            rule = previous.tune_rule(cal_p,calibration.y_pointId.to_numpy(),10)
            score = previous.f1fast(calibration.y_pointId.to_numpy(),previous.decision(cal_p,rule),10)
            if score > best[0]:
                best = (score,name)
            outer_p = point_candidate(outer_base,outer_heads,name)
            raw[name][mask] = outer_p
            predictions[name][mask] = previous.decision(outer_p,rule)
            rules[str(fold)][name] = rule
            fold_scores[str(fold)][name] = previous.f1fast(target.y_pointId.to_numpy(),predictions[name][mask],10)
        chosen = best[1]
        nested_choices[str(fold)] = chosen
        nested_raw[mask] = raw[chosen][mask]
        nested_prediction[mask] = predictions[chosen][mask]
        record("fold_scores.json",fold_scores)
        record("fold_rules.json",rules)
        record("nested_choices.json",nested_choices)
        log(f"Outer fold {fold} complete; inner choice={chosen}")
    baseline_score = previous.seed_scores(valid,fixed_probs,[fixed_action,baseline_point])
    assert np.array_equal(predictions["baseline"],baseline_point), "Round-two calibration control did not reproduce"
    report = {"round2":baseline_score}
    for name in CANDIDATES:
        p = [fixed_probs[0],raw[name],fixed_probs[2]]
        report[name] = previous.seed_scores(valid,p,[fixed_action,predictions[name]])
        np.savez_compressed(OUT/f"{name}_oof.npz",row_index=valid.index.to_numpy(),point=raw[name],point_prediction=predictions[name])
    report["nested_selector"] = previous.seed_scores(valid,[fixed_probs[0],nested_raw,fixed_probs[2]],[fixed_action,nested_prediction])
    winner = max(CANDIDATES,key=lambda name:report[name]["mean"]["point_f1"])
    # Preserve the established model whenever development scores fail to improve.
    improved = report[winner]["mean"]["point_f1"] > baseline_score["mean"]["point_f1"]
    chosen = winner if improved else "round2"
    record("scores.json",report)
    record("selection.json",{"candidate":chosen,"best_new_candidate":winner,"improved":improved})
    log(f"Development selection={chosen}; scores={report[chosen]['mean']}")
    if improved:
        primary = valid.seed_11.to_numpy()
        deploy_rule = previous.tune_rule(raw[chosen][primary],valid.loc[primary,"y_pointId"].to_numpy(),10)
    else:
        deploy_rule = json.loads((ROOT/"clean_round2/deployment_rules.json").read_text())[1]
    record("deployment_point_rule.json",deploy_rule)
    hold_indices = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv").row_index
    hold = frame.loc[hold_indices]
    assert set(dev.match).isdisjoint(hold.match)
    previous_rules = json.loads((ROOT/"clean_round2/deployment_rules.json").read_text())
    hold_probs = [previous_model_predictions(hold,"monitor",t) for t in range(3)]
    hold_action = previous.decision(hold_probs[0],previous_rules[0])
    old_hold_point = previous.decision(hold_probs[1],previous_rules[1])
    report["historical_monitor_round2"] = previous.evaluate(hold,hold_probs,[hold_action,old_hold_point])
    if improved:
        heads = train_predict_heads(dev,hold,"monitor",specs_for(chosen))
        hold_probs[1] = point_candidate(hold_probs[1],heads,chosen)
        hold_point = previous.decision(hold_probs[1],deploy_rule)
    else:
        hold_point = old_hold_point
    report["historical_monitor_selected"] = previous.evaluate(hold,hold_probs,[hold_action,hold_point])
    record("scores.json",report)
    log(f"Historical monitor: {report['historical_monitor_selected']}")
    # Base probabilities come from the already fitted, official-train-only round-two models.
    old_test = np.load(ROOT/"clean_round2/test_predictions.npz")
    test_point = old_test["point"].copy()
    if improved:
        test = pd.read_csv(previous.first.DATA/"test_new.csv")
        rows = []
        for _,group in test.groupby("rally_uid",sort=False):
            group = group.sort_values("strikeNumber")
            rows.append({**previous.first.add_prefix_features(group,int(group.strikeNumber.max())+1),**previous.displacement_features(group),**previous.ngram_features(group)})
        target = pd.DataFrame(rows)
        assert np.array_equal(target.rally_uid,old_test["rally_uid"])
        heads = train_predict_heads(frame,target,"final",specs_for(chosen))
        test_point = point_candidate(test_point,heads,chosen)
        test_decision = previous.decision(test_point,deploy_rule)
    else:
        test_decision = old_test["point_prediction"].copy()
    submission = pd.DataFrame({"rally_uid":old_test["rally_uid"],"actionId":old_test["action_prediction"],"pointId":test_decision,"serverGetPoint":old_test["server"]})
    assert len(submission)==1845 and submission.rally_uid.is_unique and not submission.isna().any().any()
    assert submission.pointId.between(0,9).all() and submission.serverGetPoint.between(0,1).all()
    submission.to_csv(OUT/"submission_round3.csv",index=False)
    np.savez_compressed(OUT/"test_point_predictions.npz",rally_uid=old_test["rally_uid"],point=test_point,point_prediction=test_decision)
    lines=["# 第三輪落點訓練結果","","官方 train.csv 訓練。沿用五折比賽分組，三組切點各自評分後取平均。動作與勝負固定為第二輪模型。","","| 版本 | 落點 F1 | 總分 |","|---|---:|---:|"]
    for name,item in report.items():
        if "mean" in item:
            lines.append(f"| {name} | {item['mean']['point_f1']:.6f} | {item['mean']['overall']:.6f} |")
    lines += ["",f"選定配置為 {chosen}。","","spatial 是落點 0／非零加上非零的橫向與深度分類；rare 是落點 1、3、4 的二元專家，預測後先還原二元類別加權造成的機率偏移；trees480／leaves63 分別測較多樹與較多葉節點。尾碼為新機率來源的百分比，其餘沿用第二輪落點融合。","","baseline 使用相同的第二輪原始機率重新做本輪折內校準，可用來區分新模型與校準差異。nested_selector 在各折內依校準集選模型，所有候選和門檻只用該外層訓練比賽。最終單一配置另依完整開發集比較選定，因此仍有配置選擇的樂觀偏差。","","## 固定歷史監測集","","44 場比賽已於前兩輪使用，僅作固定配置的持續監測。","","```json",json.dumps({k:v for k,v in report.items() if k.startswith('historical')},ensure_ascii=False,indent=2),"```","","第三輪主要執行空間、稀有落點與落點容量比較。球員風格先驗尚未納入本輪。"]
    (OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    log("Completed clean_round3/submission_round3.csv")


if __name__ == "__main__":
    main()
