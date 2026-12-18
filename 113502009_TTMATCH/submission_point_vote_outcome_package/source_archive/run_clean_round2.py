"""Second round: official-train-only features, heterogeneous models and calibration."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

import run_clean_experiments as first
from scripts.feature_ngrams import ngram_features
from scripts.train_lgbm_baseline import displacement_features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "clean_round2"
LABELS = first.LABELS
SIZES = [19, 10, 2]
NAMES = ["action", "point", "server"]
FEATURE_VARIANTS = ["enriched_lgb", "enriched_cat", "enriched_extra"]


def log(*items):
    message = " ".join(map(str, items))
    with (OUT / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")
    print(message, flush=True)


def record(name, value):
    first.write_json(OUT / name, value)


def weights(frame):
    w = 1 / frame.groupby("rally_uid").rally_uid.transform("size").to_numpy()
    return w / w.mean()


def build_extras(raw):
    rows = []
    for uid, group in raw.groupby("rally_uid", sort=False):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        for cut in range(1, len(group)):
            prefix = group.iloc[:cut]
            rows.append({"rally_uid": int(uid), "target_strikeNumber": int(group.iloc[cut].strikeNumber),
                         **displacement_features(prefix), **ngram_features(prefix)})
    return pd.DataFrame(rows)


def xvalues(frame, name):
    return first.inputs(frame).drop(columns=EXTRA_COLUMNS) if name == "E1" else first.inputs(frame)


def fit(frame, task, name, tag):
    path = OUT / "models" / f"{tag}_{name}_{task}.joblib"
    if path.exists():
        return joblib.load(path)
    x = xvalues(frame, name)
    y = frame[LABELS[task]].to_numpy()
    w = weights(frame)
    counts = np.bincount(y, weights=w, minlength=SIZES[task])
    class_weights = {int(c): float(np.sqrt(w.sum() / (SIZES[task] * counts[c]))) for c in np.unique(y)} if task < 2 else None
    if name in ("E1", "enriched_lgb"):
        model = lgb.LGBMClassifier(n_estimators=240, learning_rate=.035, num_leaves=31,
            min_child_samples=30, colsample_bytree=.9, reg_alpha=.05, reg_lambda=.2,
            random_state=20261115, n_jobs=6, verbosity=-1, deterministic=True,
            force_col_wise=True, class_weight=class_weights)
        model.fit(x, y, sample_weight=w)
    elif name == "enriched_cat":
        categorical = [c for c in x if ("Player" in c or c in ("sex", "phase") or c.startswith(("obs", "last")) and c.endswith(("Id", "point", "spin", "strength")))]
        x = x.copy()
        for c in categorical:
            x[c] = x[c].astype(int).astype(str)
        if class_weights:
            w = w * np.array([class_weights[int(c)] for c in y])
        model = CatBoostClassifier(iterations=400, depth=6, learning_rate=.06,
            loss_function="MultiClass" if task < 2 else "Logloss", l2_leaf_reg=5,
            random_seed=20261116, thread_count=6, verbose=False, allow_writing_files=False,
            one_hot_max_size=255, max_ctr_complexity=1, leaf_estimation_iterations=1)
        model.fit(x, y, sample_weight=w, cat_features=categorical)
    else:
        model = ExtraTreesClassifier(n_estimators=200, max_depth=22, min_samples_leaf=5,
            max_features=.5, class_weight=class_weights, n_jobs=6, random_state=20261116)
        model.fit(x, y, sample_weight=w)
    temporary = path.with_suffix(".tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)
    return model


def predict(model, frame, task, name):
    x = xvalues(frame, name)
    if name == "enriched_cat":
        x = x.copy()
        for index in model.get_cat_feature_indices():
            column = x.columns[index]
            x[column] = x[column].astype(int).astype(str)
    out = np.zeros((len(frame), SIZES[task]))
    out[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x)
    return out[:, 1] if task == 2 else out


def frequency(train, valid, task):
    contexts = (["last1_strikeId", "last1_pointId", "last1_actionId", "last1_strengthId", "last2_actionId", "last2_pointId"],
                ["phase", "last1_actionId", "last1_pointId", "last1_strengthId"],
                ["phase", "last1_actionId", "last1_pointId"], ["phase", "last1_actionId"], ["phase"])
    n = SIZES[task]
    w = weights(train)
    y = train[LABELS[task]].to_numpy()
    prior = np.bincount(y, weights=w, minlength=n) + 1
    prior /= prior.sum()
    result = np.tile(prior, (len(valid), 1))
    for cols in reversed(contexts):
        table = pd.DataFrame(np.eye(n)[y] * w[:, None], columns=[f"p{i}" for i in range(n)], index=train.index)
        table = pd.concat([train[cols], table], axis=1).groupby(cols, observed=True).sum()
        aligned = table.reindex(pd.MultiIndex.from_frame(valid[cols]) if len(cols) > 1 else pd.Index(valid[cols[0]])).fillna(0).to_numpy()
        count = aligned.sum(1, keepdims=True)
        result = (aligned + 12 * result) / (count + 12)
    return result[:, 1] if task == 2 else result


def evaluate(frame, probs, decisions=None):
    decisions = [probs[0].argmax(1), probs[1].argmax(1)] if decisions is None else decisions
    a = f1_score(frame[LABELS[0]], decisions[0], labels=list(range(19)), average="macro", zero_division=0)
    p = f1_score(frame[LABELS[1]], decisions[1], labels=list(range(10)), average="macro", zero_division=0)
    s = roc_auc_score(frame[LABELS[2]], probs[2])
    return {"action_f1_19": float(a), "point_f1": float(p), "server_auc": float(s), "overall": float(.4*a+.4*p+.2*s)}


def seed_scores(frame, probs, decisions=None):
    values = {}
    for seed in (11, 22, 33):
        mask = frame[f"seed_{seed}"].to_numpy()
        d = None if decisions is None else [v[mask] for v in decisions]
        values[str(seed)] = evaluate(frame.loc[mask], [p[mask] for p in probs], d)
    return {"mean": {k: float(np.mean([v[k] for v in values.values()])) for k in values["11"]}, "by_seed": values}


def f1fast(y, pred, n):
    cm = np.bincount(y * n + pred, minlength=n*n).reshape(n, n)
    denom = cm.sum(0)+cm.sum(1)
    return float(np.mean(np.divide(2*np.diag(cm), denom, out=np.zeros(n), where=denom>0)))


def tune_rule(probs, y, n):
    # An inner calibration set supplies every label used to fit these rules.
    prior = (np.bincount(y, minlength=n)+1).astype(float)
    prior /= prior.sum()
    best = (-1, None)
    eligible = np.bincount(y, minlength=n) >= 15
    for beta in (0., .25, .5):
        p = probs / prior[None, :]**beta
        p /= p.sum(1, keepdims=True)
        thresholds = np.zeros(n)
        value = f1fast(y, p.argmax(1), n)
        for _ in range(2):
            for c in np.flatnonzero(eligible):
                local_value, local = value, thresholds[c]
                for t in (-.08, -.04, -.02, 0., .02, .04, .08):
                    candidate = thresholds.copy()
                    candidate[c] = t
                    score = f1fast(y, (p-candidate).argmax(1), n)
                    if score > local_value + 1e-10:
                        local_value, local = score, t
                thresholds[c], value = local, local_value
        if value > best[0]:
            best = (value, {"beta": beta, "prior": prior.tolist(), "thresholds": thresholds.tolist()})
    return best[1]


def decision(probs, rule):
    p = probs / np.asarray(rule["prior"])[None, :]**rule["beta"]
    p /= p.sum(1, keepdims=True)
    return (p-np.asarray(rule["thresholds"])).argmax(1)


def main():
    global EXTRA_COLUMNS
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    raw_path = first.DATA / "train.csv"
    manifest = {"train_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "features_source_sha256": hashlib.sha256((ROOT/'samson/scripts/feature_ngrams.py').read_bytes()).hexdigest(),
        "seeds": [11,22,33], "calibration_split_seed": 20261116,
        "data_policy": "official train only; same 44 historical monitoring matches"}
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Cached run has a different manifest")
    record("manifest.json", manifest)
    raw = pd.read_csv(raw_path)
    prior_manifest = json.loads((ROOT / "clean_experiments/manifest.json").read_text(encoding="utf-8"))
    assert prior_manifest["train_sha256"] == manifest["train_sha256"]
    assert prior_manifest["script_sha256"] == hashlib.sha256((ROOT / "run_clean_experiments.py").read_bytes()).hexdigest()
    extras_path = OUT / "extra_features.parquet"
    if not extras_path.exists():
        log("Building prefix-only geometry and sequence features")
        build_extras(raw).to_parquet(extras_path, index=False)
    extra = pd.read_parquet(extras_path)
    EXTRA_COLUMNS = [c for c in extra if c not in ("rally_uid", "target_strikeNumber")]
    frame = pd.read_parquet(ROOT / "clean_experiments/prefix_features.parquet")
    frame["row_index"] = frame.index
    frame = frame.merge(extra, on=["rally_uid", "target_strikeNumber"], validate="one_to_one").set_index("row_index").sort_index()
    hold_matches = json.loads((ROOT / "clean_experiments/split.json").read_text())["holdout_matches"]
    dev = frame.loc[~frame.match.isin(hold_matches)]
    fold_rows = pd.read_csv(ROOT / "clean_experiments/validation_samples.csv")
    fold_of = fold_rows.set_index("rally_uid").fold
    dev_cuts = pd.read_csv(ROOT / "clean_experiments/validation_samples.csv").set_index("rally_uid").target_strikeNumber
    for seed in (11,22,33):
        if seed == 11:
            cuts = dev_cuts
        else:
            cuts = first.build_cv_splits(raw, seeds=(seed,), n_folds=5).set_index("rally_uid").cut_strikeNumber
        frame[f"seed_{seed}"] = frame.target_strikeNumber == frame.rally_uid.map(cuts)
    # Seed flags are metadata, excluded from every feature matrix.
    dev = frame.loc[~frame.match.isin(hold_matches)]
    valid = dev.loc[dev[["seed_11","seed_22","seed_33"]].any(axis=1)].copy()
    valid.to_parquet(OUT / "validation_samples.parquet")
    output = {}
    report = {}
    # Remove seed flags before any model is fitted or used.
    def clean(f):
        return f.drop(columns=["seed_11", "seed_22", "seed_33"])
    for name in ["E1", *FEATURE_VARIANTS, "frequency"]:
        probabilities = [np.zeros((len(valid), n)) if i < 2 else np.zeros(len(valid)) for i,n in enumerate(SIZES)]
        for fold in range(5):
            mask = valid.rally_uid.map(fold_of).to_numpy() == fold
            tr = clean(dev.loc[dev.rally_uid.map(fold_of) != fold])
            va = clean(valid.loc[mask])
            assert set(tr.match).isdisjoint(va.match)
            for task in range(3):
                if name == "E1":
                    suffix = ["a_global", "p", "s"][task]
                    model = joblib.load(ROOT / "clean_experiments/models" / f"E1_fold{fold}_{suffix}.joblib")
                    probabilities[task][mask] = predict(model, va, task, name)
                elif name == "frequency":
                    probabilities[task][mask] = frequency(tr, va, task)
                else:
                    log(f"Training {name} fold {fold} {NAMES[task]}")
                    model = fit(tr, task, name, f"outer{fold}")
                    probabilities[task][mask] = predict(model, va, task, name)
            log(f"{name} fold {fold} complete")
        output[name] = probabilities
        np.savez_compressed(OUT / (name + "_oof.npz"), row_index=valid.index.to_numpy(), **dict(zip(NAMES,probabilities)))
        report[name] = seed_scores(valid, probabilities)
        record("scores.json", report)
        log(name, report[name]["mean"])
    # Small fixed candidate grid, selected only with development predictions.
    choices = []
    for task in range(3):
        key = ["action_f1_19", "point_f1", "server_auc"][task]
        best = (-1, None)
        for source in ["E1", *FEATURE_VARIANTS]:
            for other in ["E1", "frequency", "enriched_extra", "enriched_cat"]:
                for fraction in (0., .15, .3, .5):
                    probs = list(output["E1"])
                    probs[task] = (1-fraction)*output[source][task] + fraction*output[other][task]
                    value = seed_scores(valid, probs)["mean"][key]
                    if value > best[0]:
                        best = (value, {"source": source, "other": other, "fraction": fraction})
        choices.append(best[1])
    record("selection.json", choices)
    def mixture(frame_for_prediction, train, task, config, tag):
        result = None
        for source, coefficient in [(config["source"],1-config["fraction"]),(config["other"],config["fraction"])]:
            if coefficient == 0:
                continue
            if source == "frequency":
                p = frequency(train, frame_for_prediction, task)
            else:
                model = fit(train, task, source, tag)
                p = predict(model, frame_for_prediction, task, source)
            result = coefficient*p if result is None else result+coefficient*p
        return result
    blended = [(1-c["fraction"])*output[c["source"]][i]+c["fraction"]*output[c["other"]][i] for i,c in enumerate(choices)]
    report["selected_raw"] = seed_scores(valid, blended)
    calibrated = [np.zeros(len(valid), dtype=int), np.zeros(len(valid), dtype=int)]
    outer_rules = {}
    for fold in range(5):
        train = dev.loc[dev.rally_uid.map(fold_of) != fold]
        tr_pos, cal_pos = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=20261116).split(train, groups=train.match))
        inner_train = clean(train.iloc[tr_pos])
        calibration = train.iloc[cal_pos]
        calibration = calibration.loc[calibration.seed_11]
        assert set(inner_train.match).isdisjoint(calibration.match)
        assert set(train.match).isdisjoint(valid.loc[valid.rally_uid.map(fold_of)==fold].match)
        mask = valid.rally_uid.map(fold_of).to_numpy() == fold
        outer_rules[str(fold)] = []
        for task in range(2):
            p = mixture(clean(calibration), inner_train, task, choices[task], f"calibration{fold}")
            rule = tune_rule(p, calibration[LABELS[task]].to_numpy(), SIZES[task])
            calibrated[task][mask] = decision(blended[task][mask], rule)
            outer_rules[str(fold)].append(rule)
        log(f"Calibration outer fold {fold} complete")
    record("outer_calibration_rules.json", outer_rules)
    report["selected_calibrated"] = seed_scores(valid, blended, calibrated)
    use_rule = [report["selected_calibrated"]["mean"][key] > report["selected_raw"]["mean"][key] for key in ("action_f1_19","point_f1")]
    decisions = [calibrated[i] if use_rule[i] else blended[i].argmax(1) for i in range(2)]
    report["selected"] = seed_scores(valid, blended, decisions)
    record("scores.json", report)
    record("calibration_selection.json", {"use_rule":use_rule,"note":"development-selected configurations; outer scores do not remove configuration-selection optimism"})
    np.savez_compressed(OUT / "selected_oof.npz", row_index=valid.index.to_numpy(), action=blended[0],point=blended[1],server=blended[2],action_prediction=decisions[0],point_prediction=decisions[1])
    log("Selected", report["selected"]["mean"])
    primary = valid.seed_11.to_numpy()
    deployment_rules = [tune_rule(blended[i][primary], valid.loc[primary,LABELS[i]].to_numpy(), SIZES[i]) if use_rule[i] else None for i in range(2)]
    record("deployment_rules.json",deployment_rules)
    def deploy(train, target, tag):
        probs = [mixture(target, train, task, choices[task], tag) for task in range(3)]
        pred = [decision(probs[i],deployment_rules[i]) if use_rule[i] else probs[i].argmax(1) for i in range(2)]
        return probs, pred
    hold_indices = pd.read_csv(ROOT / "clean_experiments/holdout_samples.csv").row_index
    hold = clean(frame.loc[hold_indices])
    hold_probs, hold_pred = deploy(clean(dev), hold, "monitor")
    report["historical_monitor_selected"] = evaluate(hold,hold_probs,hold_pred)
    z = np.load(ROOT / "clean_experiments/holdout_selected.npz")
    baseline = [z["action_probs"],z["point_probs"],z["server_prob"]]
    report["historical_monitor_E1"] = evaluate(hold,baseline)
    record("scores.json", report)
    log("Historical monitor", report["historical_monitor_selected"])
    # Refitting includes the former monitoring matches as ordinary training data.
    test = pd.read_csv(first.DATA / "test_new.csv")
    rows = []
    for uid, group in test.groupby("rally_uid",sort=False):
        group = group.sort_values("strikeNumber")
        rows.append({**first.add_prefix_features(group,int(group.strikeNumber.max())+1),**displacement_features(group),**ngram_features(group)})
    target = pd.DataFrame(rows)
    probs, pred = deploy(clean(frame),target,"final")
    submission = pd.DataFrame({"rally_uid":target.rally_uid,"actionId":pred[0],"pointId":pred[1],"serverGetPoint":probs[2]})
    assert len(submission)==1845 and submission.rally_uid.is_unique and not submission.isna().any().any()
    assert submission.rally_uid.tolist()==test.rally_uid.drop_duplicates().tolist()
    assert submission.serverGetPoint.between(0,1).all()
    submission.to_csv(OUT / "submission_round2.csv",index=False)
    np.savez_compressed(OUT / "test_predictions.npz",rally_uid=target.rally_uid.to_numpy(),action=probs[0],point=probs[1],server=probs[2],action_prediction=pred[0],point_prediction=pred[1])
    lines=["# 第二輪無洩漏訓練結果","","只用官方 train.csv 訓練及選模型，測試集僅用於最後推論。三個固定切點種子各自評分後取平均。","","| 開發集版本 | Action F1（19類） | Point F1 | 勝負 AUC | 總分 |","|---|---:|---:|---:|---:|"]
    for name, result in report.items():
        if "mean" in result:
            s=result["mean"];lines.append(f"| {name} | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} |")
    lines += ["","## 固定歷史監測集","","44 場、3,053 回合已在第一輪使用，以下數值作持續監測。模型與參數選擇只讀開發集分數。","",json.dumps({k:v for k,v in report.items() if k.startswith('historical')},ensure_ascii=False,indent=2),"","## 選定配置","","```json",json.dumps({"models":choices,"calibrate":use_rule},indent=2),"```","","每個外層折的校準資料按比賽從該折訓練資料另留 25%，產生校準機率的模型不接觸該批比賽。模型、融合與是否校準的最終選擇使用開發集，因此整體選擇仍有樂觀偏差。最終校準參數由開發集 seed11 OOF 擬合。三種切點種子共用同一套比賽分組，屬於切點穩定性檢查。"]
    (OUT / "實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    log("Completed clean_round2/submission_round2.csv")


if __name__ == "__main__":
    main()
