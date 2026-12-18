"""Train match-grouped, official-train-only experiments with nested action stacking."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "samson"))
from scripts.train_lgbm_baseline import build_prefix_dataset, add_prefix_features
from scripts.cv_splits import build_cv_splits

DATA = ROOT / "samson/AI CUP競賽資料集"
OUT = ROOT / "clean_experiments"
LABELS = ["y_actionId", "y_pointId", "y_serverGetPoint"]
ARGS = None


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def scores(frame, probabilities):
    a, p, s = probabilities
    fa = f1_score(frame[LABELS[0]], a.argmax(1), labels=list(range(19)), average="macro", zero_division=0)
    fp = f1_score(frame[LABELS[1]], p.argmax(1), labels=list(range(10)), average="macro", zero_division=0)
    auc = roc_auc_score(frame[LABELS[2]], s) if frame[LABELS[2]].nunique() == 2 else None
    return {"action_f1_19": float(fa), "action_f1_15": float(f1_score(frame[LABELS[0]], a.argmax(1), labels=list(range(15)), average="macro", zero_division=0)),
            "point_f1": float(fp), "server_auc": None if auc is None else float(auc),
            "overall": None if auc is None else float(.4 * fa + .4 * fp + .2 * auc)}


def inputs(frame, interaction=False):
    excluded = set(LABELS + ["match", "rally_uid", "target_strikeNumber", "fold", "seed"])
    x = frame[[c for c in frame.columns if c not in excluded]].copy()
    if interaction:
        for col in ["last1_actionId", "last1_spinId", "last1_pointId"]:
            x["phase_cross_" + col] = x["phase"] * 100 + x[col]
    return x


def sample(frame, mode):
    if mode == "single":
        selected = frame.index.intersection(SINGLE_INDEX)
        return frame.loc[selected], np.ones(len(selected))
    count = frame.groupby("rally_uid")["rally_uid"].transform("size").to_numpy()
    weights = 1.0 / count
    return frame, weights / weights.mean()


def fit_model(x, y, weights, name, n_classes):
    path = OUT / "models" / (name + ".joblib")
    if path.exists():
        return joblib.load(path)
    classes = np.unique(y)
    if len(classes) == 1:
        model = int(classes[0])
    else:
        class_weight = None
        if n_classes > 2:
            counts = np.bincount(np.asarray(y, dtype=int), weights=weights, minlength=n_classes)
            class_weight = {int(c): float(np.sqrt(weights.sum() / (n_classes * counts[c]))) for c in classes}
        model = lgb.LGBMClassifier(n_estimators=ARGS.trees, learning_rate=.035,
            num_leaves=31, min_child_samples=30, colsample_bytree=.9,
            reg_alpha=.05, reg_lambda=.2, random_state=20261115,
            class_weight=class_weight, n_jobs=ARGS.threads, verbosity=-1,
            deterministic=True, force_col_wise=True)
        model.fit(x, y, sample_weight=weights)
    temporary = path.with_suffix(".tmp")
    joblib.dump(model, temporary)
    temporary.replace(path)
    return model


def predict(model, x, n_classes):
    result = np.zeros((len(x), n_classes))
    if isinstance(model, int):
        result[:, model] = 1
    else:
        raw = model.predict_proba(x)
        result[:, model.classes_.astype(int)] = raw
    return result


def action_train(train, mode, recipe, name):
    chosen, weights = sample(train, mode)
    x = inputs(chosen, recipe in ("E2x", "E2"))
    global_model = fit_model(x, chosen[LABELS[0]], weights, name + "_global", 19)
    specialists = {}
    if recipe == "E2":
        for phase in (0, 1):
            mask = chosen.phase.to_numpy() == phase
            specialists[phase] = fit_model(x.loc[mask], chosen.loc[mask, LABELS[0]], weights[mask], name + f"_phase{phase}", 19)
    return global_model, specialists


def action_predict(models, valid, recipe):
    x = inputs(valid, recipe in ("E2x", "E2"))
    global_model, specialists = models
    result = predict(global_model, x, 19)
    for phase, model in specialists.items():
        mask = valid.phase.to_numpy() == phase
        if mask.any():
            result[mask] = .5 * result[mask] + .5 * predict(model, x.loc[mask], 19)
    return result


def base_predict(train, valid, mode, name):
    action = action_predict(action_train(train, mode, "base", name + "_a"), valid, "base")
    chosen, weights = sample(train, mode)
    x, xv = inputs(chosen), inputs(valid)
    point = predict(fit_model(x, chosen[LABELS[1]], weights, name + "_p", 10), xv, 10)
    server = predict(fit_model(x, chosen[LABELS[2]], weights, name + "_s", 2), xv, 2)[:, 1]
    return action, point, server


def chain_predict(train, valid, point_mode, action_mode, recipe, name):
    chosen, weights = sample(train, point_mode)
    action_oof = pd.DataFrame(index=chosen.index, columns=range(19), dtype=float)
    for inner, (tr, va) in enumerate(GroupKFold(3).split(train, groups=train.match)):
        inner_train, inner_valid = train.iloc[tr], train.iloc[va]
        assert set(inner_train.match).isdisjoint(inner_valid.match)
        wanted = inner_valid.loc[inner_valid.index.intersection(chosen.index)]
        models = action_train(inner_train, action_mode, recipe, name + f"_inner{inner}")
        action_oof.loc[wanted.index] = action_predict(models, wanted, recipe)
    assert action_oof.notna().all().all()
    full = action_train(train, action_mode, recipe, name + "_outer")
    xa, xv = inputs(chosen), inputs(valid)
    for c in range(19):
        xa[f"pred_action_{c}"] = action_oof[c]
    action_valid = action_predict(full, valid, recipe)
    for c in range(19):
        xv[f"pred_action_{c}"] = action_valid[:, c]
    model = fit_model(xa, chosen[LABELS[1]], weights, name + "_chain_p", 10)
    return action_valid, predict(model, xv, 10)


def save_predictions(name, frame, probabilities):
    a, p, s = probabilities
    np.savez_compressed(OUT / (name + ".npz"), row_index=frame.index.to_numpy(),
        rally_uid=frame.rally_uid.to_numpy(), prefix_len=frame.prefix_len.to_numpy(),
        action_probs=a, point_probs=p, server_prob=s)


def report(name, valid, probs, summary):
    value = scores(valid, probs)
    value["by_prefix"] = {}
    for label, mask in [("1", valid.prefix_len == 1), ("2", valid.prefix_len == 2), ("3-5", valid.prefix_len.between(3, 5)), ("6+", valid.prefix_len >= 6)]:
        if mask.any():
            value["by_prefix"][label] = {"n": int(mask.sum()), **scores(valid.loc[mask], tuple(p[mask.to_numpy()] for p in probs))}
    value["action_per_class"] = f1_score(valid[LABELS[0]], probs[0].argmax(1), labels=list(range(19)), average=None, zero_division=0).tolist()
    value["point_per_class"] = f1_score(valid[LABELS[1]], probs[1].argmax(1), labels=list(range(10)), average=None, zero_division=0).tolist()
    summary[name] = value
    write_json(OUT / "scores.json", summary)
    save_predictions(name, valid, probs)
    print(name, scores(valid, probs), flush=True)


def main():
    global ARGS, SINGLE_INDEX
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=240)
    parser.add_argument("--threads", type=int, default=6)
    ARGS = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    raw_path = DATA / "train.csv"
    manifest = {"train_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
        "trees": ARGS.trees, "threads": ARGS.threads, "split_seed": 20261115, "cut_seed": 11,
        "training_source": str(raw_path), "inner_folds": 3, "outer_folds": 5}
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Configuration changed; use a new output directory before reusing caches")
    write_json(manifest_path, manifest)
    raw = pd.read_csv(raw_path)
    rally = raw.groupby("rally_uid", sort=False).agg(match=("match", "first")).reset_index()
    dev_ids, hold_ids = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=20261115).split(rally, groups=rally.match))
    hold_matches = set(rally.iloc[hold_ids].match.astype(int))
    dev_raw = raw.loc[~raw.match.isin(hold_matches)]
    dev_meta = build_cv_splits(dev_raw, seeds=(11,), n_folds=5)
    all_meta = build_cv_splits(raw, seeds=(11,), n_folds=5)
    selected = all_meta.set_index("rally_uid").cut_strikeNumber
    feature_path = OUT / "prefix_features.parquet"
    if not feature_path.exists():
        print("Building prefix features from official train only", flush=True)
        build_prefix_dataset(raw).to_parquet(feature_path, index=False)
    frame = pd.read_parquet(feature_path)
    assert len(frame) == 69712 and not frame.duplicated(["rally_uid", "target_strikeNumber"]).any()
    SINGLE_INDEX = frame.index[frame.target_strikeNumber == frame.rally_uid.map(selected)]
    # Feature construction is stateless per prefix; fitting happens after match splitting.
    dev = frame.loc[~frame.match.isin(hold_matches)]
    hold = frame.loc[frame.match.isin(hold_matches) & frame.index.isin(SINGLE_INDEX)]
    valid = dev.loc[dev.index.isin(SINGLE_INDEX)]
    fold_map = dev_meta.set_index("rally_uid").fold
    assert set(dev.match).isdisjoint(hold.match)
    valid.assign(fold=valid.rally_uid.map(fold_map)).to_csv(OUT / "validation_samples.csv", index_label="row_index")
    hold.to_csv(OUT / "holdout_samples.csv", index_label="row_index")
    write_json(OUT / "split.json", {"holdout_matches": sorted(hold_matches), "development_matches": sorted(map(int, dev.match.unique())), "development_rallies": len(valid), "holdout_rallies": len(hold)})
    fold_results = {}
    predictions = {}
    summary = {}
    for name, mode in [("B0", "single"), ("E1", "all")]:
        probs = (np.zeros((len(valid), 19)), np.zeros((len(valid), 10)), np.zeros(len(valid)))
        fold_results[name] = []
        for fold in range(5):
            mask = valid.rally_uid.map(fold_map).to_numpy() == fold
            test_fold = valid.loc[mask]
            train = dev.loc[dev.rally_uid.map(fold_map) != fold]
            assert set(train.match).isdisjoint(test_fold.match)
            result = base_predict(train, test_fold, mode, f"{name}_fold{fold}")
            for out, p in zip(probs, result):
                out[mask] = p
            fold_results[name].append(scores(test_fold, result))
            print(f"{name} fold {fold} done", flush=True)
        predictions[name] = probs
        report(name, valid, probs, summary)
    base = max(("B0", "E1"), key=lambda n: summary[n]["overall"])
    base_mode = "single" if base == "B0" else "all"
    for recipe in ("E2x", "E2"):
        a = np.zeros((len(valid), 19))
        fold_results[recipe] = []
        for fold in range(5):
            mask = valid.rally_uid.map(fold_map).to_numpy() == fold
            train = dev.loc[dev.rally_uid.map(fold_map) != fold]
            models = action_train(train, base_mode, recipe, f"{recipe}_fold{fold}")
            a[mask] = action_predict(models, valid.loc[mask], recipe)
            fold_results[recipe].append(scores(valid.loc[mask], (a[mask], predictions[base][1][mask], predictions[base][2][mask])))
        predictions[recipe] = (a, predictions[base][1], predictions[base][2])
        report(recipe, valid, predictions[recipe], summary)
    best_action = max(predictions, key=lambda n: summary[n]["action_f1_19"])
    action_mode = ("single" if best_action == "B0" else "all") if best_action in ("B0", "E1") else base_mode
    recipe = best_action if best_action in ("E2x", "E2") else "base"
    best_point = max(("B0", "E1"), key=lambda n: summary[n]["point_f1"])
    point_mode = "single" if best_point == "B0" else "all"
    best_server = max(("B0", "E1"), key=lambda n: summary[n]["server_auc"])
    chain_p = np.zeros((len(valid), 10))
    fold_results["E3"] = []
    for fold in range(5):
        mask = valid.rally_uid.map(fold_map).to_numpy() == fold
        train = dev.loc[dev.rally_uid.map(fold_map) != fold]
        _, chain_p[mask] = chain_predict(train, valid.loc[mask], point_mode, action_mode, recipe, f"E3_fold{fold}")
        fold_results["E3"].append(scores(valid.loc[mask], (predictions[best_action][0][mask], chain_p[mask], predictions[best_server][2][mask])))
        print(f"E3 nested fold {fold} done", flush=True)
    predictions["E3"] = (predictions[best_action][0], chain_p, predictions[best_server][2])
    report("E3", valid, predictions["E3"], summary)
    write_json(OUT / "fold_scores.json", fold_results)
    use_chain = summary["E3"]["point_f1"] > summary[best_point]["point_f1"]
    selection = {"action": best_action, "action_mode": action_mode, "action_recipe": recipe,
        "point_control": best_point, "use_chain": use_chain, "server": best_server, "expert_base": base}
    write_json(OUT / "selection.json", selection)
    champion = (predictions[best_action][0], chain_p if use_chain else predictions[best_point][1], predictions[best_server][2])
    report("selected", valid, champion, summary)
    # Paired cluster bootstrap resamples complete matches, retaining all their rallies.
    rng = np.random.default_rng(20261115)
    clusters = [np.flatnonzero(valid.match.to_numpy() == m) for m in valid.match.unique()]
    delta = []
    for _ in range(300):
        positions = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        sampled = valid.iloc[positions]
        a = scores(sampled, tuple(p[positions] for p in champion))["overall"]
        b = scores(sampled, tuple(p[positions] for p in predictions["B0"]))["overall"]
        if a is not None and b is not None:
            delta.append(a - b)
    write_json(OUT / "bootstrap.json", {"resamples": len(delta), "selected_minus_B0_95_interval": np.quantile(delta, [.025, .975]).tolist(), "selection_performed_on_same_development_data": True})
    def selected_predict(train, target, tag):
        _, point, _ = base_predict(train, target, point_mode, tag + "_pointcontrol")
        server_mode = "single" if best_server == "B0" else "all"
        _, _, server = base_predict(train, target, server_mode, tag + "_servercontrol")
        if use_chain:
            action, point = chain_predict(train, target, point_mode, action_mode, recipe, tag + "_chain")
        else:
            action = action_predict(action_train(train, action_mode, recipe, tag + "_action"), target, recipe)
        return action, point, server
    baseline_hold = base_predict(dev, hold, "single", "hold_B0")
    chosen_hold = selected_predict(dev, hold, "hold_selected")
    report("holdout_B0", hold, baseline_hold, summary)
    report("holdout_selected", hold, chosen_hold, summary)
    # Test data is first read after development selection and holdout scoring.
    test = pd.read_csv(DATA / "test_new.csv")
    rows = []
    for _, group in test.groupby("rally_uid", sort=False):
        rows.append(add_prefix_features(group, int(group.strikeNumber.max()) + 1))
    target = pd.DataFrame(rows)
    result = selected_predict(frame, target, "final")
    save_predictions("test_selected", target, result)
    submission = pd.DataFrame({"rally_uid": target.rally_uid, "actionId": result[0].argmax(1), "pointId": result[1].argmax(1), "serverGetPoint": result[2]})
    assert len(submission) == 1845 and submission.rally_uid.is_unique and not submission.isna().any().any()
    assert submission.serverGetPoint.between(0, 1).all()
    assert submission.rally_uid.tolist() == test.rally_uid.drop_duplicates().tolist()
    submission.to_csv(OUT / "submission_clean.csv", index=False)
    lines = ["# 無洩漏訓練第一輪結果", "", "訓練與模型選擇只使用官方 train.csv。保留完整比賽作最後確認。", "", "| 版本 | Action F1（19類） | Point F1 | 勝負 AUC | 總分 |", "|---|---:|---:|---:|---:|"]
    for name, item in summary.items():
        lines.append(f"| {name} | {item['action_f1_19']:.6f} | {item['point_f1']:.6f} | {item['server_auc']:.6f} | {item['overall']:.6f} |")
    lines += ["", "選定配置", "", "```json", json.dumps(selection, indent=2), "```", "", "本輪固定一個切點種子、240棵樹、五折外層與三折內層；未調類別門檻。開發集 bootstrap 區間未校正模型選擇效應。保留比賽分數用於獨立確認，正式重訓沿用開發集選定配置。", "", "E2x 是新增階段交互特徵，E2 再加入接發與第三拍專家。E3 的動作與勝負沿用已選模型，落點須與 selection.json 的 point_control 比較。", "", "原始資料雜湊、環境及參數見 manifest.json，各折、類別、前綴切片分數與配對比較區間均存於本資料夾。"]
    (OUT / "實驗結果.md").write_text("\n".join(lines), encoding="utf-8")
    print("Completed clean_experiments/submission_clean.csv", flush=True)


if __name__ == "__main__":
    main()
