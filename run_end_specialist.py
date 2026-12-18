"""Train paired binary next-stroke-ending models and compare outcome corrections."""
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import evaluate_point_outcome_update as prior
import run_point_upgrades as experiment

ROOT = experiment.ROOT
OUT = ROOT / "end_specialist"
SHARES = [0., .5, 1.]


def log(message):
    print(message, flush=True)
    with (OUT / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def inputs(frame, names, kind):
    x = frame[names].astype(float).copy()
    if kind == "conditioned":
        assert frame.known_server_outcome.isin([0, 1]).all()
        x["known_server_outcome"] = frame.known_server_outcome.to_numpy(float)
    return x


def fit(frame, names, kind, tag):
    path = OUT / f"{tag}_{kind}.joblib"
    if path.exists():
        return joblib.load(path)
    model = lgb.LGBMClassifier(objective="binary", n_estimators=240, learning_rate=.035,
        num_leaves=31, min_child_samples=30, colsample_bytree=.9,
        reg_alpha=.05, reg_lambda=.2, n_jobs=6, verbosity=-1,
        random_state=3026, deterministic=True, force_col_wise=True)
    model.fit(inputs(frame, names, kind), frame.y_pointId.eq(0).astype(int))
    temporary = path.with_suffix(".tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)
    return model


def probability(model, frame, names, kind):
    return model.predict_proba(inputs(frame, names, kind))[:, list(model.classes_).index(1)]


def predict(components, config, multi, binary, known, share):
    base = experiment.base
    core = base.mixture([components[key + "_1"] for key in ("d", "e", "s")], config)
    p = core[known]
    old_shift = (logit(multi["conditioned"][known, 0].clip(1e-7, 1-1e-7)) -
                 logit(multi["control"][known, 0].clip(1e-7, 1-1e-7)))
    new_shift = (logit(binary["conditioned"][known].clip(1e-7, 1-1e-7)) -
                 logit(binary["control"][known].clip(1e-7, 1-1e-7)))
    shift = (1-share)*old_shift + share*new_shift
    end = expit(logit(p[:, 0].clip(1e-7, 1-1e-7)) + shift)
    core[known] = np.column_stack([end, (1-end[:, None])*base.norm(p[:, 1:])])
    cfg = {"weights": [1., 0., 0.], "rule": config["rule"]}
    return base.finish_block([core]*3, cfg, components["dl_1"], components["ml_1"],
        components["sam_1"], components["sam_pred_1"], 1, "hard").argmax(1)


def main():
    OUT.mkdir(exist_ok=True)
    data = experiment.prepare()
    frame, names = data["frame"], data["names"]
    sources = [Path(__file__), ROOT/"evaluate_point_outcome_update.py", ROOT/"run_point_upgrades.py",
        ROOT/"point_upgrades/manifest.json", ROOT/"point_upgrades/oof.npz", ROOT/"point_upgrades/test_raw.npz",
        ROOT/"clean_recipe_postcal/oof_components.npz", ROOT/"clean_recipe_postcal/test_components.npz",
        ROOT/"clean_recipe/original_point_diagnostic.json", ROOT/"point_outcome_update/submission_outcome_update.csv"]
    manifest = {"source_sha256": {str(p.relative_to(ROOT)):experiment.sha(p) for p in sources},
        "feature_source_sha256": experiment.read(ROOT/"point_upgrades/manifest.json")["sha256"],
        "shares": SHARES, "trees": 240, "leaves": 31, "lr": .035, "class_weight": None,
        "seed": 3026, "known_outcome_policy": "Outcome available only for verified 1236 test rallies",
        "warning": "Known-outcome conditional evaluation; recipe DQL upstream dependence remains"}
    if (OUT/"manifest.json").exists():
        assert experiment.read(OUT/"manifest.json") == manifest
    experiment.save(OUT/"manifest.json", manifest)
    oof = {kind:np.zeros(len(frame)) for kind in ("control", "conditioned")}
    hashes = {}
    for fold, (tr, va) in enumerate(data["splits"]):
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
        for kind in oof:
            log(f"Train end specialist {kind}, fold {fold+1}/5")
            model = fit(frame.iloc[tr], names, kind, f"fold{fold}")
            oof[kind][va] = probability(model, frame.iloc[va], names, kind)
            path = OUT/f"fold{fold}_{kind}.joblib"
            reloaded = joblib.load(path)
            sample = va[::67]
            assert np.allclose(probability(reloaded, frame.iloc[sample], names, kind), oof[kind][sample], rtol=0, atol=1e-15)
            hashes[str(path.relative_to(ROOT))] = experiment.sha(path)
    np.savez_compressed(OUT/"oof.npz", rally_uid=frame.rally_uid, prefix_len=frame.prefix_len, **oof)
    binary_scores = {}
    for kind, p in oof.items():
        scores = []
        for seed in (11, 22, 33):
            mask = frame.seed.eq(seed).to_numpy()
            w = experiment.base.weights(frame.loc[mask, "prefix_len"].to_numpy(), data["dist"])
            y = frame.loc[mask, "y_pointId"].eq(0).to_numpy(int)
            scores.append({"auc":float(roc_auc_score(y, p[mask], sample_weight=w)),
                           "brier":float(brier_score_loss(y, p[mask], sample_weight=w))})
        binary_scores[kind] = scores
    components = np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
    vi = components["v2_index"]
    common = frame.iloc[vi].reset_index(drop=True)
    multi = np.load(ROOT/"point_upgrades/oof.npz")
    config = experiment.read(ROOT/"clean_recipe/original_point_diagnostic.json")
    pred = {str(share):np.zeros(len(common), int) for share in SHARES}
    groups = list(GroupKFold(2).split(common, groups=common.match))
    for fold, (_, va) in enumerate(groups):
        c = {key:components[key][va] for key in components.files if key.endswith("_1")}
        m = {kind:multi[kind][vi[va]] for kind in oof}
        b = {kind:p[vi[va]] for kind, p in oof.items()}
        for share in SHARES:
            pred[str(share)][va] = predict(c, config["outer_configs"][str(fold)], m, b, data["known_mask"][vi[va]], share)
    y = common.y_pointId.to_numpy(int)
    w = experiment.base.weights(common.prefix_len.to_numpy(), data["dist"])
    scores = {name:experiment.base.wf1(y,p,w,10) for name,p in pred.items()}
    assert abs(scores["0.0"]-experiment.read(ROOT/"point_outcome_update/scores.json")["scores"]["end_full"]) < 1e-12
    selected = max(scores, key=scores.get)
    cross = np.zeros(len(common), int)
    picks = []
    for tr, va in groups:
        pick = max(pred, key=lambda name:experiment.base.wf1(y[tr],pred[name][tr],w[tr],10))
        picks.append(pick)
        cross[va] = pred[pick][va]
    pred["cross_selected"] = cross
    intervals = experiment.match_ci(common,y,pred,[w],"0.0",216068)
    summary = {"scores":scores, "selected_share":selected, "fold_choices":picks,
        "cross_selected_wf1":experiment.base.wf1(y,cross,w,10), "paired_gain_vs_previous":intervals,
        "end_binary_metrics":binary_scores, "warning":manifest["warning"]}
    log(f"Specialist comparison {summary}")
    np.savez_compressed(OUT/"recipe_predictions.npz", v2_index=vi, **pred)
    full = {}
    target, known = data["target"], data["known_test"]
    for kind in oof:
        log(f"Train full end specialist {kind}")
        model = fit(frame, names, kind, "final")
        p = np.zeros(len(target))
        rows = known if kind == "conditioned" else np.ones(len(target), bool)
        p[rows] = probability(model,target.loc[rows],names,kind)
        path = OUT/f"final_{kind}.joblib"
        assert np.allclose(probability(joblib.load(path),target.loc[rows],names,kind),p[rows],rtol=0,atol=1e-15)
        full[kind] = p
        hashes[str(path.relative_to(ROOT))] = experiment.sha(path)
    np.savez_compressed(OUT/"test_raw.npz", rally_uid=target.rally_uid, known=known, **full)
    tc = np.load(ROOT/"clean_recipe_postcal/test_components.npz")
    tm = np.load(ROOT/"point_upgrades/test_raw.npz")
    assert np.array_equal(tc["rally_uid"],target.rally_uid) and np.array_equal(tm["rally_uid"],target.rally_uid)
    baseline = pd.read_csv(ROOT/"point_outcome_update/submission_outcome_update.csv",float_precision="round_trip").set_index("rally_uid")
    aligned = baseline.loc[target.rally_uid]
    assert np.array_equal(predict(tc,config["deployment"],tm,full,known,0.),aligned.pointId)
    point = predict(tc,config["deployment"],tm,full,known,float(selected))
    assert np.array_equal(point[~known],aligned.pointId.to_numpy()[~known])
    output = aligned.assign(pointId=point).loc[baseline.index]
    path = OUT/"submission_end_specialist.csv"
    output.to_csv(path,lineterminator="\n")
    check = pd.read_csv(path,float_precision="round_trip").set_index("rally_uid")
    pd.testing.assert_frame_equal(check,output,check_exact=True)
    assert len(check)==1845 and check.index.is_unique and not check.isna().any().any()
    for column in ("actionId","serverGetPoint"):
        assert np.array_equal(check[column],baseline[column])
    summary["changes_vs_previous"] = int(output.pointId.ne(baseline.pointId).sum())
    summary["candidate_sha256"] = experiment.sha(path)
    experiment.save(OUT/"scores.json",summary)
    experiment.save(OUT/"verification.json",{"status":"PASS","model_count":len(hashes),
        "checkpoint_sha256":hashes,"unknown_609_points_unchanged":True,
        "candidate_readback_exact":True,"baseline_reproduced":True,"rows":1845})
    lines = ["# 下一拍回合結束專家訓練結果", "",
        "本輪訓練兩組二元 LightGBM，分別使用 193 個前綴特徵，以及另加已確認勝負條件的 194 欄。標籤為下一拍 pointId 是否等於 0，五折依整場比賽分組，每組另訓練全量模型，共 12 個模型。固定 240 樹、31 葉、lr=0.035，使用未加類別權重的 binary log loss。", "",
        "由有勝負條件與無勝負條件模型的 log-odds 差更新原落點分布的落點 0 機率，非零落點的相對比例沿用原機率。比較二元訊號占修正量 0%、50%、100%，兩折決策層在各自訓練半部選比例。", "",
        "| 二元專家占比 | 本地落點 F1 診斷 |", "|---|---:|"]
    for name,value in scores.items():
        lines.append(f"| {float(name):.0%} | {value:.6f} |")
    lines += ["",f"兩折選擇為 {picks}，交叉選擇 F1 為 {summary['cross_selected_wf1']:.6f}，部署選擇為 {float(selected):.0%}。相對前一輪的提交改變 {summary['changes_vs_previous']} 筆落點。",
        "", "已重新載入 12 個權重核對預測，重建前一輪提交，並檢查 1,845 筆輸出及已知答案的作用範圍。來源、權重雜湊和核對結果保存在 manifest.json、verification.json。",
        "", "已知勝負條件的評估是在真實勝負可用的情境下進行。配方診斷仍沿用有上游 hidden 驗證相依的 DQL point，開發資料也被多輪使用，因此線上效果需要實際提交確認。609 個未知勝負回合沿用既有預測。"]
    (OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    log(f"Completed end specialist training and audit: {summary}")


if __name__ == "__main__":
    main()
