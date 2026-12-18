"""Reproduce all five experiments, select a development-only combination and write the report."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

import run_clean_method_suite as run


def check_probs(probs):
    assert all(np.isfinite(v).all() and (v>=0).all() and (v<=1.00001).all() for v in probs)
    assert all(np.allclose(v.sum(1),1,atol=1e-5) for v in probs[:2])


def submission(meta,probs,test):
    a,p = run.joint.decisions(probs,run.joint.read(run.joint.R2/"deployment_rules.json"))
    df = pd.DataFrame({"rally_uid":meta.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    return df.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()


def main():
    torch.set_num_threads(3)
    j = run.joint
    manifest = j.read(run.OUT/"manifest.json")
    assert manifest["driver_sha256"]==hashlib.sha256((run.ROOT/"run_clean_method_suite.py").read_bytes()).hexdigest()
    assert manifest["models_sha256"]==hashlib.sha256((run.ROOT/"clean_method_models.py").read_bytes()).hexdigest()
    assert manifest["train_sha256"]==hashlib.sha256((run.ref.first.DATA/"train.csv").read_bytes()).hexdigest()
    raw = pd.read_csv(run.ref.first.DATA/"train.csv")
    x,meta,y,w = j.encode(raw,True)
    valid = pd.read_parquet(j.R2/"validation_samples.parquet")
    index = pd.MultiIndex.from_frame(meta[["rally_uid","target_strikeNumber"]])
    v = index.get_indexer(pd.MultiIndex.from_frame(valid[["rally_uid","target_strikeNumber"]]))
    foldmap = pd.read_csv(run.ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    folds = meta.rally_uid.map(foldmap).fillna(-1).to_numpy()
    vf = folds[v]
    assert np.array_equal(y[v,:3].numpy(),valid[run.ref.LABELS].to_numpy())
    hold = pd.read_csv(run.ROOT/"clean_experiments/holdout_samples.csv")
    assert set(hold.y_actionId.unique())<=set(range(15))
    test = pd.read_csv(run.ref.first.DATA/"test_new.csv")
    xt,tm = j.encode(test,False)
    bz = np.load(run.ROOT/"clean_fttoken/selected_oof.npz")
    bt = np.load(run.ROOT/"clean_fttoken/test_predictions.npz")
    bm = np.load(run.ROOT/"clean_fttoken/monitor_predictions.npz")
    baseline = [bz[k] for k in run.ref.NAMES]
    baseline_dec = [bz[k+"_prediction"] for k in run.ref.NAMES[:2]]
    entries = {"baseline":{"oof":baseline,"decision":baseline_dec,
        "test":[bt[k] for k in run.ref.NAMES],"monitor":[bm[k] for k in run.ref.NAMES],
        "scores":j.read(run.ROOT/"clean_fttoken/scores.json")}}
    frame = pd.read_parquet(run.ROOT/"clean_experiments/prefix_features.parquet")
    frame["row_index"] = frame.index
    frame = frame.merge(pd.read_parquet(j.R2/"extra_features.parquet"),
        on=["rally_uid","target_strikeNumber"],validate="one_to_one").set_index("row_index").sort_index()
    replay_target = None
    for stage in run.STAGES:
        d = run.OUT/stage
        saved = np.load(d/"selected_oof.npz")
        net = np.load(d/"raw_oof.npz")
        tp = np.load(d/"test_predictions.npz")
        raw_test = np.load(d/"raw_test.npz")
        mp = np.load(d/"monitor_predictions.npz")
        assert np.array_equal(saved["row_index"],valid.index) and np.array_equal(net["row_index"],valid.index)
        assert np.array_equal(tp["rally_uid"],tm.rally_uid) and np.array_equal(raw_test["rally_uid"],tm.rally_uid)
        for z in (saved,net,tp,raw_test,mp):
            check_probs([z[k] for k in run.ref.NAMES])
        raw_probabilities = [net[k] for k in run.ref.NAMES]
        raw_decisions = [np.zeros(len(valid),int) for _ in range(2)]
        rules = j.read(j.R2/"outer_calibration_rules.json")
        for fold in range(5):
            mask = vf==fold
            for dest,pred in zip(raw_decisions,j.decisions([p[mask] for p in raw_probabilities],rules[str(fold)])):
                dest[mask] = pred
        standalone = run.ref.seed_scores(valid,raw_probabilities,raw_decisions)
        run.save(d/"standalone_scores.json",standalone)
        if stage!="stacking":
            for fold in range(5):
                model = run.load_model(stage,f"fold{fold}")
                train = (folds>=0)&(folds!=fold)
                expected = torch.zeros(len(model.seen),dtype=torch.bool)
                expected[x[1][j.ids(train)].unique()] = True
                assert torch.equal(model.seen,expected)
                assert set(meta.loc[train,"match"]).isdisjoint(valid.loc[vf==fold,"match"])
                positions = np.flatnonzero(vf==fold)[::61]
                p,_,_ = run.neural_raw(model,x,torch.tensor(v[positions]))
                assert all(np.allclose(p[t],net[k][positions],rtol=1e-5,atol=2e-6) for t,k in enumerate(run.ref.NAMES))
            for tag,train in (("monitor",folds>=0),("final",np.ones(len(folds),dtype=bool))):
                model = run.load_model(stage,tag)
                expected = torch.zeros(len(model.seen),dtype=torch.bool)
                expected[x[1][j.ids(train)].unique()] = True
                assert torch.equal(model.seen,expected)
            p,_,_ = run.neural_raw(run.load_model(stage,"final"),xt,torch.arange(len(tm)))
        else:
            if replay_target is None:
                replay_target = pd.DataFrame([{**run.ref.first.add_prefix_features(g.sort_values("strikeNumber"),int(g.strikeNumber.max())+1),
                    **run.ref.displacement_features(g.sort_values("strikeNumber")),**run.ref.ngram_features(g.sort_values("strikeNumber"))}
                    for _,g in test.groupby("rally_uid",sort=False)]).set_index("rally_uid").loc[tm.rally_uid].reset_index().copy()
            for fold in range(5):
                positions = np.flatnonzero(vf==fold)[::61]
                target = frame.loc[valid.index[positions]]
                development = frame.loc[frame.rally_uid.isin(foldmap.index)]
                outer_train = development.loc[development.rally_uid.map(foldmap)!=fold]
                tr,ca = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=20261116).split(outer_train,groups=outer_train.match))
                inner = outer_train.iloc[tr]
                calibration = valid.loc[valid.match.isin(outer_train.iloc[ca].match.unique())&valid.seed_11]
                assert set(inner.match).isdisjoint(calibration.match)
                assert set(outer_train.match).isdisjoint(target.match)
                for task in range(2):
                    for name in ("enriched_lgb","enriched_extra"):
                        path = d/f"calibration{fold}_{name}_{task}.joblib"
                        if path.exists():
                            cloned = joblib.load(path)
                            weight = run.ref.weights(inner)
                            labels = inner[run.ref.LABELS[task]].to_numpy()
                            counts = np.bincount(labels,weights=weight,minlength=run.SIZES[task])
                            expected = {int(c):float(np.sqrt(weight.sum()/(run.SIZES[task]*counts[c]))) for c in np.unique(labels)}
                            assert cloned.class_weight==expected
                for t in range(3):
                    model = joblib.load(d/f"outer{fold}_meta{t}.joblib")
                    assert model.named_steps["standardscaler"].n_samples_seen_==len(calibration)
                    p = run.meta_predict(model,run.base_predictions(target,f"outer{fold}",t),t)
                    assert np.allclose(p,net[run.ref.NAMES[t]][positions],rtol=1e-5,atol=1e-6)
            p = [run.meta_predict(joblib.load(d/f"deployment_meta{t}.joblib"),
                 run.base_predictions(replay_target,"final",t),t) for t in range(3)]
        assert all(np.allclose(p[t],raw_test[k],rtol=1e-5,atol=2e-6) for t,k in enumerate(run.ref.NAMES))
        fractions = j.read(d/"selection.json")
        mixed = [(1-fractions[k])*bt[k]+fractions[k]*p[t] for t,k in enumerate(run.ref.NAMES)]
        assert all(np.allclose(mixed[t],tp[k],rtol=1e-5,atol=2e-6) for t,k in enumerate(run.ref.NAMES))
        pd.testing.assert_frame_equal(submission(tm,mixed,test),pd.read_csv(d/f"submission_{stage}.csv"),check_exact=False,rtol=1e-5,atol=2e-6)
        entries[stage] = {"oof":[saved[k] for k in run.ref.NAMES],
            "decision":[saved[k+"_prediction"] for k in run.ref.NAMES[:2]],
            "test":[tp[k] for k in run.ref.NAMES],"monitor":[mp[k] for k in run.ref.NAMES],
            "scores":j.read(d/"scores.json"),"standalone_scores":standalone}
        audit = j.read(d/"verification.json")
        audit.update({"outer_checkpoint_forecasts_reproduced":True,"final_forecasts_reproduced":True,
            "development_paired_bootstrap_95pct":run.paired_interval(valid,baseline,entries[stage]["oof"],
                                                                  baseline_dec,entries[stage]["decision"]),
            "checkpoint_sha256":{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in d.glob("*.pt")}})
        run.save(d/"verification.json",audit)
        print(f"Audited {stage}",flush=True)
    keys = ["action_f1_19","point_f1","server_auc"]
    choice = {k:max(entries,key=lambda name:entries[name]["scores"]["development"]["selected"]["mean"][k]) for k in keys}
    selected = [entries[choice[k]]["oof"][t] for t,k in enumerate(keys)]
    decisions = [entries[choice[k]]["decision"][t] for t,k in enumerate(keys[:2])]
    dev = run.ref.seed_scores(valid,selected,decisions)
    # Freeze the complete per-task choice before evaluating historical monitoring.
    directory = run.OUT/"combined"
    directory.mkdir(exist_ok=True)
    run.save(directory/"selection.json",choice)
    monitor = [entries[choice[k]]["monitor"][t] for t,k in enumerate(keys)]
    mpred = j.decisions(monitor,j.read(j.R2/"deployment_rules.json"))
    monitor_score = run.ref.evaluate(hold,monitor,mpred)
    final = [entries[choice[k]]["test"][t] for t,k in enumerate(keys)]
    check_probs(final)
    out = submission(tm,final,test)
    assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
    out.to_csv(directory/"submission_combined.csv",index=False,lineterminator="\n")
    np.savez_compressed(directory/"test_predictions.npz",rally_uid=tm.rally_uid,**dict(zip(run.ref.NAMES,final)))
    np.savez_compressed(directory/"selected_oof.npz",row_index=valid.index,**dict(zip(run.ref.NAMES,selected)),
                        action_prediction=decisions[0],point_prediction=decisions[1])
    combined_ci = run.paired_interval(valid,baseline,selected,baseline_dec,decisions)
    run.save(directory/"scores.json",{"development":dev,"historical_monitor_selected":monitor_score,
                                       "development_bootstrap_95pct":combined_ci})
    baseline_score = entries["baseline"]["scores"]["historical_monitor_selected"]
    baseline_dev = entries["baseline"]["scores"]["development"]["selected"]["mean"]["overall"]
    eligible = {"../clean_fttoken/submission_fttoken.csv":baseline_dev}
    for stage in run.STAGES:
        score = entries[stage]["scores"]
        development = score["development"]["selected"]["mean"]["overall"]
        monitoring = score["historical_monitor_selected"]["overall"]
        if development>baseline_dev and monitoring>baseline_score["overall"]:
            eligible[f"{stage}/submission_{stage}.csv"] = development
    if dev["mean"]["overall"]>baseline_dev and monitor_score["overall"]>baseline_score["overall"]:
        eligible["combined/submission_combined.csv"] = dev["mean"]["overall"]
    recommendation = max(eligible,key=eligible.get)
    run.save(run.OUT/"recommendation.json",{"primary":recommendation,"development_task_choice":choice,
        "retention_rule":"Keep candidates that improve both development and historical monitoring, then rank by development",
        "note":"candidate composition selected on development; historical monitoring is reused and affects retention"})
    lines = ["# 五種無洩漏方法完整比較","",
        "已依序完成 interaction-FM、學習式 stacking、HGT-lite、LSTM＋RelGAT 雙分支及多教師三層蒸餾。全部只用官方訓練集，沿用五折完整比賽分組、三組切點與固定 19 類動作 Macro-F1。每個神經模型固定 16 個週期、種子 27123。每回合訓練總權重相等，動作與落點使用平方根逆頻率類別權重。基準是上一輪 FT-token 融合版。",
        "","| 方法 | 開發動作 F1 | 開發落點 F1 | 開發 AUC | 開發總分 | 歷史監測總分 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name,e in entries.items():
        s = e["scores"]["development"]["selected"]["mean"]
        m = e["scores"]["historical_monitor_selected"]
        lines.append(f"| {name} | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} | {m['overall']:.6f} |")
        if "standalone_scores" in e:
            raw_score = e["standalone_scores"]["mean"]
            lines.append(f"| {name} 單獨 | {raw_score['action_f1_19']:.6f} | {raw_score['point_f1']:.6f} | {raw_score['server_auc']:.6f} | {raw_score['overall']:.6f} | — |")
    s = dev["mean"]
    lines.append(f"| 開發集逐任務組合 | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} | {monitor_score['overall']:.6f} |")
    lines += ["",f"逐任務組合選中 {choice}。開發集配對完整比賽重抽樣 300 次，總分增益的 95% 百分位區間為 {combined_ci[0]:+.6f} 至 {combined_ci[1]:+.6f}。主要保留檔為 {recommendation}。保留規則為開發與歷史監測兩者都提高，再從通過者選開發總分最高的候選，否則沿用基準。歷史監測因此也參與保留決策。",
        "","## 方法與資料邊界","",
        "這些是適合目前 CPU 的精簡改編。FM 與 HGT-lite 使用七個擊球特徵、兩個球員與比分上下文的十個節點；每種擊球特徵包含發球和最近六拍的固定位置。FM 用特徵嵌入的成對乘積補充非線性模型。HGT-lite 使用節點專屬 Q/K/V 投影及特徵、球員、比分類型間的關係偏置，做兩層異質注意力。",
        "","LSTM＋RelGAT 先將可見發球和最近六拍去除重複、按時間排序。LSTM 分支預測動作與落點，RelGAT 分支預測勝負。圖邊區分自己、同球員、對手及發球來源，只容許使用當前或更早的觀測。較早於這些固定位置的中間擊球不進入本輪精簡模型。球員身分以 30% 機率隨機隱藏。",
        "","Stacking 使用 LightGBM、CatBoost、ExtraTrees 的機率，以 log-probability／logit 為輸入，訓練 C=0.1 的邏輯迴歸。標準化只擬合 meta 訓練列。每個外層訓練集先保留 25% 完整比賽作 meta 訓練，產生這些機率的基模型只使用其餘比賽。外層驗證使用該外層訓練範圍的完整基模型。沿用第二輪可用的內層基模型，缺少的基模型另行重訓，類別權重依各自內層訓練列重算。部署 meta 模型用開發集 seed11 的折外機率訓練，部署基模型由全部官方訓練集擬合。這是保留集 blending 與部署 OOF stacking 的改編，包含兩層比賽隔離。",
        "","蒸餾使用本輪 FM、HGT-lite 與雙分支三個教師，教師與學生在每個外層使用完全相同的訓練比賽。教師在學生訓練列上的輸出作標準蒸餾監督。三項為溫度 2 的機率蒸餾、各教師獨立投影的正規化特徵 MSE，以及每批最多 64 個樣本的特徵餘弦關係矩陣 MSE。權重依序為 0.3×溫度平方、0.5、0.1，搭配原始標籤損失。學生使用 FM 架構。教師、投影層和學生都以該外層訓練範圍擬合。",
        "","每個方法比較 0%、15%、30%、50% 與固定基準融合，各任務比例依開發集選擇。最終跨方法組合也依開發集逐任務選擇。模型選擇有樂觀偏差，重抽樣區間未涵蓋這些搜尋影響。44 場歷史監測比賽已被先前多輪使用，這次也用來判斷是否保留新候選。",
        "","## 重現與檢查","",
        "run_clean_method_suite.py 依上述順序執行所有方法，已完成的權重可接續使用。audit_clean_method_suite.py 會檢查程式與資料雜湊，重新載入各折模型抽查折外預測，重新推論全量模型並核對 1,845 筆提交檔。驗證回合標籤、前綴對齊及球員可見範圍檢查皆在程式內執行。各子資料夾保存模型、原始／融合機率、分數、配置與提交檔。",
        "","[DQL 模型來源](https://github.com/DQL-3264/AICUP-2026/blob/main/action_point_final/workbase/models/temporal_gnn.py) · [samson stacking](https://github.com/samson0720/aicup-2026-table-tennis) · [LYchoon 雙分支與蒸餾](https://github.com/LYchoon/aicup2026-table-tennis)"]
    (run.OUT/"完整實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    audit = j.read(run.OUT/"verification.json")
    audit.update({"all_checkpoints_reproduced":True,"combined_rows":len(out),"combined_bootstrap_95pct":combined_ci,
                  "recommendation":recommendation})
    run.save(run.OUT/"verification.json",audit)
    print("All methods audited",dev["mean"],monitor_score,recommendation,flush=True)


if __name__=="__main__":
    main()
