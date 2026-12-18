"""Audit the DQL-inspired stack and write the source/method comparison."""
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import run_clean_pointback as run
from evaluate_clean_joint import paired_interval


def main():
    joint = run.joint
    manifest = joint.read(run.OUT/"manifest.json")
    assert hashlib.sha256((run.ROOT/"run_clean_pointback.py").read_bytes()).hexdigest()==manifest["script_sha256"]
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    base = np.load(run.ROOT/"clean_sequence/selected_oof.npz")
    selected = np.load(run.OUT/"selected_oof.npz")
    assert np.array_equal(valid.index,selected["row_index"]) and np.array_equal(valid.index,base["row_index"])
    ci = paired_interval(valid,[base[k] for k in run.ref.NAMES],[selected[k] for k in run.ref.NAMES],
                         [base[k+"_prediction"] for k in run.ref.NAMES[:2]],[selected[k+"_prediction"] for k in run.ref.NAMES[:2]])
    config = joint.read(run.OUT/"selection.json")
    test = pd.read_csv(run.ref.first.DATA/"test_new.csv")
    baseline = np.load(run.ROOT/"clean_sequence/test_predictions.npz")
    target = run.make_test(test).set_index("rally_uid").loc[baseline["rally_uid"]].reset_index()
    probs = [baseline[k] for k in run.ref.NAMES]
    if config["variant"]:
        pmodel = joblib.load(joint.R2/"models/final_enriched_lgb_1.joblib")
        point = run.ref.predict(pmodel,target,1,"enriched_lgb")
        model = joblib.load(run.OUT/f"final_{config['variant']}.joblib")
        point_input = point if config["variant"]=="pointback" else None
        predicted = run.predict(model,target,19,point_input)
        fraction = config["fraction"]
        probs[0] = (1-fraction)*probs[0]+fraction*predicted
        assert not set(run.ref.LABELS+["rally_uid","match","target_strikeNumber"]).intersection(model.feature_name_)
        with_labels = target.assign(**dict(zip(run.ref.LABELS,[7,3,1])))
        pd.testing.assert_frame_equal(run.features(target,point_input),run.features(with_labels,point_input))
    saved = np.load(run.OUT/"test_predictions.npz")
    assert np.array_equal(saved["rally_uid"],baseline["rally_uid"])
    assert all(np.allclose(saved[k],v,rtol=0,atol=1e-12) for k,v in zip(run.ref.NAMES,probs))
    a,p = joint.decisions(probs,joint.read(joint.R2/"deployment_rules.json"))
    output = pd.DataFrame({"rally_uid":target.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    output = output.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    pd.testing.assert_frame_equal(output,pd.read_csv(run.OUT/"submission_pointback.csv"),check_exact=False)
    old = pd.read_csv(run.ROOT/"clean_sequence/submission_sequence.csv")
    assert np.array_equal(output.pointId,old.pointId) and np.allclose(output.serverGetPoint,old.serverGetPoint,rtol=0,atol=1e-15)
    changed = int(np.sum(output.actionId!=old.actionId))
    audit = joint.read(run.OUT/"verification.json")
    audit.update({"deployment_reproduced":True,"test_action_changes":changed,"development_paired_bootstrap_95pct":ci})
    run.save("verification.json",audit)
    scores = joint.read(run.OUT/"scores.json")
    lines = ["# GitHub 方法改編實驗","",
        "本輪借用 DQL 的 action point-back 構想，讓預測落點的機率分布作為動作模型的附加輸入。實作使用 LightGBM，保留目前官方訓練集和比賽分組驗證規則。這是構想的改編實驗。DQL 原作還包括圖模型、FT-token 與球員風格節點。",
        "",f"[DQL action point-back 訓練入口]({run.SOURCE})",
        "","每個外層訓練集另做三折完整比賽分組，為每個訓練前綴產生未見同場比賽的十類落點機率。動作模型加入這十個機率及熵。外層驗證、歷史監測與測試推論使用各自訓練範圍的完整落點模型。全程只用官方 train.csv。",
        "","動作模型固定 480 棵樹，新增同樣容量與隨機種子的無落點機率對照組，用來判斷效益是否來自新增輸入。兩種模型各比較 15%、30%、50% 與序列融合版混合的比例，另有零比例基準。開發集以五折、三組回合切點平均的動作 Macro-F1 選擇版本，先鎖定配置再計算歷史監測分數。",
        "","| 配置 | 開發動作 F1（19 類） | 開發總分 |","|---|---:|---:|"]
    for name,result in scores["development"].items():
        s = result["mean"]
        lines.append(f"| {name} | {s['action_f1_19']:.6f} | {s['overall']:.6f} |")
    b,n = scores["historical_monitor_baseline"],scores["historical_monitor_selected"]
    auxiliary = {}
    for label,z,s,m in [("sequence",base,scores["development"]["baseline"]["mean"],b),
                         ("pointback_batch_selected",selected,scores["development"]["selected"]["mean"],n)]:
        f15 = np.mean([f1_score(valid.loc[valid[f"seed_{seed}"],"y_actionId"],
                       z["action_prediction"][valid[f"seed_{seed}"].to_numpy()],
                       labels=range(15),average="macro",zero_division=0) for seed in (11,22,33)])
        auxiliary[label] = {"development_action_f1_15":float(f15),
            "development_overall_15":float(s["overall"]+.4*(f15-s["action_f1_19"])),
            "monitor_overall_15":float(m["overall"]+.4*(m["action_f1_19"]*19/15-m["action_f1_19"]))}
    assert set(pd.read_csv(run.ROOT/"clean_experiments/holdout_samples.csv").y_actionId.unique())<=set(range(15))
    run.save("score_definition_diagnostic.json",auxiliary)
    lines += ["",f"選中配置為 {config['winner']}。歷史監測總分由 {b['overall']:.6f} 變為 {n['overall']:.6f}，動作 F1 由 {b['action_f1_19']:.6f} 變為 {n['action_f1_19']:.6f}。新提交檔相對序列融合版改變 {changed} 筆動作。",
        "", "本輪候選未在歷史監測集超過序列融合版，目前保留 clean_sequence/submission_sequence.csv 為主要候選。" if n["overall"]<=b["overall"] else "本輪候選在開發集及歷史監測集均超過序列融合版，可作下一個提交候選。",
        "",f"開發集完整比賽配對重抽樣 300 次，總分增益的 95% 百分位區間為 {ci[0]:+.6f} 至 {ci[1]:+.6f}。區間未涵蓋候選選擇與歷次搜尋影響。44 場歷史監測比賽已在前面幾輪使用。本機分數與提交分數須分別記錄。",
        "",f"專案內同時存在固定 19 類與固定 15 類的動作 Macro-F1 定義。本實驗主表沿用固定 19 類。附算固定 15 類時，序列融合版的開發／歷史監測總分為 {auxiliary['sequence']['development_overall_15']:.6f}／{auxiliary['sequence']['monitor_overall_15']:.6f}，本輪選中配置為 {auxiliary['pointback_batch_selected']['development_overall_15']:.6f}／{auxiliary['pointback_batch_selected']['monitor_overall_15']:.6f}。此差異來自動作 F1 的分母，須在比較其他專案報告時一併記錄。附表見 score_definition_diagnostic.json。",
        "","## 三個專案的後續方向","",
        "| 來源 | 方法 | 目前狀態 |","|---|---|---|",
        "| DQL | 預測落點輔助球種、FT-token、interaction-FM、HGT-lite | 本輪實測落點輔助球種，其他架構可作獨立模型比較 |",
        "| LYchoon | LSTM 與 RelGAT 雙分支、三層蒸餾、球員 KPCA 與頻率回退 | 已做頻率回退相關實驗，雙分支與蒸餾仍待實測 |",
        "| samson | 多模型折外 stacking、Focal loss、FT-Transformer | 已採用其前綴特徵與分組評分概念，廣泛 stacking 與上述神經模型仍待實測 |",
        "","[DQL](https://github.com/DQL-3264/AICUP-2026) · [LYchoon](https://github.com/LYchoon/aicup2026-table-tennis) · [samson](https://github.com/samson0720/aicup-2026-table-tennis)",
        "","模型權重與折外預測均由本機官方訓練集重建。若繼續採用圖模型或蒸餾，需沿用這套完整比賽分組，教師訓練範圍也須排除對應驗證比賽。",
        "","在專案根目錄執行 run_clean_pointback.py 訓練，再執行 audit_clean_pointback.py 檢查。逐折模型、內層落點機率、提交檔與分數皆保存在此資料夾。"]
    (run.OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print(config,n,audit)


if __name__=="__main__":
    main()
