"""Reproduce the FT-token deployment and report paired comparisons."""
import hashlib

import numpy as np
import pandas as pd
import torch

import run_clean_fttoken as run
from evaluate_clean_joint import paired_interval


def main():
    joint = run.joint
    torch.set_num_threads(3)
    manifest = joint.read(run.OUT/"manifest.json")
    assert manifest["script_sha256"]==hashlib.sha256((run.ROOT/"run_clean_fttoken.py").read_bytes()).hexdigest()
    assert manifest["train_sha256"]==hashlib.sha256((joint.ref.first.DATA/"train.csv").read_bytes()).hexdigest()
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    base = np.load(run.ROOT/"clean_sequence/selected_oof.npz")
    candidate = np.load(run.OUT/"selected_oof.npz")
    net = np.load(run.OUT/"fttoken_oof.npz")
    assert np.array_equal(base["row_index"],valid.index) and np.array_equal(candidate["row_index"],valid.index)
    p = [candidate[k] for k in joint.ref.NAMES]
    bd = [base[k+"_prediction"] for k in joint.ref.NAMES[:2]]
    nd = [candidate[k+"_prediction"] for k in joint.ref.NAMES[:2]]
    ci = paired_interval(valid,[base[k] for k in joint.ref.NAMES],p,bd,nd)
    # Also report the unfused model with exactly the same outer decision rules.
    foldmap = pd.read_csv(run.ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    fold = valid.rally_uid.map(foldmap).to_numpy()
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    pure = [net[k] for k in joint.ref.NAMES]
    pure_decision = [np.zeros(len(valid),int) for _ in range(2)]
    for f in range(5):
        mask = fold==f
        for dest,pred in zip(pure_decision,joint.decisions([p[mask] for p in pure],rules[str(f)])):
            dest[mask] = pred
    standalone = joint.ref.seed_scores(valid,pure,pure_decision)
    run.save("standalone_scores.json",standalone)
    checkpoint = torch.load(run.OUT/"final.pt",map_location="cpu",weights_only=True)
    model = run.FeatureTokens(checkpoint["seen"])
    model.load_state_dict(checkpoint)
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    x,meta = joint.encode(test,False)
    new = run.predict(model.eval(),x,torch.arange(len(meta)))
    old = np.load(run.ROOT/"clean_sequence/test_predictions.npz")
    assert np.array_equal(meta.rally_uid,old["rally_uid"])
    fractions = joint.read(run.OUT/"selection.json")
    probs = run.sequence.blend([old[k] for k in joint.ref.NAMES],new,[fractions[k] for k in joint.ref.NAMES])
    z = np.load(run.OUT/"test_predictions.npz")
    assert np.array_equal(z["rally_uid"],meta.rally_uid)
    assert all(np.allclose(z[k],p,rtol=1e-6,atol=1e-7) for k,p in zip(joint.ref.NAMES,probs))
    a,p = joint.decisions(probs,joint.read(joint.R2/"deployment_rules.json"))
    frame = pd.DataFrame({"rally_uid":meta.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    frame = frame.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    pd.testing.assert_frame_equal(frame,pd.read_csv(run.OUT/"submission_fttoken.csv"),check_exact=False,rtol=1e-6,atol=1e-7)
    old_csv = pd.read_csv(run.ROOT/"clean_sequence/submission_sequence.csv")
    changes = {k:int(np.sum(frame[k]!=old_csv[k])) for k in ("actionId","pointId")}
    audit = joint.read(run.OUT/"verification.json")
    audit.update({"final_checkpoint_reproduced":True,"bootstrap_match_95pct":ci,"test_changes":changes,
                  "torch":torch.__version__,"bootstrap_note":"300 paired match resamples; excludes configuration-selection uncertainty"})
    run.save("verification.json",audit)
    scores = joint.read(run.OUT/"scores.json")
    monitor = scores["historical_monitor_selected"]
    baseline = scores["historical_monitor_baseline"]
    lines = ["# FT-token 特徵注意力實驗","",
        "本輪借用 DQL 專案的特徵 token 自注意力構想，在本機重新實作並以官方 train.csv 訓練。每個特徵先編碼發球與最近六拍的七個固定歷史位置。動作、落點、旋轉、力道、用手、站位及擊球階段各形成一個 token，再加入兩位球員與比分上下文，共十個特徵 token。加入分類 token，經過兩層、四個注意力頭、寬度 32 的 Transformer，分別預測動作、落點與勝負。",
        "",f"[DQL 特徵 token 原始程式]({run.SOURCE})",
        "","這是構想的改編版本。原作在每個時間點處理特徵節點並加入前一時間點同特徵的訊息，本輪以固定位置編碼把可見歷史先放進特徵 token。較早於這些固定位置的擊球不進入本輪模型。使用平方根逆頻率的分類損失權重，勝負使用二元交叉熵。每回合總權重相同，訓練時以 30% 機率隱藏球員身分。",
        "","訓練只用官方訓練集，五折按完整比賽分組，三組回合切點各自評分後取平均。每個模型固定訓練 16 個週期，種子為 26121。比較 0%、15%、30%、50% 新模型與序列融合版混合比例，各任務依開發集選定，再計算歷史監測分數。沿用第二輪分類規則。",
        "","| 配置 | 開發動作 F1（19 類） | 開發落點 F1 | 開發 AUC | 開發總分 |","|---|---:|---:|---:|---:|"]
    for name,result in scores["development"].items():
        s = result["mean"]
        lines.append(f"| {name} | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} |")
    s = standalone["mean"]
    lines.append(f"| FT-token 單獨 | {s['action_f1_19']:.6f} | {s['point_f1']:.6f} | {s['server_auc']:.6f} | {s['overall']:.6f} |")
    lines += ["",f"逐任務選定的新模型比例為 {fractions}。歷史監測總分由 {baseline['overall']:.6f} 變為 {monitor['overall']:.6f}。歷史監測動作 F1、落點 F1、AUC 分別為 {monitor['action_f1_19']:.6f}、{monitor['point_f1']:.6f}、{monitor['server_auc']:.6f}。",
        "", "本輪在開發與歷史監測集均提高，可作下一個提交候選。" if monitor["overall"]>baseline["overall"] and scores["development"]["selected"]["mean"]["overall"]>scores["development"]["0.0"]["mean"]["overall"] else "目前繼續保留序列融合版 clean_sequence/submission_sequence.csv 為主要候選，本輪 FT-token 產物作候選保存。",
        "",f"以完整比賽作 300 次配對重抽樣，開發總分增益的 95% 百分位區間為 {ci[0]:+.6f} 至 {ci[1]:+.6f}。此區間未涵蓋配置選擇與前面各輪搜尋影響。44 場歷史監測比賽已在前幾輪使用。三組切點共用一套比賽分組。",
        "",f"提交檔共 1,845 筆，相對序列融合版改變 {changes['actionId']} 筆動作及 {changes['pointId']} 筆落點。訓練前綴與截斷推論輸入一致，基準分數可重現，儲存的最終模型重新推論可重現提交檔。資料與程式雜湊及檢查結果見 verification.json。",
        "","run_clean_fttoken.py 可重新執行訓練，audit_clean_fttoken.py 可檢查並產生本報告。逐折模型、原始與融合折外預測、全量模型及提交檔保存在此資料夾。"]
    (run.OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print(fractions,monitor,audit)


if __name__=="__main__":
    main()
