"""Verify sequence deployment and summarize the comparison with the uploaded baseline."""
import hashlib

import numpy as np
import pandas as pd
import torch

import run_clean_sequence as run
from evaluate_clean_joint import paired_interval


def main():
    joint = run.joint
    torch.set_num_threads(3)
    manifest = joint.read(run.OUT/"manifest.json")
    assert hashlib.sha256((run.ROOT/"run_clean_sequence.py").read_bytes()).hexdigest()==manifest["code_sha256"]
    assert hashlib.sha256((joint.ref.first.DATA/"train.csv").read_bytes()).hexdigest()==manifest["train_sha256"]
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    old = np.load(run.ROOT/"clean_retrieval/selected_oof.npz")
    new = np.load(run.OUT/"selected_oof.npz")
    assert np.array_equal(valid.index,old["row_index"]) and np.array_equal(valid.index,new["row_index"])
    base = [old[k] for k in run.NAMES]
    probs = [new[k] for k in run.NAMES]
    bd = [old[k+"_prediction"] for k in run.NAMES[:2]]
    nd = [new[k+"_prediction"] for k in run.NAMES[:2]]
    ci = paired_interval(valid,base,probs,bd,nd)
    raw = pd.read_csv(joint.ref.first.DATA/"train.csv")
    _,labels,_,meta = run.dataset(raw,True)
    position = valid.rally_uid.map(pd.Series(np.arange(len(meta)),index=meta.rally_uid)).to_numpy()
    cut = valid.prefix_len.to_numpy()-1
    assert np.array_equal(labels.numpy()[position,cut,:3],valid[joint.ref.LABELS].to_numpy())
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    x,_,lengths,meta = run.dataset(test,False)
    target = meta.assign(prefix_len=lengths.numpy())
    checkpoint = torch.load(run.OUT/"final.pt",map_location="cpu",weights_only=True)
    model = run.SequenceModel(checkpoint["seen"])
    model.load_state_dict(checkpoint)
    net = run.predict(model.eval(),x,lengths,meta,target)
    z = np.load(run.ROOT/"clean_retrieval/test_predictions.npz")
    fractions = joint.read(run.OUT/"selection.json")
    expected = run.blend([z[k] for k in run.NAMES],net,[fractions[k] for k in run.NAMES])
    final = np.load(run.OUT/"test_predictions.npz")
    assert np.array_equal(final["rally_uid"],target.rally_uid)
    assert all(np.allclose(final[k],p,rtol=1e-6,atol=1e-7) for k,p in zip(run.NAMES,expected))
    rules = joint.read(joint.R2/"deployment_rules.json")
    a,p = joint.decisions(expected,rules)
    df = pd.DataFrame({"rally_uid":target.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":expected[2]})
    df = df.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    submission = pd.read_csv(run.OUT/"submission_sequence.csv")
    pd.testing.assert_frame_equal(df,submission,check_exact=False,rtol=1e-6,atol=1e-7)
    old_df = pd.read_csv(run.ROOT/"clean_retrieval/submission_retrieval.csv")
    changed = {k:int(np.sum(df[k]!=old_df[k])) for k in ("actionId","pointId")}
    report = joint.read(run.OUT/"scores.json")
    audit = joint.read(run.OUT/"verification.json")
    audit.update({"checkpoint_inference_reproduced":True,"target_alignment":True,
                  "development_paired_bootstrap_95pct":ci,"test_changed":changed,
                  "torch":torch.__version__,"bootstrap_note":"300 paired match resamples; excludes selection uncertainty"})
    run.save("verification.json",audit)
    lines = ["# 完整回合序列模型實驗","",
        "上傳基準為使用者截圖提供的 submission_retrieval.csv，提交分數 0.36476。以下是本機固定切分的比較。","",
        "| 版本 | 開發動作 F1（19 類） | 開發落點 F1 | 開發 AUC | 開發總分 | 歷史監測總分 |",
        "|---|---:|---:|---:|---:|---:|"]
    for key,label,monkey in [("0.0","檢索融合基準","historical_monitor_baseline"),("selected","序列融合候選","historical_monitor_selected")]:
        score = report["development"][key]["mean"]
        monitor = report[monkey]
        lines.append(f"| {label} | {score['action_f1_19']:.6f} | {score['point_f1']:.6f} | {score['server_auc']:.6f} | {score['overall']:.6f} | {monitor['overall']:.6f} |")
    lines += ["","模型以因果 GRU 逐拍讀取完整回合，搭配發球表示、球員表示及當下比分，預測下一拍動作、落點和整個回合的勝負。用手與旋轉為輔助任務。每個回合總權重相等，動作與落點使用平方根逆頻率的類別損失權重。訓練時隨機隱藏球員身分，讓未知球員共用表示。",
        "",f"訓練只用官方 train.csv，五折按完整比賽分組，三組切點各自評分後取平均。固定 {run.EPOCHS} 個週期，隨機種子 {run.SEED}。以開發集比較 0%、15%、30%、50% 序列模型融合比例，各任務選定後才計算歷史監測分數。逐任務比例為 {fractions}。",
        "",f"以完整比賽為單位做 300 次配對重抽樣，開發集總分增益的 95% 百分位區間為 {ci[0]:+.6f} 到 {ci[1]:+.6f}。區間未涵蓋候選搜尋帶來的影響。44 場歷史監測比賽已在先前多輪使用。三組切點種子共用同一套比賽分組。",
        "",f"提交檔共 1,845 筆，較上傳基準改變 {changed['actionId']} 筆動作及 {changed['pointId']} 筆落點。最終模型權重重新推論可重現提交檔，並檢查截斷回合和完整回合在相同切點的預測一致。完整報表見 scores.json，配置見 selection.json，資料及程式雜湊與檢查見 verification.json。",
        "","在專案根目錄執行 run_clean_sequence.py 可重跑訓練，audit_clean_sequence.py 可重新檢查。固定配置下已完成的模型權重可沿用。"]
    (run.OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print(report["historical_monitor_selected"],audit)


if __name__=="__main__":
    main()
