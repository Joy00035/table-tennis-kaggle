"""Reproduce recipe outputs, audit augmentation and compare the original DQL point predictor."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

import run_clean_recipe as run


def main():
    torch.set_num_threads(3)
    root,out = run.ROOT,run.OUT
    manifest = run.joint.read(out/"manifest.json")
    assert hashlib.sha256((root/"run_clean_recipe.py").read_bytes()).hexdigest()==manifest["script_sha256"]
    for name,checksum in manifest["input_hashes"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==checksum
    source_audit = run.joint.read(out/"source_audit.json")
    assert source_audit["preparation_code_sha256"]==hashlib.sha256((root/"prepare_clean_recipe.py").read_bytes()).hexdigest()
    external = pd.read_parquet(out/"external_sanitized.parquet")
    assert "serverGetPoint" not in external
    assert not set(external.match-3000000).intersection(source_audit["quarantined_external_matches"])
    assert external.gamePlayerId.min()>=1000000 and external.gamePlayerOtherId.min()>=1000000
    v2 = pd.read_parquet(root/"samson/artifacts/prefix_train_v2.parquet")
    test = pd.read_csv(run.ref.first.DATA/"test_new.csv")
    tf = run.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    order = tf.rally_uid.to_numpy()
    names = run.joint.read(out/"second_source_verification.json")["features"]
    extra_oof = np.load(out/"extra_oof.npz")
    for f,(tr,va) in enumerate(GroupKFold(5).split(v2,groups=v2.match)):
        assert set(v2.iloc[tr].match).isdisjoint(v2.iloc[va].match)
        assert np.all(extra_oof["actual_fold"][va]==f)
        sample = va[::67]
        for task,n in enumerate((19,10)):
            model = joblib.load(out/f"fold{f}_{task}.joblib")
            assert not set(run.ref.LABELS+["rally_uid","match","target_strikeNumber","seed","fold"]).intersection(model.feature_name_)
            p = run.aligned(model,v2.iloc[sample][names].astype(np.float32),n)
            assert np.allclose(p,extra_oof[["action","point"][task]][sample],rtol=1e-6,atol=1e-8)
    extra_test = np.load(out/"extra_test.npz")
    assert np.array_equal(extra_test["rally_uid"],order)
    for task,n in enumerate((19,10)):
        p = run.aligned(joblib.load(out/f"final_{task}.joblib"),tf[names].astype(np.float32),n)
        assert np.allclose(p,extra_test[["action","point"][task]],rtol=1e-6,atol=1e-8)
    mapping = np.load(out/"evaluation_row_map.npz")
    vi,ni = mapping["v2_index"],mapping["clean_index"]
    frame = v2.iloc[vi].reset_index(drop=True)
    valid = pd.read_parquet(root/"clean_round2/validation_samples.parquet")
    assert np.array_equal(valid.iloc[ni].rally_uid,frame.rally_uid)
    assert np.array_equal(valid.iloc[ni].target_strikeNumber,frame.target_strikeNumber)
    second = np.load(root/"second_model_oof.npz")
    decisions = np.load(out/"nested_decisions.npz")
    assert np.array_equal(decisions["hard_0"],decisions["core_0"]),"Hard one-hot dominance control failed"
    deployment = run.joint.read(out/"deployment.json")
    # Load the fixed blocks only from the audited self-trained models.
    z = {name:np.load(root/path) for name,path in {
        "seq":"clean_sequence/sequence_oof.npz","hgt":"clean_method_suite/hgt/raw_oof.npz",
        "fm":"clean_method_suite/fm/raw_oof.npz","dl":"clean_method_suite/dual/raw_oof.npz",
        "ml":"clean_round2/enriched_cat_oof.npz","sam":"clean_fttoken/selected_oof.npz"}.items()}
    dl_point = run.norm(z["dl"]["point"][ni])
    ml_point = run.norm(z["ml"]["point"][ni])
    sam_point = run.norm(z["sam"]["point"][ni])
    sam_pred = z["sam"]["point_prediction"][ni]
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = run.weights(frame.prefix_len.to_numpy(),dist)
    mode = deployment["chosen_fixed_block"]
    # The comparison uses the exact requested DQL point vote. Its upstream OOF dependence is explicit.
    point_meta = pd.read_csv(root/"dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_metadata.csv")
    assert not point_meta.duplicated(["rally_uid","prefix_len"]).any()
    point_index = pd.MultiIndex.from_frame(point_meta[["rally_uid","prefix_len"]])
    pi = point_index.get_indexer(pd.MultiIndex.from_frame(frame[["rally_uid","prefix_len"]]))
    assert pi.min()>=0 and np.array_equal(point_meta.iloc[pi].true_point,frame.y_pointId)
    pz = np.load(root/"dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz")
    original_point = run.norm(.35*pz["prob_baseline"][pi]+.20*pz["prob_hgt_lite"][pi]+.45*pz["prob_interaction_fm"][pi])
    matrices = [original_point,run.norm(extra_oof["point"][vi]),run.norm(second["point_probs"][vi])]
    diagnostic_decision = np.zeros(len(frame),int)
    diagnostic_config = {}
    for f,(tr,va) in enumerate(GroupKFold(2).split(frame,groups=frame.match)):
        config = run.fit_grid([m[tr] for m in matrices],frame.iloc[tr].y_pointId.to_numpy(),
                              run.weights(frame.iloc[tr].prefix_len.to_numpy(),dist))
        diagnostic_config[str(f)] = config
        p = run.finish_block([m[va] for m in matrices],config,dl_point[va],ml_point[va],
                             sam_point[va],sam_pred[va],1,mode)
        diagnostic_decision[va] = p.argmax(1)
        print(f"Original DQL point diagnostic fold {f+1}/2 complete",flush=True)
    point_config = run.fit_grid(matrices,frame.y_pointId.to_numpy(),w)
    run.save("original_point_diagnostic.json",{"point_wf1":run.wf1(frame.y_pointId.to_numpy(),diagnostic_decision,w,10),
        "deployment":point_config,"outer_configs":diagnostic_config,
        "warning":"Decision-layer cross-fitting does not repair DQL point's upstream action-hidden validation dependence"})
    # Recreate every test-side component and both original output files.
    da = pd.read_csv(root/"dql/outputs/weights_run/reports/action_hidden/test_prob_mean.csv").set_index("rally_uid").loc[order]
    st = np.load(root/"second_model_test.npz")
    si = pd.Index(st["rally_uid"]).get_indexer(order)
    tz = {name:np.load(root/path) for name,path in {
        "hgt":"clean_method_suite/hgt/raw_test.npz","fm":"clean_method_suite/fm/raw_test.npz",
        "dl":"clean_method_suite/dual/raw_test.npz","sam":"clean_fttoken/test_predictions.npz"}.items()}
    assert all(np.array_equal(a["rally_uid"],order) for a in tz.values())
    tx,_,tl,tm = run.seq.dataset(test,False)
    state = torch.load(root/"clean_sequence/final.pt",map_location="cpu",weights_only=True)
    model = run.seq.SequenceModel(state["seen"]);model.load_state_dict(state)
    seq_p = run.seq.predict(model.eval(),tx,tl,tm,tm.assign(prefix_len=tl.numpy()))
    enriched = pd.DataFrame([{**run.ref.first.add_prefix_features(g.sort_values("strikeNumber"),int(g.strikeNumber.max())+1),
        **run.ref.displacement_features(g.sort_values("strikeNumber")),**run.ref.ngram_features(g.sort_values("strikeNumber"))}
        for _,g in test.groupby("rally_uid",sort=False)]).copy()
    enriched = enriched.set_index("rally_uid").loc[order].reset_index().copy()
    ml = []
    for task in range(3):
        path = root/f"clean_round2/models/final_enriched_cat_{task}.joblib"
        if not path.exists():
            path = root/f"clean_method_suite/stacking/final_enriched_cat_{task}.joblib"
        ml.append(run.ref.predict(joblib.load(path),enriched,task,"enriched_cat"))
    core_test = [[run.norm(da[[f"final_action_action_prob_{c}" for c in range(15)]].to_numpy()),
                  run.norm(extra_test["action"][:,:15]),run.norm(st["action_probs"][si,:15])],
                 [run.norm(.35*seq_p[1]+.20*tz["hgt"]["point"]+.45*tz["fm"]["point"]),
                  run.norm(extra_test["point"]),run.norm(st["point_probs"][si])]]
    base_csv = pd.read_csv(root/"clean_fttoken/submission_fttoken.csv").set_index("rally_uid").loc[order]
    pred = []
    for task,(name,n,label) in enumerate((("action",15,"actionId"),("point",10,"pointId"))):
        p = run.finish_block(core_test[task],deployment["core"][task],run.norm(tz["dl"][name][:,:n]),
            run.norm(ml[task][:,:n]),run.norm(tz["sam"][name][:,:n]),base_csv[label].to_numpy(),task,mode)
        pred.append(p.argmax(1))
    rank = lambda p:(rankdata(p,method="average")-.5)/len(p)
    winner = .35*rank(tz["dl"]["server"])+.35*rank(ml[2])+.30*rank(tz["sam"]["server"])
    def submit(point,win):
        df = pd.DataFrame({"rally_uid":order,"actionId":pred[0],"pointId":point,"serverGetPoint":win})
        return df.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    for suffix,win in (("rank",winner),("keepwin",tz["sam"]["server"])):
        pd.testing.assert_frame_equal(submit(pred[1],win),pd.read_csv(out/f"submission_recipe_{suffix}.csv"),check_exact=False)
    test_original = np.load(root/"dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz")
    ti = pd.Index(test_original["rally_uid"]).get_indexer(order)
    assert np.all(ti>=0)
    assert np.allclose(test_original["blend"],.35*test_original["prob_baseline"]+.20*test_original["prob_hgt_lite"]+.45*test_original["prob_interaction_fm"])
    alternative = run.finish_block([run.norm(test_original["blend"][ti]),core_test[1][1],core_test[1][2]],
        point_config,run.norm(tz["dl"]["point"]),run.norm(ml[1]),run.norm(tz["sam"]["point"]),
        base_csv.pointId.to_numpy(),1,mode).argmax(1)
    candidate = submit(alternative,tz["sam"]["server"])
    assert len(candidate)==1845 and not candidate.isna().any().any() and candidate.pointId.between(0,9).all()
    candidate.to_csv(out/"submission_dqlpoint_keepwin.csv",index=False,lineterminator="\n")
    scores = run.joint.read(out/"scores.json")
    summary = {name:{**s,"overall_15_with_keepwin":.4*(s["action_wf1_15"]+s["point_wf1"])+.2*scores["server"]["baseline_auc"],
        "overall_19_with_keepwin":.4*(s["action_wf1_19"]+s["point_wf1"])+.2*scores["server"]["baseline_auc"]}
        for name,s in scores.items() if name!="server"}
    run.save("comparison_summary.json",summary)
    audit = run.joint.read(out/"verification.json")
    audit.update({"extra_fold_checkpoints_reproduced":True,"extra_final_checkpoint_reproduced":True,
        "final_csv_reproduced":True,"hard_action_equals_core":True,"candidate_rows":1845,
        "quarantined_external_match_count":len(source_audit["quarantined_external_matches"]),
        "original_point_candidate_warning":"Upstream OOF hidden-feature dependence; local score is diagnostic only",
        "input_probability_sha256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            root/"second_model_oof.npz",root/"second_model_test.npz",
            root/"dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv",
            root/"dql/outputs/weights_run/reports/action_hidden/test_prob_mean.csv",
            root/"dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz",
            root/"dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz"]}})
    run.save("verification.json",audit)
    diagnostic = run.joint.read(out/"original_point_diagnostic.json")
    lines = ["# 指定 OOF 融合配方實驗","",
        "已完成來源核對、外部資料隔離、extra_second 五折重訓、0.05 步長 d/e/s 權重搜尋、兩折比賽分組的決策規則交叉驗證，以及三份提交候選。這次保留配方結構，對有來源或 OOF 相依問題的部分作了下列替換。所有候選的勝負分數都來自已核對的自訓模型。",
        "","## 資料與來源","",
        f"another_data 正規化後有 {source_audit['normalized_rows']} 拍、{source_audit['normalized_rallies']} 回合、{source_audit['normalized_matches']} 場。忽略重新編碼的回合／比賽／球員 ID，以性別、局數、回合序號、拍數、比分及七種擊球欄位逐拍比對，找到 {source_audit['matched_official_rallies']} 個與官方訓練資料完整內容相同的外部回合。另有 {source_audit['test_prefix_matches']} 個測試可見前綴在外部資料有後續列，其中 {source_audit['test_prefix_matches_length3plus']} 個長度至少三拍。短前綴匹配可能是巧合，故這些數字是內容匹配紀錄。",
        "",f"以比賽分組隔離完整回合匹配、兩拍以上測試前綴匹配，以及同一比賽組合重複出現的單拍測試匹配，共隔離 {len(source_audit['quarantined_external_matches'])} 場，並排除拍數不連續的回合。保留 {source_audit['retained_matches']} 場、{source_audit['retained_rallies']} 回合、{source_audit['retained_rows']} 拍，產生 {source_audit['retained_training_pairs']} 個合法切點。球員 ID 加入獨立命名空間，外部勝負欄位已移除。這是根據已辨識內容匹配所做的保守隔離。",
        "","Second_model 實際使用的 193 個欄位與重建的前綴特徵逐列相同，目標標籤與回合切點一致，因此沿用原機率。原 NPZ 的 fold 欄位是從 v2 特徵快取複製，與其訓練程式實際 GroupKFold 切分相符比例僅 21.36%，本輪依訓練程式還原實際切分。Extra_second 使用隔離後資料重新訓練，保留 240 棵樹、31 葉、lr=0.035 及 sqrt class weight。",
        "","| 區塊 | 本輪使用來源 |","|---|---|",
        "| D action | 指定的 DQL action_hidden OOF，測試使用相對應 test_prob_mean |",
        "| D point 改編版 | 0.35 自訓 GRU＋0.20 自訓 HGT-lite＋0.45 自訓 FM |",
        "| D point 原來源比較版 | 指定 DQL 三個 point family 的原始 0.35／0.20／0.45 vote |",
        "| E | 過濾後 another_data 的 extra_second |","| S | 原 second_model，特徵與實際切分已核對 |",
        "| 固定 DL／ML／samson 區塊 | 自訓 LSTM＋RelGAT／CatBoost／目前 FT-token 融合版 |",
        "","原 DQL point 使用五折 action 模型在所有訓練列上的平均 hidden，其中包含看過驗證樣本的上游模型，故其 OOF 不是完整的端到端隔離。原 LYchoon 的 TRAIN_S 含舊測試勝負，samson 原正式集成使用未作本次隔離的外部基模型。固定區塊因此改用自訓來源；這次結果是安全來源改編與 DQL 原 point 來源的比較。",
        "","## 加權 OOF 診斷","",
        f"共同評估樣本為 {len(frame)} 列，原 v2 為 {len(v2)} 列。限制來自 DQL OOF 和自訓模型折外切點的共同覆蓋。每列按測試前綴長度分布／評估前綴長度分布加權。以下 action 主表固定 15 類，另保存 19 類及加權總分。",
        "","權重搜尋在每個兩折決策驗證的訓練部分進行，再選 beta 與逐類門檻，套用至該折驗證部分。部署參數以全體共同樣本重估。此兩折只評估決策層，基模型未另作完整巢狀重訓，固定區塊方案也依同一批資料選擇，因此分數作 OOF 診斷。此前 44 場監測資料已參與部分既有來源的訓練，本輪不把它作獨立監測。",
        "","| 方案 | Action 加權 F1（15 類） | Point 加權 F1 |","|---|---:|---:|"]
    for name in ("baseline","core","hard","soft"):
        s = scores[name]
        lines.append(f"| {name} | {s['action_wf1_15']:.6f} | {s['point_wf1']:.6f} |")
    lines += ["",f"部署 d/e/s 權重依次為 action {deployment['core'][0]['weights']}、point {deployment['core'][1]['weights']}。選中固定區塊方式為 {mode}。",
        "","硬標籤 action 區塊與 core 的逐列結果完全相同。0.50 的 core one-hot 權重高於其餘區塊可共同給另一類的最大分數，因此這種表示下，後續區塊對 action 沒有實際影響。保留機率版本也已比較，設定差異見程式。",
        "",f"勝負排名平均的長度加權 AUC 為 {scores['server']['rank_auc']:.6f}，目前 FT-token 勝負為 {scores['server']['baseline_auc']:.6f}。故另提供保留目前勝負的版本。",
        "",f"原 DQL point 來源在同一共同樣本的決策層診斷 point F1 為 {diagnostic['point_wf1']:.6f}。這個值受上述上游 hidden 相依影響，不能作無洩漏驗證勝出的證據。原來源比較版仍以模型機率產生實際測試預測，線上分數待提交比較。",
        "","## 候選檔","",
        "- submission_recipe_keepwin.csv 使用改編後 AP 融合及目前勝負，為來源隔離版候選。",
        "- submission_recipe_rank.csv 使用同一 AP 融合及指定 0.35／0.35／0.30 排名平均。",
        "- submission_dqlpoint_keepwin.csv 使用 DQL 原 point vote 比較，保留目前勝負，其 OOF 分數帶有上游相依限制。",
        "","三份均有 1,845 筆，回合順序、類別與機率範圍通過檢查。已重新載入 extra_second 折內與全量權重核對預測，並重建兩份主要候選的完整推論。來源匹配表、資料隔離紀錄與雜湊見 source_audit.json 和 verification.json。原始權重、規則、兩折配置、加權及 19 類附表均保存在此資料夾。"]
    (out/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print("Recipe audited",summary,diagnostic["point_wf1"],flush=True)


if __name__=="__main__":
    main()
