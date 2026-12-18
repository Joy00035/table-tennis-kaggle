"""Audit categorical extra models and build the strongest existing diagnostic combination."""
import hashlib

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

import run_clean_extra_cat as run
import run_recipe_phase as phase_run


def load(path):
    model = CatBoostClassifier()
    model.load_model(path)
    return model


def paired_interval(frame,baseline,candidate,w):
    groups = np.unique(frame.match,return_inverse=True)[1]
    all_matrices = []
    for predictions in (baseline,candidate):
        matrices = []
        for task,n in enumerate((15,10)):
            y = frame[run.recipe.ref.LABELS[task]].to_numpy()
            y = np.where(y<n,y,n)
            counts = np.zeros((groups.max()+1,(n+1)*n))
            np.add.at(counts,(groups,y*n+predictions[task]),w)
            matrices.append(counts.reshape(-1,n+1,n))
        all_matrices.append(matrices)
    rng = np.random.default_rng(22631)
    values = []
    for _ in range(300):
        sample = rng.integers(groups.max()+1,size=groups.max()+1)
        scores = [.4*sum(phase_run.score(cm[sample].sum(0)) for cm in matrices) for matrices in all_matrices]
        values.append(scores[1]-scores[0])
    return np.quantile(values,[.025,.975]).tolist()


def main():
    root,out = run.ROOT,run.OUT
    manifest = run.recipe.joint.read(out/"manifest.json")
    assert hashlib.sha256((root/"run_clean_extra_cat.py").read_bytes()).hexdigest()==manifest["code_sha256"]
    for name,checksum in manifest["input_hashes"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==checksum
    assert hashlib.sha256((root/"clean_recipe/external_features.parquet").read_bytes()).hexdigest()==manifest["external_features_sha256"]
    assert hashlib.sha256((root/"samson/artifacts/prefix_train_v2.parquet").read_bytes()).hexdigest()==manifest["official_features_sha256"]
    v2 = pd.read_parquet(root/"samson/artifacts/prefix_train_v2.parquet")
    names,categories = manifest["features"],manifest["categorical"]
    expected_cat = [names.index(c) for c in categories]
    assert len(names)==193 and len(categories)==69
    assert not set(run.recipe.ref.LABELS+["match","rally_uid","target_strikeNumber","fold","seed"]).intersection(names)
    x = run.features(v2,names,categories)
    raw = np.load(out/"extra_cat_oof.npz")
    for fold,(tr,va) in enumerate(GroupKFold(5).split(v2,groups=v2.match)):
        assert set(v2.iloc[tr].match).isdisjoint(v2.iloc[va].match)
        assert np.all(raw["actual_fold"][va]==fold)
        sample = va[::59]
        for task,n in enumerate((19,10)):
            model = load(out/f"fold{fold}_{task}.cbm")
            assert model.tree_count_==600 and model.feature_names_==names
            assert model.get_cat_feature_indices()==expected_cat
            assert model.get_all_params()["one_hot_max_size"]==255
            p = run.predict(model,x.iloc[sample],n,categories)
            assert np.allclose(p,raw[["action","point"][task]][sample],rtol=1e-6,atol=1e-8)
        print(f"Verified CatBoost fold {fold+1}/5",flush=True)
    test = pd.read_csv(run.recipe.ref.first.DATA/"test_new.csv")
    tf = run.recipe.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    xt = run.features(tf,names,categories)
    final = np.load(out/"extra_cat_test.npz")
    assert np.array_equal(final["rally_uid"],tf.rally_uid)
    for task,n in enumerate((19,10)):
        model = load(out/f"final_{task}.cbm")
        assert model.tree_count_==600 and model.get_cat_feature_indices()==expected_cat
        p = run.predict(model,xt,n,categories)
        assert np.allclose(p,final[["action","point"][task]],rtol=1e-6,atol=1e-8)
    z = np.load(root/"clean_recipe_postcal/oof_components.npz")
    tz = np.load(root/"clean_recipe_postcal/test_components.npz")
    nested = np.load(out/"nested_predictions.npz")
    assert np.array_equal(nested["v2_index"],z["v2_index"])
    frame = v2.iloc[z["v2_index"]].reset_index(drop=True)
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = run.recipe.weights(frame.prefix_len.to_numpy(),dist)
    scores = run.recipe.joint.read(out/"scores.json")
    choice = scores["task_choice"]
    deployment = run.recipe.joint.read(out/"deployment.json")
    baseline_path = root/"clean_recipe/submission_dqlpoint_keepwin.csv"
    original = pd.read_csv(baseline_path)
    order = tz["rally_uid"]
    result = original.set_index("rally_uid").loc[order].copy()
    for task,share_text in enumerate(choice):
        if float(share_text)==0:
            continue
        share = deployment[str(task)]["cat_share"]
        config = deployment[str(task)]["core"]
        n = (15,10)[task]
        extra = run.recipe.norm((1-share)*tz[f"e_{task}"]+share*run.recipe.norm(final[["action","point"][task]][:,:n]))
        p = run.recipe.finish_block([tz[f"d_{task}"],extra,tz[f"s_{task}"]],config,
            tz[f"dl_{task}"],tz[f"ml_{task}"],tz[f"sam_{task}"],tz[f"sam_pred_{task}"],task,"hard")
        result[["actionId","pointId"][task]] = p.argmax(1)
    result = result.loc[test.rally_uid.unique()].reset_index()
    selected = pd.read_csv(out/"submission_extra_cat_selected.csv")
    pd.testing.assert_frame_equal(result,selected,check_exact=False,rtol=1e-7,atol=1e-12)
    baseline_prediction = [nested[f"share_0.0_{t}"] for t in range(2)]
    cat_prediction = [nested[f"share_{choice[t]}_{t}"] for t in range(2)]
    cat_ci = paired_interval(frame,baseline_prediction,cat_prediction,w)
    # Compare with the previous phase experiment on the same OOF rows before combining columns.
    phase = np.load(root/"clean_recipe_phase/nested_predictions.npz")
    assert np.array_equal(phase["v2_index"],nested["v2_index"])
    assert all(np.array_equal(baseline_prediction[t],phase[f"uploaded_{t}"]) for t in range(2))
    phase_score = run.recipe.joint.read(root/"clean_recipe_phase/scores.json")["mean"]["phase_half"]["point_wf1"]
    combined_info = {}
    if scores["nested"][choice[0]]["action_wf1_15"]>scores["nested"]["0.0"]["action_wf1_15"] and phase_score>scores["nested"][choice[1]]["point_wf1"]:
        phase_csv = pd.read_csv(root/"clean_recipe_phase/submission_phase_selected.csv")
        assert np.array_equal(phase_csv.rally_uid,selected.rally_uid)
        combined = selected.copy()
        combined["pointId"] = phase_csv.pointId
        assert np.allclose(combined.serverGetPoint,original.serverGetPoint,rtol=0,atol=1e-15)
        assert len(combined)==1845 and combined.rally_uid.is_unique and not combined.isna().any().any()
        combined.to_csv(out/"submission_cat_action_phase_point.csv",index=False,lineterminator="\n")
        combined_prediction = [cat_prediction[0],phase["phase_half_1"]]
        combined_info = {"action_wf1_15":scores["nested"][choice[0]]["action_wf1_15"],
            "point_wf1":phase_score,"candidate_changes":{k:int(combined[k].ne(original[k]).sum()) for k in ("actionId","pointId")},
            "bootstrap_gain_95pct":paired_interval(frame,baseline_prediction,combined_prediction,w),
            "sources":{"action":"extra CatBoost share 25% inside E branch","point":"phase-half E/D/S fusion"}}
        run.save("combined_diagnostic.json",combined_info)
    candidates = {}
    for path in out.glob("submission_*.csv"):
        df = pd.read_csv(path)
        assert len(df)==1845 and df.rally_uid.is_unique and not df.isna().any().any()
        assert df.rally_uid.tolist()==test.rally_uid.drop_duplicates().tolist()
        assert df.actionId.between(0,14).all() and df.pointId.between(0,9).all()
        assert np.allclose(df.serverGetPoint,original.serverGetPoint,rtol=0,atol=1e-15)
        candidates[path.name] = {"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "changes":{k:int(df[k].ne(original[k]).sum()) for k in ("actionId","pointId")}}
    verification = run.recipe.joint.read(out/"verification.json")
    verification.update({"audit":"PASS","outer_checkpoints_reproduced":True,"final_checkpoints_reproduced":True,
        "final_csv_reproduced":True,"cat_features_verified":True,"cat_model_bootstrap_gain_95pct":cat_ci,
        "candidates":candidates,"combined_diagnostic":combined_info})
    run.save("verification.json",verification)
    lines = ["# 過濾外部資料的 CatBoost 訓練結果","",
        "以使用者回報提交分數 0.37846 的 submission_dqlpoint_keepwin.csv 為基準。已完成五折按比賽分組的球種／落點模型及兩個全量模型，共十二個 CatBoost 模型。每個模型固定 600 棵樹、深度 6、lr=0.05、L2=6，193 個原有特徵中有 69 個作類別處理。資料仍是每回合五個官方切點加上已隔離、球員 ID 分開編碼的 19,409 個外部切點。",
        "","正式模型統一使用 one_hot_max_size=255、max_ctr_complexity=1、leaf_estimation_iterations=1。初始 64 設定因 CPU 成本較高停止，當時沒有完成任何模型或 OOF 快取，所有正式權重均由 255 設定重新訓練。這次主要使用原生類別相等判斷，其餘樹分裂可學習特徵交互。",
        "","將原 extra_second 支線 E 改成 (1-share)×LightGBM＋share×CatBoost，再在相同兩折決策驗證內重估 d/e/s 權重、beta 和門檻。固定 DL／ML／目前基準區塊與勝負沿用原配方。","",
        "| E 支線 CatBoost 比例 | Action 加權 F1（15 類） | Point 加權 F1 |","|---|---:|---:|"]
    for share,s in scores["nested"].items():
        lines.append(f"| {share} | {s['action_wf1_15']:.6f} | {s['point_wf1']:.6f} |")
    lines += ["",f"逐任務選擇為 {choice}。此比例只表示 E 支線內的比例，之後還會乘上 d/e/s 的 E 權重。最終配置見 deployment.json。球種選中 E=75% LightGBM＋25% CatBoost，落點選中 E=100% CatBoost。新模型在兩個決策驗證折的選中任務均有提高。",
        "",f"CatBoost 配方的總分增益（勝負固定）經完整比賽配對重抽樣 300 次，95% 百分位區間為 {cat_ci[0]:+.6f} 至 {cat_ci[1]:+.6f}。此範圍未涵蓋候選選擇與原 DQL point 上游 OOF 相依的影響，數字只作決策層診斷，實際提交分數待確認。"]
    if combined_info:
        lines += ["",f"另比較上一輪的分階段落點，其診斷 F1 為 {phase_score:.6f}，高於本輪 CatBoost 落點。故另外保存 CatBoost 球種＋分階段落點的組合，診斷 Action／Point 為 {combined_info['action_wf1_15']:.6f}／{combined_info['point_wf1']:.6f}。這個跨實驗選擇同樣有樂觀偏差。"]
    lines += ["","## 提交候選","",
        "| 檔案 | 動作變更 | 落點變更 |","|---|---:|---:|"]
    for name,c in candidates.items():
        lines.append(f"| {name} | {c['changes']['actionId']} | {c['changes']['pointId']} |")
    lines += ["","每份均為 1,845 筆，勝負值與 0.37846 上傳版本一致。已重新載入十二個權重抽查折外與全量預測，並重新由各來源機率、核心權重及規則合成新候選，與寫出的 CSV 一致。全部類別欄位及資料／程式雜湊都已核對。",
        "","run_clean_extra_cat.py 可接續或重跑訓練與決策比較。audit_clean_extra_cat.py 可重新核對並產生本報告。權重、完整 OOF、測試機率、每折分數、選定比例與配置均保存在本資料夾。"]
    (out/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print("CatBoost audit passed",cat_ci,combined_info,candidates,flush=True)


if __name__=="__main__":
    main()
