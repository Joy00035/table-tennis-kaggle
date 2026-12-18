"""Compare calibration after probability fusion against the uploaded 0.37846 candidate."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import run_clean_recipe as base
from scripts.make_lgbm_submission import build_test_dataset

ROOT = base.ROOT
OUT = ROOT/"clean_recipe_postcal"
COEFFICIENTS = [[.50,.12,.08,.30],[.35,.20,.10,.35]]


def save(name,value):
    base.ref.first.write_json(OUT/name,value)


def fused(core,dl,ml,sam,task):
    return base.norm(sum(c*p for c,p in zip(COEFFICIENTS[task],[core,dl,ml,sam])))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    baseline_path = ROOT/"clean_recipe/submission_dqlpoint_keepwin.csv"
    manifest = {"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_csv_sha256":hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "baseline_user_reported_score":.37846,"calibration":"after soft probability fusion",
        "coefficients":COEFFICIENTS,"groups":"match, 2 folds","policy":"existing audited sources, no new answer labels"}
    save("manifest.json",manifest)
    mapping = np.load(ROOT/"clean_recipe/evaluation_row_map.npz")
    vi,ni,di = mapping["v2_index"],mapping["clean_index"],mapping["dql_index"]
    v2 = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    frame = v2.iloc[vi].reset_index(drop=True)
    test = pd.read_csv(base.ref.first.DATA/"test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = base.weights(frame.prefix_len.to_numpy(),dist)
    extra = np.load(ROOT/"clean_recipe/extra_oof.npz")
    second = np.load(ROOT/"second_model_oof.npz")
    da = pd.read_csv(ROOT/"dql/outputs/weights_run/reports/action_hidden/train_oof_prob.csv")
    da = da.loc[da.context_start.eq(0)].drop_duplicates(["rally_uid","prefix_len"])
    pm = pd.read_csv(ROOT/"dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_metadata.csv")
    pi = pd.MultiIndex.from_frame(pm[["rally_uid","prefix_len"]]).get_indexer(
        pd.MultiIndex.from_frame(frame[["rally_uid","prefix_len"]]))
    assert pi.min()>=0 and np.array_equal(pm.iloc[pi].true_point,frame.y_pointId)
    pz = np.load(ROOT/"dql/outputs/weights_run/reports/point_vote/oof_vote_sweep/oof_probabilities.npz")
    core = [[base.norm(da.iloc[di][[f"final_action_action_prob_{c}" for c in range(15)]].to_numpy()),
             base.norm(extra["action"][vi,:15]),base.norm(second["action_probs"][vi,:15])],
            [base.norm(.35*pz["prob_baseline"][pi]+.20*pz["prob_hgt_lite"][pi]+.45*pz["prob_interaction_fm"][pi]),
             base.norm(extra["point"][vi]),base.norm(second["point_probs"][vi])]]
    z = {name:np.load(ROOT/path) for name,path in {
        "dl":"clean_method_suite/dual/raw_oof.npz","ml":"clean_round2/enriched_cat_oof.npz",
        "sam":"clean_fttoken/selected_oof.npz"}.items()}
    dl = [base.norm(z["dl"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    ml = [base.norm(z["ml"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    sam = [base.norm(z["sam"][k][ni,:n]) for k,n in (("action",15),("point",10))]
    sp = [z["sam"][k+"_prediction"][ni] for k in ("action","point")]
    np.savez_compressed(OUT/"oof_components.npz",v2_index=vi,
        **{f"{label}_{t}":p for t,matrices in enumerate(core) for label,p in zip(("d","e","s"),matrices)},
        **{f"{label}_{t}":p for label,matrices in (("dl",dl),("ml",ml),("sam",sam),("sam_pred",sp)) for t,p in enumerate(matrices)})
    old_a = base.joint.read(ROOT/"clean_recipe/deployment.json")
    old_p = base.joint.read(ROOT/"clean_recipe/original_point_diagnostic.json")
    stored_config = [[old_a["nested_folds"][f"0_{f}"],old_p["outer_configs"][str(f)]] for f in range(2)]
    pred = {name:[np.zeros(len(frame),int) for _ in range(2)] for name in ("uploaded","postcal","postcal_half")}
    config = {}
    byfold = {}
    for fold,(tr,va) in enumerate(GroupKFold(2).split(frame,groups=frame.match)):
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
        for task,n in enumerate((15,10)):
            y = frame[base.ref.LABELS[task]].to_numpy()
            cfg = stored_config[fold][task]
            # Reuse the same per-fold core search, so only calibration placement changes.
            train_core = base.mixture([p[tr] for p in core[task]],cfg)
            valid_core = base.mixture([p[va] for p in core[task]],cfg)
            train_mix = fused(train_core,dl[task][tr],ml[task][tr],sam[task][tr],task)
            valid_mix = fused(valid_core,dl[task][va],ml[task][va],sam[task][va],task)
            rule = base.tune_rule(train_mix,y[tr],base.weights(frame.iloc[tr].prefix_len.to_numpy(),dist))
            half = {**rule,"thresholds":(np.asarray(rule["thresholds"])*.5).tolist()}
            pred["postcal"][task][va] = base.decide(valid_mix,rule)
            pred["postcal_half"][task][va] = base.decide(valid_mix,half)
            old = base.finish_block([p[va] for p in core[task]],cfg,dl[task][va],ml[task][va],
                                   sam[task][va],sp[task][va],task,"hard")
            pred["uploaded"][task][va] = old.argmax(1)
            config[f"{task}_{fold}"] = {"core":cfg,"postcal":rule}
            byfold[f"{task}_{fold}"] = {name:base.wf1(y[va],v[task][va],
                base.weights(frame.iloc[va].prefix_len.to_numpy(),dist),n) for name,v in pred.items()}
        print(f"Post-fusion calibration fold {fold+1}/2 complete",flush=True)
    report = {}
    for name,p in pred.items():
        report[name] = {"action_wf1_15":base.wf1(frame.y_actionId.to_numpy(),p[0],w,15),
                        "point_wf1":base.wf1(frame.y_pointId.to_numpy(),p[1],w,10)}
    assert abs(report["uploaded"]["action_wf1_15"]-base.joint.read(ROOT/"clean_recipe/scores.json")["hard"]["action_wf1_15"])<1e-12
    assert abs(report["uploaded"]["point_wf1"]-old_p["point_wf1"])<1e-12
    choice = [max(pred,key=lambda n:report[n][key]) for key in ("action_wf1_15","point_wf1")]
    save("scores.json",{"mean":report,"by_fold":byfold,"task_choice":choice})
    save("outer_rules.json",config)
    np.savez_compressed(OUT/"nested_predictions.npz",v2_index=vi,**{f"{name}_{task}":p[task] for name,p in pred.items() for task in range(2)})
    # Diagnose the classes responsible for gains, without using online feedback as labels.
    diagnostics = {}
    for task,n in enumerate((15,10)):
        y = frame[base.ref.LABELS[task]].to_numpy()
        diagnostics[str(task)] = {"support":np.bincount(y,minlength=n)[:n].tolist(),
            **{name:f1_score(y,p[task],labels=range(n),average=None,sample_weight=w,zero_division=0).tolist()
               for name,p in pred.items()}}
    save("per_class.json",diagnostics)
    print("Postcal diagnostics",report,"choices",choice,flush=True)
    deploy = [old_a["core"][0],old_p["deployment"]]
    rules = []
    for task in range(2):
        mix = fused(base.mixture(core[task],deploy[task]),dl[task],ml[task],sam[task],task)
        rules.append(base.tune_rule(mix,frame[base.ref.LABELS[task]].to_numpy(),w))
    save("deployment_rules.json",rules)
    # Recreate final test probabilities from their audited sources.
    tf = build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    order = tf.rally_uid.to_numpy()
    dt = pd.read_csv(ROOT/"dql/outputs/weights_run/reports/action_hidden/test_prob_mean.csv").set_index("rally_uid").loc[order]
    dp = np.load(ROOT/"dql/outputs/weights_run/reports/point_vote/test_family_probabilities.npz")
    dpi = pd.Index(dp["rally_uid"]).get_indexer(order)
    et = np.load(ROOT/"clean_recipe/extra_test.npz")
    st = np.load(ROOT/"second_model_test.npz")
    si = pd.Index(st["rally_uid"]).get_indexer(order)
    assert np.array_equal(et["rally_uid"],order)
    raw = [[base.norm(dt[[f"final_action_action_prob_{c}" for c in range(15)]].to_numpy()),
            base.norm(et["action"][:,:15]),base.norm(st["action_probs"][si,:15])],
           [base.norm(dp["blend"][dpi]),base.norm(et["point"]),base.norm(st["point_probs"][si])]]
    tz = {name:np.load(ROOT/path) for name,path in {
        "dl":"clean_method_suite/dual/raw_test.npz","sam":"clean_fttoken/test_predictions.npz"}.items()}
    assert all(np.array_equal(p["rally_uid"],order) for p in tz.values())
    enriched = pd.DataFrame([{**base.ref.first.add_prefix_features(g.sort_values("strikeNumber"),int(g.strikeNumber.max())+1),
        **base.ref.displacement_features(g.sort_values("strikeNumber")),**base.ref.ngram_features(g.sort_values("strikeNumber"))}
        for _,g in test.groupby("rally_uid",sort=False)]).copy()
    enriched = enriched.set_index("rally_uid").loc[order].reset_index().copy()
    final_prediction = []
    test_components = {"rally_uid":order,**{
        f"{label}_{t}":p for t,matrices in enumerate(raw) for label,p in zip(("d","e","s"),matrices)}}
    ft_csv = pd.read_csv(ROOT/"clean_fttoken/submission_fttoken.csv").set_index("rally_uid").loc[order]
    for task,(name,n) in enumerate((("action",15),("point",10))):
        path = ROOT/f"clean_round2/models/final_enriched_cat_{task}.joblib"
        if not path.exists():
            path = ROOT/f"clean_method_suite/stacking/final_enriched_cat_{task}.joblib"
        cp = base.ref.predict(joblib.load(path),enriched,task,"enriched_cat")
        test_components.update({f"dl_{task}":base.norm(tz["dl"][name][:,:n]),
            f"ml_{task}":base.norm(cp[:,:n]),f"sam_{task}":base.norm(tz["sam"][name][:,:n]),
            f"sam_pred_{task}":ft_csv[["actionId","pointId"][task]].to_numpy()})
        mix = fused(base.mixture(raw[task],deploy[task]),base.norm(tz["dl"][name][:,:n]),
                    base.norm(cp[:,:n]),base.norm(tz["sam"][name][:,:n]),task)
        rule = rules[task]
        if choice[task]=="postcal_half":
            rule = {**rule,"thresholds":(np.asarray(rule["thresholds"])*.5).tolist()}
        final_prediction.append(base.decide(mix,rule))
    np.savez_compressed(OUT/"test_components.npz",**test_components)
    original = pd.read_csv(baseline_path)
    aligned = original.set_index("rally_uid").loc[order]
    variants = {}
    task_sets = {}
    if choice[1]!="uploaded":
        task_sets["point"] = [1]
    if choice[0]!="uploaded":
        task_sets["selected"] = [t for t in range(2) if choice[t]!="uploaded"]
    for variant,tasks in task_sets.items():
        result = aligned.copy()
        for task in tasks:
            if choice[task]!="uploaded":
                result[["actionId","pointId"][task]] = final_prediction[task]
        result = result.loc[test.rally_uid.unique()].reset_index()
        pd.testing.assert_series_equal(result.serverGetPoint,original.serverGetPoint)
        assert len(result)==1845 and result.rally_uid.is_unique and not result.isna().any().any()
        assert result.actionId.between(0,14).all() and result.pointId.between(0,9).all()
        result.to_csv(OUT/f"submission_postcal_{variant}.csv",index=False,lineterminator="\n")
        variants[variant] = {k:int(result[k].ne(original[k]).sum()) for k in ("actionId","pointId")}
    save("verification.json",{"audit":"PASS","rows":1845,"uploaded_decision_diagnostic_reproduced":True,
        "winner_identical":True,"task_choice":choice,"candidate_changes":variants,
        "code_sha256":manifest["code_sha256"],"baseline_score_user_report":.37846,
        "warning":"Original DQL point OOF has upstream hidden-feature dependence; cross-fitting here covers the decision layer"})
    lines = ["# 0.37846 提交版的融合後校準實驗","",
        "以使用者回報線上 0.37846 的 submission_dqlpoint_keepwin.csv 為基準。新實驗保留所有模型機率，按原固定比例先融合，再擬合 beta 與各類門檻。比較完整門檻與門檻縮小一半，沿用相同兩折比賽分組和每折 core 權重。所有規則都由該折訓練部分擬合。","",
        "| 決策方式 | 加權 Action F1（15 類） | 加權 Point F1 |","|---|---:|---:|"]
    for name,s in report.items():
        lines.append(f"| {name} | {s['action_wf1_15']:.6f} | {s['point_wf1']:.6f} |")
    lines += ["",f"逐任務選擇為 {choice}。提交差異為 {variants}。原有 action 與勝負可用 point-only 候選作控制。候選組合與選擇仍有樂觀偏差，且 DQL point 原 OOF 存在上游 hidden 相依，因此本機分數只作決策層診斷，實際分數待提交確認。",
        "","原上傳版的診斷數字已逐項重現。每個候選均有 1,845 筆，回合順序與類別範圍通過檢查，勝負欄位與原上傳檔逐筆一致。每折分數、逐類支持數與 F1、規則及候選差異均保存在同資料夾。"]
    (OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print("Postcal candidates verified",variants,flush=True)


if __name__=="__main__":
    main()
