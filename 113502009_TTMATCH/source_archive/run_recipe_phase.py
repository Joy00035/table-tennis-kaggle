"""Optimize phase-specific source weights against the full weighted macro-F1 objective."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import run_clean_recipe as base

ROOT = base.ROOT
OUT = ROOT/"clean_recipe_phase"
STRENGTHS = [.5,1.]
GRID = [np.array([d,e,20-d-e])/20 for d in range(21) for e in range(21-d)]


def save(name,value):
    base.ref.first.write_json(OUT/name,value)


def confusion(y,pred,w,n):
    y = np.where(y<n,y,n)
    return np.bincount(y*n+pred,weights=w,minlength=(n+1)*n).reshape(n+1,n)


def score(cm):
    n = cm.shape[1]
    denominator = cm[:n].sum(1)+cm.sum(0)
    return float(np.divide(2*np.diag(cm[:n]),denominator,out=np.zeros(n),where=denominator>0).mean())


def predict(matrices,dl,ml,sam,sam_pred,phase,task,weights,rule):
    result = np.zeros(len(phase),int)
    for p in range(3):
        mask = phase==p
        if mask.any():
            cfg = {"weights":weights[p],"rule":rule}
            result[mask] = base.finish_block([m[mask] for m in matrices],cfg,dl[mask],ml[mask],
                sam[mask],sam_pred[mask],task,"hard").argmax(1)
    return result


def tune(matrices,dl,ml,sam,sam_pred,phase,y,w,task,global_config,strength):
    n = matrices[0].shape[1]
    global_w = np.asarray(global_config["weights"])
    weights = [global_w.copy() for _ in range(3)]
    rule = global_config["rule"]
    current = predict(matrices,dl,ml,sam,sam_pred,phase,task,weights,rule)
    cm = confusion(y,current,w,n)
    for _ in range(2):
        changed = False
        for p in range(3):
            mask = phase==p
            if mask.sum()<100:
                continue
            outside = cm-confusion(y[mask],current[mask],w[mask],n)
            best_score,best_weights,best_prediction = score(cm),weights[p],current[mask]
            for candidate in GRID:
                effective = (1-strength)*global_w+strength*candidate
                cfg = {"weights":effective.tolist(),"rule":rule}
                probability = base.finish_block([m[mask] for m in matrices],cfg,dl[mask],ml[mask],
                    sam[mask],sam_pred[mask],task,"hard")
                pred = probability.argmax(1)
                value = score(outside+confusion(y[mask],pred,w[mask],n))
                if value>best_score+1e-10:
                    best_score,best_weights,best_prediction = value,effective,pred
            if not np.array_equal(best_weights,weights[p]):
                changed = True
                weights[p] = best_weights
                current[mask] = best_prediction
                cm = outside+confusion(y[mask],best_prediction,w[mask],n)
        if not changed:
            break
    return {"weights":[a.tolist() for a in weights],"rule":rule,"strength":strength,"training_wf1":score(cm)}


def main():
    OUT.mkdir(exist_ok=True)
    source = ROOT/"clean_recipe_postcal/oof_components.npz"
    save("manifest.json",{"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "components_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"strengths":STRENGTHS,
        "baseline_score_user_report":.37846,"policy":"phase from visible prefix only; 2-fold match decision-layer validation"})
    z = np.load(source)
    v2 = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    frame = v2.iloc[z["v2_index"]].reset_index(drop=True)
    phase = np.minimum(frame.prefix_len.to_numpy(),3)-1
    test = pd.read_csv(base.ref.first.DATA/"test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    w = base.weights(frame.prefix_len.to_numpy(),dist)
    old_a = base.joint.read(ROOT/"clean_recipe/deployment.json")
    old_p = base.joint.read(ROOT/"clean_recipe/original_point_diagnostic.json")
    old = [[old_a["nested_folds"][f"0_{f}"],old_p["outer_configs"][str(f)]] for f in range(2)]
    old_deploy = [old_a["core"][0],old_p["deployment"]]
    names = ["uploaded","phase_half","phase_full"]
    predictions = {name:[np.zeros(len(frame),int) for _ in range(2)] for name in names}
    configs,fold_scores = {},{}
    for fold,(tr,va) in enumerate(GroupKFold(2).split(frame,groups=frame.match)):
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
        for task,n in enumerate((15,10)):
            y = frame[base.ref.LABELS[task]].to_numpy()
            mats = [z[f"{label}_{task}"] for label in ("d","e","s")]
            cfg = old[fold][task]
            predictions["uploaded"][task][va] = predict([a[va] for a in mats],z[f"dl_{task}"][va],
                z[f"ml_{task}"][va],z[f"sam_{task}"][va],z[f"sam_pred_{task}"][va],
                phase[va],task,[cfg["weights"]]*3,cfg["rule"])
            for name,strength in zip(names[1:],STRENGTHS):
                tuned = tune([a[tr] for a in mats],z[f"dl_{task}"][tr],z[f"ml_{task}"][tr],
                    z[f"sam_{task}"][tr],z[f"sam_pred_{task}"][tr],phase[tr],y[tr],
                    base.weights(frame.iloc[tr].prefix_len.to_numpy(),dist),task,cfg,strength)
                configs[f"{name}_{task}_{fold}"] = tuned
                predictions[name][task][va] = predict([a[va] for a in mats],z[f"dl_{task}"][va],
                    z[f"ml_{task}"][va],z[f"sam_{task}"][va],z[f"sam_pred_{task}"][va],phase[va],
                    task,tuned["weights"],tuned["rule"])
            fold_scores[f"{task}_{fold}"] = {name:base.wf1(y[va],pred[task][va],
                base.weights(frame.iloc[va].prefix_len.to_numpy(),dist),n) for name,pred in predictions.items()}
            print(f"Phase weights task {task} fold {fold+1}/2 complete",flush=True)
    report = {name:{"action_wf1_15":base.wf1(frame.y_actionId.to_numpy(),p[0],w,15),
                   "point_wf1":base.wf1(frame.y_pointId.to_numpy(),p[1],w,10)}
              for name,p in predictions.items()}
    expected = base.joint.read(ROOT/"clean_recipe_postcal/scores.json")["mean"]["uploaded"]
    assert all(abs(report["uploaded"][key]-value)<1e-12 for key,value in expected.items())
    choice = [max(names,key=lambda name:report[name][key]) for key in ("action_wf1_15","point_wf1")]
    save("scores.json",{"mean":report,"by_fold":fold_scores,"task_choice":choice})
    save("outer_config.json",configs)
    np.savez_compressed(OUT/"nested_predictions.npz",v2_index=z["v2_index"],
                        **{f"{name}_{t}":p[t] for name,p in predictions.items() for t in range(2)})
    tz = np.load(ROOT/"clean_recipe_postcal/test_components.npz")
    order = tz["rally_uid"]
    test_phase = np.minimum(test.groupby("rally_uid").size().reindex(order).to_numpy(),3)-1
    original = pd.read_csv(ROOT/"clean_recipe/submission_dqlpoint_keepwin.csv")
    output = original.set_index("rally_uid").loc[order].copy()
    deployment = {}
    for task,name in enumerate(choice):
        if name=="uploaded":
            continue
        strength = STRENGTHS[names[1:].index(name)]
        tuned = tune([z[f"{label}_{task}"] for label in ("d","e","s")],z[f"dl_{task}"],
            z[f"ml_{task}"],z[f"sam_{task}"],z[f"sam_pred_{task}"],phase,
            frame[base.ref.LABELS[task]].to_numpy(),w,task,old_deploy[task],strength)
        deployment[str(task)] = tuned
        output[["actionId","pointId"][task]] = predict([tz[f"{label}_{task}"] for label in ("d","e","s")],
            tz[f"dl_{task}"],tz[f"ml_{task}"],tz[f"sam_{task}"],tz[f"sam_pred_{task}"],
            test_phase,task,tuned["weights"],tuned["rule"])
    save("deployment.json",deployment)
    variants = {}
    if any(name!="uploaded" for name in choice):
        final = output.loc[test.rally_uid.unique()].reset_index()
        pd.testing.assert_series_equal(final.serverGetPoint,original.serverGetPoint)
        assert len(final)==1845 and final.rally_uid.is_unique and not final.isna().any().any()
        assert final.actionId.between(0,14).all() and final.pointId.between(0,9).all()
        final.to_csv(OUT/"submission_phase_selected.csv",index=False,lineterminator="\n")
        variants = {k:int(final[k].ne(original[k]).sum()) for k in ("actionId","pointId")}
        # Isolate the point contribution when both heads change.
        if choice[0]!="uploaded" and choice[1]!="uploaded":
            point = original.copy()
            point["pointId"] = final.pointId
            point.to_csv(OUT/"submission_phase_point.csv",index=False,lineterminator="\n")
    save("verification.json",{"audit":"PASS","baseline_diagnostic_reproduced":True,
        "task_choice":choice,"candidate_changes":variants,"rows":1845,"winner_identical":True,
        "warning":"decision-layer diagnostic; DQL point upstream OOF dependence remains"})
    lines = ["# 0.37846 版的分階段融合實驗","",
        "依可見前綴長度分為接發球、第三拍及後續相持，維持原有 beta、門檻和固定融合區塊。每個決策訓練折以整體加權 Macro-F1 為目標，逐階段搜尋 d/e/s 權重，避免分別最佳化各階段 F1 與整體 F1 不一致。比較完全自由與朝全域權重縮回一半的兩種方案。",
        "","| 方案 | Action 加權 F1（15 類） | Point 加權 F1 |","|---|---:|---:|"]
    for name,s in report.items():
        lines.append(f"| {name} | {s['action_wf1_15']:.6f} | {s['point_wf1']:.6f} |")
    lines += ["",f"選擇為 {choice}，提交差異 {variants}。所有權重只在該折決策訓練比賽上搜尋。候選選擇有樂觀偏差，且原 DQL point OOF 的上游 hidden 相依仍存在，以上作診斷，實際提交分數待確認。",
        "","原上傳版的決策診斷已重現。候選共 1,845 筆，勝負保持與 0.37846 上傳檔逐筆相同。逐折與全量配置、預測及檢查紀錄均在此資料夾。"]
    (OUT/"實驗結果.md").write_text("\n".join(lines),encoding="utf-8")
    print("Phase diagnostics",report,"choice",choice,"changes",variants,flush=True)


if __name__=="__main__":
    main()
