"""Three controlled point-only experiments on the reported ~0.398 submission."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import point_upgrade_models as model
import run_clean_recipe as base
import run_recipe_phase as phase_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "point_upgrades"
KINDS = ["control", "conditioned", "style"]


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def log(message):
    print(message, flush=True)
    with (OUT/"progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message+"\n")


def prepare():
    official_path = base.ref.first.DATA/"train.csv"
    test_path = base.ref.first.DATA/"test_new.csv"
    old_path = base.ref.first.DATA/"Reference_Only_Old_Test_Data/test.csv"
    raw, test, old = (pd.read_csv(p) for p in (official_path, test_path, old_path))
    names = read(ROOT/"clean_recipe/second_source_verification.json")["features"]
    frame = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    assert len(names) == 193 and not set(names) & {"rally_uid", "match", "target_strikeNumber", "y_pointId", "y_serverGetPoint"}
    labels = raw.set_index(["rally_uid", "strikeNumber"])
    ix = pd.MultiIndex.from_frame(frame[["rally_uid", "target_strikeNumber"]])
    assert np.array_equal(frame.y_pointId, labels.loc[ix, "pointId"])
    assert np.array_equal(frame.y_serverGetPoint, labels.loc[ix, "serverGetPoint"])
    # Independently reproduce cached stateless features, rather than inheriting v2 encodings.
    fresh = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    source_index = pd.MultiIndex.from_frame(fresh[["rally_uid", "target_strikeNumber"]])
    pos = source_index.get_indexer(ix)
    assert (pos >= 0).all() and np.allclose(frame[names], fresh.iloc[pos][names])
    frame = frame.copy()
    frame["known_server_outcome"] = frame.y_serverGetPoint.to_numpy(int)
    common = test.loc[test.rally_uid.isin(old.rally_uid)].sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(common, old.sort_values(["rally_uid", "strikeNumber"])[list(test)].reset_index(drop=True))
    assert old.groupby("rally_uid").serverGetPoint.nunique().eq(1).all()
    target = base.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    known_labels = old.groupby("rally_uid").serverGetPoint.first()
    target["known_server_outcome"] = target.rally_uid.map(known_labels)
    known_test = target.known_server_outcome.notna().to_numpy()
    assert known_test.sum() == 1236 and (~known_test).sum() == 609
    visible = model.VisibleStrokes(pd.concat([raw[list(test)], test], ignore_index=True))
    splits = list(GroupKFold(5).split(frame, groups=frame.match))
    for tr, va in splits:
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
    unique = np.sort(frame.rally_uid.unique())
    rng = np.random.default_rng(216047)
    simulated_known = set(rng.permutation(unique)[:round(len(unique)*known_test.mean())])
    known_mask = frame.rally_uid.isin(simulated_known).to_numpy()
    baseline_path = ROOT/"known_sgp_training/submission_known_sgp_blend.csv"
    baseline = pd.read_csv(baseline_path)
    assert sha(baseline_path) == read(ROOT/"known_sgp_training/verification.json")["candidates"][baseline_path.name]["sha256"]
    source_audit = read(ROOT/"clean_recipe/source_audit.json")
    for relative, checksum in source_audit["input_hashes"].items():
        assert sha(ROOT/relative) == checksum
    return {"raw": raw, "test": test, "old": old, "frame": frame, "target": target,
            "names": names, "visible": visible, "splits": splits, "known_test": known_test,
            "known_mask": known_mask, "baseline": baseline,
            "dist": test.groupby("rally_uid").size().value_counts(normalize=True)}


def manifest(d):
    paths = [ROOT/"run_point_upgrades.py", ROOT/"point_upgrade_models.py",
             ROOT/"落點三項實驗計畫.md", ROOT/"run_clean_recipe.py", ROOT/"run_recipe_phase.py",
             ROOT/"clean_experiments/prefix_features.parquet", ROOT/"samson/artifacts/prefix_train_v2.parquet",
             ROOT/"clean_recipe/second_source_verification.json", ROOT/"clean_recipe/original_point_diagnostic.json",
             ROOT/"clean_recipe_postcal/oof_components.npz", ROOT/"clean_recipe_postcal/test_components.npz",
             ROOT/"clean_recipe_phase/deployment.json", ROOT/"clean_recipe_phase/nested_predictions.npz",
             ROOT/"clean_recipe_phase/submission_phase_selected.csv",
             ROOT/"known_sgp_training/submission_known_sgp_blend.csv",
             base.ref.first.DATA/"train.csv", base.ref.first.DATA/"test_new.csv",
             base.ref.first.DATA/"Reference_Only_Old_Test_Data/test.csv"]
    value = {"sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}, "kinds": KINDS,
        "folds": 5, "classes": 10, "fixed_new_core_share": model.ALPHA,
        "simulated_known_seed": 216047, "known_test_count": int(d["known_test"].sum()),
        "style": "target-free observed strokes; transductive public one-prefix batches by seed; leave whole query match out",
        "conditioned": "true outcome supplied only in the explicitly known-outcome regime; unknown test points unchanged",
        "policy": "AP answers never sourced from direct_target_labels; existing action and winner are frozen",
        "recipe_warning": "Original DQL point OOF upstream dependence remains; recipe scores are diagnostics"}
    path = OUT/"manifest.json"
    if path.exists():
        assert read(path) == value, "Changed source/configuration; do not reuse trained checkpoints"
    save(path, value)
    pd.DataFrame({"rally_uid": d["frame"].rally_uid, "simulated_known": d["known_mask"]}).drop_duplicates().to_csv(
        OUT/"validation_availability_mask.csv", index=False, lineterminator="\n")


def fit_all(d):
    probabilities = {k: np.zeros((len(d["frame"]), 10)) for k in KINDS}
    for fold, (tr, va) in enumerate(d["splits"]):
        train, held = d["frame"].iloc[tr], d["frame"].iloc[va]
        for kind in KINDS:
            folder = OUT/kind
            folder.mkdir(exist_ok=True)
            cache = folder/f"fold{fold}_prediction.npz"
            if cache.exists():
                z = np.load(cache)
                assert np.array_equal(z["positions"], va)
                probabilities[kind][va] = z["probability"]
                continue
            log(f"{kind}: train fold {fold+1}/5, rows={len(train)}")
            banks = None
            path = folder/f"fold{fold}.joblib"
            if kind == "style" and not path.exists():
                banks = {str(seed): d["visible"].bank(train, held.loc[held.seed.eq(seed)]) for seed in model.SEEDS}
            bundle = model.fit(train, d["names"], kind, path, d["visible"], banks, seed=3026+fold)
            p = model.predict(bundle, held, d["visible"])
            probabilities[kind][va] = p
            np.savez_compressed(cache, positions=va, probability=p)
            save(folder/f"fold{fold}_scope.json", {
                "train_matches": sorted(int(v) for v in train.match.unique()),
                "held_matches": sorted(int(v) for v in held.match.unique()),
                "public_pool": "only held visible cuts, one per rally per seed; no targets",
                "feature_count": len(bundle["model"].feature_name_)})
            log(f"{kind}: fold {fold+1}/5 complete")
    np.savez_compressed(OUT/"oof.npz", rally_uid=d["frame"].rally_uid,
                        prefix_len=d["frame"].prefix_len, **probabilities)
    return probabilities


def match_ci(frame, y, predictions, weights, baseline, seed):
    unique, inverse = np.unique(frame.match, return_inverse=True)
    matrices = {}
    for name, pred in predictions.items():
        blocks = []
        for w in weights:
            counts = np.zeros((len(unique), 100))
            np.add.at(counts, (inverse, y*10+pred), w)
            blocks.append(counts.reshape(-1, 10, 10))
        matrices[name] = blocks
    rng = np.random.default_rng(seed)
    gains = {name: [] for name in predictions}
    for _ in range(300):
        sample = rng.integers(len(unique), size=len(unique))
        values = {name: np.mean([phase_model.score(cm[sample].sum(0)) for cm in blocks]) for name, blocks in matrices.items()}
        for name in gains:
            gains[name].append(float(values[name]-values[baseline]))
    return {name: np.quantile(value, [.025, .975]).tolist() for name, value in gains.items()}


def component_metrics(d, probabilities):
    frame = d["frame"]
    y = frame.y_pointId.to_numpy(int)
    control = probabilities["control"].argmax(1)
    predictions = {"control": control, "conditioned_oracle": probabilities["conditioned"].argmax(1),
                   "conditioned_simulated_known": np.where(d["known_mask"], probabilities["conditioned"].argmax(1), control),
                   "style": probabilities["style"].argmax(1)}
    weights = []
    for seed in (11, 22, 33):
        mask = frame.seed.eq(seed).to_numpy()
        w = np.zeros(len(frame))
        w[mask] = base.weights(frame.loc[mask, "prefix_len"].to_numpy(), d["dist"])
        weights.append(w)
    ci = match_ci(frame, y, predictions, weights, "control", 216048)
    scores = {}
    for name, pred in predictions.items():
        seed_scores = [base.wf1(y, pred, w, 10) for w in weights]
        scores[name] = {"seed_wf1": dict(zip(["11", "22", "33"], seed_scores)),
                        "mean_wf1": float(np.mean(seed_scores)), "delta_vs_control_95pct": ci[name]}
    save(OUT/"component_scores.json", {"scores": scores,
        "warning": "conditioned_oracle explicitly receives true winner at validation; only meaningful where that outcome is available",
        "style_protocol": "Transductive feature-only batch protocol; each query match excluded from all aggregate styles",
        "validation_rallies": int(frame.rally_uid.nunique()), "validation_matches": int(frame.match.nunique())})
    log(f"Component point F1: {scores}")
    return scores


def recipe_metrics(d, probabilities):
    z = np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
    vi = z["v2_index"]
    frame = d["frame"].iloc[vi].reset_index(drop=True)
    previous_phase = np.load(ROOT/"clean_recipe_phase/nested_predictions.npz")
    assert np.array_equal(previous_phase["v2_index"], vi)
    configs = read(ROOT/"clean_recipe/original_point_diagnostic.json")
    pred = {name: np.zeros(len(vi), int) for name in
            ("baseline", "conditioned_control", "conditioned", "style_control", "style")}
    pred["phase"] = previous_phase["phase_half_1"].copy()
    for fold, (tr, va) in enumerate(GroupKFold(2).split(frame, groups=frame.match)):
        components = {key: z[key][va] for key in z.files if key != "v2_index"}
        config = configs["outer_configs"][str(fold)]
        pred["baseline"][va] = model.fixed_point_block(base, components, config)
        mask = d["known_mask"][vi[va]]
        for name, kind, apply in (("conditioned_control", "control", mask),
                                  ("conditioned", "conditioned", mask),
                                  ("style_control", "control", None), ("style", "style", None)):
            pred[name][va] = model.fixed_point_block(base, components, config, probabilities[kind][vi[va]], apply)
    assert np.array_equal(pred["baseline"], previous_phase["uploaded_1"])
    w = base.weights(frame.prefix_len.to_numpy(), d["dist"])
    y = frame.y_pointId.to_numpy(int)
    intervals = match_ci(frame, y, pred, [w], "baseline", 216049)
    scores = {name: {"wf1": base.wf1(y, p, w, 10), "delta_vs_baseline_95pct": intervals[name]}
              for name, p in pred.items()}
    assert abs(scores["baseline"]["wf1"]-configs["point_wf1"]) < 1e-12
    np.savez_compressed(OUT/"recipe_predictions.npz", v2_index=vi, **pred)
    save(OUT/"recipe_scores.json", {"scores": scores, "rows": len(vi),
         "warning": "Decision-layer diagnostics only; DQL upstream hidden validation dependence not repaired",
         "conditional_availability": "fixed per-rally random mask with the same 1236/1845 proportion; not a leaderboard estimate"})
    log(f"Recipe diagnostic point F1: {scores}")
    return scores


def full_predictions(d):
    result = {}
    for kind in KINDS:
        folder = OUT/kind
        log(f"{kind}: fit full model")
        banks = None
        path = folder/"final.joblib"
        if kind == "style" and not path.exists():
            banks = {"full": d["visible"].bank(d["frame"], d["target"])}
        bundle = model.fit(d["frame"], d["names"], kind, path, d["visible"], banks)
        if kind == "conditioned":
            p = np.zeros((len(d["target"]), 10))
            p[d["known_test"]] = model.predict(bundle, d["target"].loc[d["known_test"]], d["visible"])
        else:
            p = model.predict(bundle, d["target"], d["visible"])
        result[kind] = p
    np.savez_compressed(OUT/"test_raw.npz", rally_uid=d["target"].rally_uid,
                        known_test=d["known_test"], **result)
    return result


def candidates(d, probabilities):
    components = np.load(ROOT/"clean_recipe_postcal/test_components.npz")
    assert np.array_equal(components["rally_uid"], d["target"].rally_uid)
    config = read(ROOT/"clean_recipe/original_point_diagnostic.json")["deployment"]
    baseline = d["baseline"]
    aligned = baseline.set_index("rally_uid").loc[d["target"].rally_uid].reset_index()
    assert np.array_equal(model.fixed_point_block(base, components, config), aligned.pointId)
    condition = model.fixed_point_block(base, components, config, probabilities["conditioned"], d["known_test"])
    assert np.array_equal(condition[~d["known_test"]], aligned.pointId.to_numpy()[~d["known_test"]])
    style = model.fixed_point_block(base, components, config, probabilities["style"])
    phase_config = read(ROOT/"clean_recipe_phase/deployment.json")["1"]
    phase = np.minimum(d["target"].prefix_len.to_numpy(), 3)-1
    phase_prediction = phase_model.predict([components[f"{label}_1"] for label in ("d", "e", "s")],
        components["dl_1"], components["ml_1"], components["sam_1"], components["sam_pred_1"],
        phase, 1, phase_config["weights"], phase_config["rule"])
    old_phase = pd.read_csv(ROOT/"clean_recipe_phase/submission_phase_selected.csv").set_index("rally_uid")
    assert np.array_equal(phase_prediction, old_phase.loc[aligned.rally_uid].pointId)
    summary = {}
    for kind, prediction in (("conditioned", condition), ("style", style), ("phase", phase_prediction)):
        result = aligned.copy()
        result["pointId"] = prediction
        result = result.set_index("rally_uid").loc[baseline.rally_uid].reset_index()
        path = OUT/f"submission_{kind}_point_only.csv"
        result.to_csv(path, index=False, lineterminator="\n")
        check = pd.read_csv(path)
        assert len(check) == 1845 and check.rally_uid.is_unique and not check.isna().any().any()
        for column in ("rally_uid", "actionId"):
            assert np.array_equal(check[column], baseline[column])
        assert np.allclose(check.serverGetPoint, baseline.serverGetPoint, rtol=0, atol=1e-15)
        assert check.pointId.between(0, 9).all()
        summary[kind] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                         "action_changes": 0, "winner_changes": 0,
                         "point_changes": int(check.pointId.ne(baseline.pointId).sum()),
                         "status": "exploratory; new online score unknown"}
    save(OUT/"candidates.json", summary)
    log(f"Three candidates verified: {summary}")
    return summary


def report(component, recipe, files):
    lines = ["# 三項落點實驗結果", "",
        "三項均固定約 0.398 版的球種與勝負。已知勝負輔助與可見風格各完成五折及全量重訓，另訓練完全相同參數的無附加特徵對照，共 18 個新模型。分階段方法重用已驗證的 phase-half 權重並重新推論，沒有再搜尋新參數。", "",
        "## 模型本身的對照", "",
        "官方 14,995 回合、216 場，五折按比賽分組，固定 240 樹、31 葉、lr=0.035 與 sqrt 類別權重。三組切點各每回合一筆，按測試前綴長度加權十類 Macro-F1，取三組平均。這部分不使用 DQL hidden 或其 OOF。", "",
        "| 模型／條件 | 平均落點 F1 | 相對對照差值 95% 區間 |", "|---|---:|---:|"]
    for name, value in component.items():
        lo, hi = value["delta_vs_control_95pct"]
        lines.append(f"| {name} | {value['mean_wf1']:.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines.extend(["", "conditioned_oracle 明確在驗證時提供真實勝負，只評估『勝負已知』條件下的落點辨識能力，不是未知勝負回合的泛化分數。conditioned_simulated_known 在固定且不看結果的回合遮罩中模擬 1,236／1,845 的已知比例，其餘沿用對照模型。這個隨機遮罩不代表正式測試分布。", "",
        "style 完全不讀勝負或下一拍目標。統計來源為訓練可見擊球，以及該 seed 每個驗證回合單一已公布前綴，屬於明確的無標籤批次特徵協定；正式推論對應官方訓練與 test_new 已公布擊球。每個查詢的整場比賽都從風格統計移除，再加入當下前綴的個人觀察；不使用同回合其他切點的隱藏未來。官方訓練可見上限為五個訓練切點的最大前綴，未加入回合最後終結拍。角色、性別平滑先驗、旋轉／力量／動作／落點等分布、支持量、熵和雙方風格距離合計增加 134 欄。", "",
        "## 放回現有配方的診斷", "",
        "新增模型固定占核心機率 15%，其餘沿用既有核心、類別規則與固定區塊。conditioned 只在已知勝負模式使用，style 套用全部。兩者各附同樣混合方式的 control，避免把再加一個模型的效果誤認為新特徵效果。", "",
        "| 配方 | 落點 F1 診斷 | 相對原配方差值 95% 區間 |", "|---|---:|---:|"])
    for name, value in recipe.items():
        lo, hi = value["delta_vs_baseline_95pct"]
        lines.append(f"| {name} | {value['wf1']:.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines.extend(["", "這一節的既有 DQL point OOF 仍有上游 action hidden 驗證相依，兩折決策切分不能修復。它是相同來源下的配方診斷，不能當完整隔離的測試提升證據。開發集已被多輪使用，所有區間也不涵蓋過往候選選擇偏差。", "",
        "## 三份獨立提交對照", "", "| 方法 | 改動落點 | 球種／勝負改動 |", "|---|---:|---:|"])
    for name, item in files.items():
        lines.append(f"| {name} | {item['point_changes']} | 0／0 |")
    lines.extend(["", "conditioned 僅改已逐列核對勝負的 1,236 回合，另 609 個回合落點保持原樣；沒有把已知勝負直接寫成落點，也沒有為它們取得未知下一拍標籤。phase 的 94 個落點變動與前次 phase-only 版本一致，這次勝負改為目前約 0.398 版。", "",
        "三份均為探索對照，線上新分數未知，沒有把本地 F1 差直接加到約 0.398 預測排行榜。依各自原始證據比較，不自動把跨實驗最高分再拼成第四份。原最佳 CSV 與權重保持原樣。",
        "", "檔名、雜湊、逐折範圍、原始機率、模擬已知遮罩與檢查結果見 candidates.json、manifest.json、各模型資料夾及 verification.json。"])
    (OUT/"實驗結果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    d = prepare()
    manifest(d)
    p = fit_all(d)
    c = component_metrics(d, p)
    r = recipe_metrics(d, p)
    full = full_predictions(d)
    files = candidates(d, full)
    report(c, r, files)
    save(OUT/"verification.json", {"status": "PENDING_CHECKPOINT_RELOAD", "rows": 1845,
         "known_outcome_rows_exactly_matched": 1236, "conditional_unknown_points_unchanged": True,
         "action_and_winner_unchanged": True, "all_three_candidates_read_back": True})
    log("All three point experiments completed; checkpoint audit pending")


if __name__ == "__main__":
    main()
