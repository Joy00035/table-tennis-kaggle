"""Compare fixed winner blends using match-held-out predictions, not fitted answers."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import run_known_sgp_training as training

ROOT = training.ROOT
OUT = ROOT / "known_sgp_blend_validation"
ALPHAS = [0., .5, .65, .75, 1.]
SEEDS = [11, 22, 33]


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def paired_intervals(y, predictions, groups, weights, seed):
    """Paired match-cluster bootstrap; weights may define several cut samplings."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    gains = {str(a): [] for a in ALPHAS}
    for _ in range(300):
        counts = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        multiplicity = counts[inverse]
        scores = {str(a): [] for a in ALPHAS}
        for weight in weights:
            w = weight * multiplicity
            active = w > 0
            assert len(np.unique(y[active])) == 2
            for a in ALPHAS:
                scores[str(a)].append(float(roc_auc_score(
                    y[active], predictions[str(a)][active], sample_weight=w[active])))
        baseline = np.mean(scores["0.5"])
        for a in ALPHAS:
            gains[str(a)].append(float(np.mean(scores[str(a)]) - baseline))
    return {key: np.quantile(values, [.025, .975]).tolist() for key, values in gains.items()}


def main():
    OUT.mkdir(exist_ok=True)
    previous = ROOT / "known_sgp_training"
    sources = [ROOT / "clean_fttoken/selected_oof.npz",
               ROOT / "clean_fttoken/test_predictions.npz",
               ROOT / "clean_round2/validation_samples.parquet",
               ROOT / "samson/artifacts/prefix_train_v2.parquet",
               ROOT / "clean_recipe/submission_dqlpoint_keepwin.csv",
               previous / "oof.npz", previous / "test_predictions.npz",
               previous / "verified_known_labels.csv",
               previous / "manifest.json",
               previous / "submission_known_sgp_blend.csv",
               *[previous / f"fold{fold}.joblib" for fold in range(5)]]
    for path in (previous / "manifest.json",):
        source_manifest = json.loads(path.read_text(encoding="utf-8"))
        assert training.sha(ROOT / "run_known_sgp_training.py") == source_manifest["code_sha256"]
        for source in source_manifest["inputs"].values():
            assert training.sha(ROOT / source["path"]) == source["sha256"]
    save("manifest.json", {
        "code_sha256": training.sha(Path(__file__)),
        "sources": {str(path.relative_to(ROOT)): training.sha(path) for path in sources},
        "fractions": ALPHAS, "seeds": SEEDS,
        "policy": "No retraining; compare fixed weights. Known-label training branch remains separate.",
    })
    valid = pd.read_parquet(ROOT / "clean_round2/validation_samples.parquet")
    original = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet")
    old = np.load(ROOT / "clean_fttoken/selected_oof.npz")
    z = np.load(previous / "oof.npz")
    assert np.array_equal(valid.index, old["row_index"])
    assert np.array_equal(original.rally_uid, z["rally_uid"][:len(original)])
    foldmap = pd.DataFrame({"match": original.match, "fold": z["fold"][:len(original)]})
    foldmap = foldmap.drop_duplicates().set_index("match").fold
    assert foldmap.index.is_unique
    valid_folds = valid.match.map(foldmap)
    assert valid_folds.notna().all()
    names = training.recipe.joint.read(ROOT / "clean_recipe/second_source_verification.json")["features"]
    assert not set(names) & {"match", "rally_uid", "target_strikeNumber", "y_serverGetPoint"}
    # Verify the reconstructed source split across BOTH official and known rows.
    known = pd.read_csv(previous / "verified_known_labels.csv")
    combined_match = np.r_[original.match, known.match]
    assert len(combined_match) == len(z["fold"])
    new = np.zeros(len(valid))
    for fold, (tr, va) in enumerate(GroupKFold(5).split(combined_match, groups=combined_match)):
        assert np.all(z["fold"][va] == fold)
        assert set(combined_match[tr]).isdisjoint(combined_match[va])
        mask = valid_folds.to_numpy() == fold
        assert set(valid.loc[mask, "match"]).isdisjoint(combined_match[tr])
        model = joblib.load(previous / f"fold{fold}.joblib")
        assert model.feature_name_ == names
        new[mask] = training.probability(model, valid.loc[mask, names].astype(float))
    test = pd.read_csv(training.recipe.ref.first.DATA / "test_new.csv")
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    y = valid.y_serverGetPoint.to_numpy(int)
    predictions = {str(a): (1-a)*old["server"] + a*new for a in ALPHAS}
    weights, coverage = [], {}
    for seed in SEEDS:
        mask = valid[f"seed_{seed}"].to_numpy(bool)
        assert valid.loc[mask, "rally_uid"].is_unique
        weight = np.zeros(len(valid))
        weight[mask] = training.recipe.weights(valid.loc[mask, "prefix_len"].to_numpy(), dist)
        weights.append(weight)
        missing = sorted(set(dist.index) - set(valid.loc[mask, "prefix_len"]))
        coverage[str(seed)] = {"rallies": int(mask.sum()), "missing_lengths": missing,
                               "missing_test_fraction": float(dist.reindex(missing).sum())}
    official = {}
    for a in ALPHAS:
        values = [float(roc_auc_score(y, predictions[str(a)], sample_weight=w)) for w in weights]
        official[str(a)] = {"seed_auc": dict(zip(map(str, SEEDS), values)), "mean_auc": float(np.mean(values))}
    print("Official match-heldout comparison", official, flush=True)
    base = pd.read_csv(ROOT / "clean_recipe/submission_dqlpoint_keepwin.csv")
    known_baseline = base.set_index("rally_uid").loc[known.rally_uid].serverGetPoint.to_numpy()
    known_new = z["probability"][len(original):]
    assert np.array_equal(z["rally_uid"][len(original):], known.rally_uid)
    assert np.array_equal(z["label"][len(original):], known.y_serverGetPoint)
    known_y = known.y_serverGetPoint.to_numpy(int)
    known_predictions = {str(a): (1-a)*known_baseline + a*known_new for a in ALPHAS}
    known_auc = {key: float(roc_auc_score(known_y, p)) for key, p in known_predictions.items()}
    print("Known-subset match-heldout comparison", known_auc, flush=True)
    intervals = paired_intervals(y, predictions, valid.match.to_numpy(), weights, 216041)
    known_intervals = paired_intervals(known_y, known_predictions, known.match.to_numpy(),
                                       [np.ones(len(known))], 216042)
    for a in ALPHAS:
        key = str(a)
        official[key]["delta_auc_vs_50"] = official[key]["mean_auc"] - official["0.5"]["mean_auc"]
        official[key]["delta_score_if_ap_fixed"] = .2 * official[key]["delta_auc_vs_50"]
        official[key]["paired_match_delta_auc_95pct"] = intervals[key]
    save("scores.json", {"official_development": official, "known_match_heldout_auc": known_auc,
                         "known_paired_delta_auc_95pct_vs_50": known_intervals, "coverage": coverage})
    np.savez_compressed(OUT / "validation_predictions.npz", row_index=valid.index,
                        rally_uid=valid.rally_uid, new_model=new, old_model=old["server"], label=y)
    # Inference candidates are generated for review, not selected using fitted labels.
    tz = np.load(previous / "test_predictions.npz")
    ft = np.load(ROOT / "clean_fttoken/test_predictions.npz")
    aligned = base.set_index("rally_uid").loc[tz["rally_uid"]].reset_index()
    assert np.array_equal(ft["rally_uid"], tz["rally_uid"])
    assert np.allclose(ft["server"], aligned.serverGetPoint, rtol=0, atol=1e-15)
    candidates, fitted_known = {}, {}
    ki = pd.Index(tz["rally_uid"]).get_indexer(known.rally_uid)
    assert (ki >= 0).all()
    for a in ALPHAS:
        p = (1-a)*aligned.serverGetPoint.to_numpy() + a*tz["server"]
        fitted_known[str(a)] = float(roc_auc_score(known_y, p[ki]))
        if a == 0:
            continue
        result = aligned.copy()
        result["serverGetPoint"] = p
        result = result.set_index("rally_uid").loc[base.rally_uid].reset_index()
        path = OUT / f"submission_sgp_{int(round(a*100)):03d}.csv"
        result.to_csv(path, index=False, lineterminator="\n")
        check = pd.read_csv(path)
        assert len(check) == 1845 and check.rally_uid.is_unique and not check.isna().any().any()
        assert check.serverGetPoint.between(0, 1).all()
        for name in ("rally_uid", "actionId", "pointId"):
            assert np.array_equal(check[name], base[name])
        assert np.allclose(check.serverGetPoint, result.serverGetPoint, rtol=0, atol=1e-15)
        if a == .5:
            previous50 = pd.read_csv(previous / "submission_known_sgp_blend.csv")
            pd.testing.assert_frame_equal(check, previous50, rtol=0, atol=1e-15)
        candidates[str(a)] = {"path": path.name, "sha256": training.sha(path),
                              "new_model_weight": a, "action_changes": 0, "point_changes": 0}
    save("known_training_fit_diagnostic.json", {"auc": fitted_known,
         "warning": "Final new model trained on these labels; resubstitution diagnostic ONLY, not validation."})
    best = max(ALPHAS, key=lambda a: official[str(a)]["mean_auc"])
    best_known = max(ALPHAS, key=lambda a: known_auc[str(a)])
    choice = .5 if best == .5 and best_known == .5 else best
    save("selection.json", {"official_best_weight": best, "known_heldout_best_weight": best_known,
                            "recommended_weight": choice, "actual_new_online_scores": None,
                            "rationale": "Use held-out predictions; never select solely from training-fit AUC."})
    save("verification.json", {"status": "PASS", "official_rows": len(valid),
         "official_rallies": int(valid.rally_uid.nunique()), "official_matches": int(valid.match.nunique()),
         "known_rallies": len(known), "known_matches": int(known.match.nunique()),
         "all_evaluation_matches_excluded_from_new_model_training": True,
         "baseline_test_winner_reproduced": True, "previous_50pct_candidate_reproduced": True,
         "candidates": candidates, "no_direct_answer_overrides": True})
    lines = ["# 勝負融合比例的本地資料比較", "",
        "比較新勝負模型占 50%、65%、75%、100%，另列原勝負 0% 作參考。球種與落點固定為原 0.37846 版。使用者回報 50% 版約 0.398；未提供完整小數位，檔名按前次推薦推定。", "",
        "## 未見比賽的比較", "",
        f"官方既有開發集有 {valid.rally_uid.nunique():,} 個回合、{valid.match.nunique()} 場比賽，三組切點種子各取每回合一個切點，按目前測試前綴長度分布加權 AUC，再取三組平均。新模型預測由對應比賽未參與訓練的折模型產生；原勝負使用 FT-token 支線已保存的比賽折外預測。兩支線的訓練資料量和分組配置不同，但各自都排除了被評估的整場比賽。", "",
        "另列已知測試子集 1,236 回合、55 場的比賽留出結果。此處新模型也排除了整場比賽，沒有用全量模型對已看過答案計分。舊模型只用官方 train，未訓練這批回合。", "",
        "| 新模型比例 | 官方開發集平均 AUC | 已知子集比賽留出 AUC | 官方 AUC 相對 50% |",
        "|---|---:|---:|---:|"]
    for a in ALPHAS:
        item = official[str(a)]
        lines.append(f"| {a:.0%} | {item['mean_auc']:.6f} | {known_auc[str(a)]:.6f} | {item['delta_auc_vs_50']:+.6f} |")
    lines.extend(["", "## 判斷", "",
        f"官方開發集最佳比例為 {best:.0%}，已知子集比賽留出最佳比例為 {best_known:.0%}。目前建議保留 {choice:.0%}，不因提高比例就預期超過 0.4。此比較的三組切點共享回合，不是三份獨立資料；開發集已用於過往實驗，也不是新盲測。", "",
        "以完整比賽配對重抽樣 300 次，以下是相對 50% 的官方開發集 AUC 差異 95% 百分位區間；未涵蓋先前候選選擇的偏差。", "",
        "| 新模型比例 | AUC 差異區間 |", "|---|---:|"])
    for a in [.65, .75, 1.]:
        lo, hi = intervals[str(a)]
        lines.append(f"| {a:.0%} | [{lo:+.6f}, {hi:+.6f}] |")
    lines.extend(["", "## 已看過答案的擬合診斷", "",
        "全量新模型已訓練過 1,236 個已知測試答案。在這批資料提高新模型比例後的 AUC 可能上升，這是已知資料擬合，不能當作對其餘 609 個未知回合的改善證據。為避免混淆，僅另存 known_training_fit_diagnostic.json，不用來選比例。", "",
        "## 產出", "",
        "保存四個比例的提交對照檔；50% 與先前提交版數值已逐筆重現。65%、75%、100% 尚無新線上分數，也不標為更佳版。全部 1,845 筆、順序、球種、落點與勝負範圍均已核對。原最佳提交檔和模型保持不變。", "",
        "本分支使用已知舊測試勝負訓練，仍屬含測試答案的獨立實驗。勝負 AUC 的變化乘 0.2 只表示同一驗證資料、固定 AP 時的總分差異，不能直接加到使用者回報的 0.398 預測排行榜分數。"])
    (OUT / "比較結果.md").write_text("\n".join(lines), encoding="utf-8")
    print("Validation complete; recommended new-model weight", choice, intervals, flush=True)


if __name__ == "__main__":
    main()
