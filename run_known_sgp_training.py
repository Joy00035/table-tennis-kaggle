"""Explicitly contaminated research branch: train with verified old-test winners."""
import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import run_clean_recipe as recipe

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "known_sgp_training"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fit(x, y, weight, tag):
    path = OUT / f"{tag}.joblib"
    if path.exists():
        return joblib.load(path)
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=240, learning_rate=.035,
        num_leaves=31, min_child_samples=30, colsample_bytree=.9,
        reg_alpha=.05, reg_lambda=.2, n_jobs=6, verbosity=-1,
        random_state=4026, deterministic=True, force_col_wise=True,
    )
    model.fit(x, y, sample_weight=weight / weight.mean())
    temporary = path.with_suffix(".tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)
    return model


def probability(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def main():
    OUT.mkdir(exist_ok=True)
    data = recipe.ref.first.DATA
    source_paths = {
        "train": data / "train.csv", "test": data / "test_new.csv",
        "old": data / "Reference_Only_Old_Test_Data/test.csv",
        "features": ROOT / "samson/artifacts/prefix_train_v2.parquet",
        "best": ROOT / "clean_recipe/submission_dqlpoint_keepwin.csv",
        "feature_spec": ROOT / "clean_recipe/second_source_verification.json",
    }
    manifest = {
        "code_sha256": sha(Path(__file__)),
        "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}
                   for name, path in source_paths.items()},
        "policy": "EXPLICIT TEST-LABEL AUGMENTATION; not a leakage-free experiment",
        "direct_target_labels_used": False, "external_data_used": False,
        "direct_prediction_overrides": False,
        "fixed_blend": {"previous_best": .5, "new_model": .5},
        "weighting": "each rally has equal total training weight; no class reweighting",
        "validation": "5-fold GroupKFold by match over official and verified old-test rows",
    }
    if (OUT / "manifest.json").exists():
        assert json.loads((OUT / "manifest.json").read_text(encoding="utf-8")) == manifest
    save("manifest.json", manifest)
    train = pd.read_csv(source_paths["train"])
    test = pd.read_csv(source_paths["test"])
    old = pd.read_csv(source_paths["old"])
    common = test.loc[test.rally_uid.isin(old.rally_uid)].sort_values(
        ["rally_uid", "strikeNumber"]).reset_index(drop=True)
    ordered_old = old.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(common, ordered_old[list(test.columns)], check_exact=True)
    assert old.groupby("rally_uid").serverGetPoint.nunique().eq(1).all()
    assert set(old.serverGetPoint) == {0, 1}
    assert set(train.rally_uid).isdisjoint(old.rally_uid)
    label = old.groupby("rally_uid").serverGetPoint.first()
    official = pd.read_parquet(source_paths["features"])
    # Confirm cached official winner targets from raw data before augmentation.
    official_label = train.groupby("rally_uid").serverGetPoint.first()
    assert np.array_equal(official.y_serverGetPoint, official.rally_uid.map(official_label))
    target = recipe.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    names = json.loads(source_paths["feature_spec"].read_text(encoding="utf-8"))["features"]
    assert len(names) == 193 and not set(names) & {
        "serverGetPoint", "y_serverGetPoint", "y_actionId", "y_pointId",
        "rally_uid", "match", "fold", "target_strikeNumber",
    }
    extra = target.loc[target.rally_uid.isin(label.index)].copy()
    extra["y_serverGetPoint"] = extra.rally_uid.map(label).astype(int)
    assert len(extra) == 1236 and len(common) == 3589
    extra[["rally_uid", "match", "prefix_len", "y_serverGetPoint"]].to_csv(
        OUT / "verified_known_labels.csv", index=False, lineterminator="\n")
    columns = names + ["rally_uid", "match", "y_serverGetPoint"]
    frame = pd.concat([official[columns], extra[columns]], ignore_index=True)
    x = frame[names].astype(float)
    y = frame.y_serverGetPoint.to_numpy(int)
    weight = 1 / frame.groupby("rally_uid").rally_uid.transform("size").to_numpy(float)
    oof = np.zeros(len(frame))
    folds = np.full(len(frame), -1)
    for fold, (tr, va) in enumerate(GroupKFold(5).split(frame, groups=frame.match)):
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
        print(f"Training winner fold {fold + 1}/5: train={len(tr)}, valid={len(va)}", flush=True)
        model = fit(x.iloc[tr], y[tr], weight[tr], f"fold{fold}")
        assert model.feature_name_ == names
        oof[va] = probability(model, x.iloc[va])
        folds[va] = fold
    assert (folds >= 0).all() and np.isfinite(oof).all()
    np.savez_compressed(OUT / "oof.npz", rally_uid=frame.rally_uid,
                        fold=folds, probability=oof, label=y, weight=weight)
    known_slice = np.arange(len(frame)) >= len(official)
    scores = {
        "official_match_heldout_rally_weighted_auc": float(roc_auc_score(
            y[~known_slice], oof[~known_slice], sample_weight=weight[~known_slice])),
        "known_test_match_heldout_auc": float(roc_auc_score(y[known_slice], oof[known_slice])),
        "warning": "Known subset is a development subset now; no independent test-score estimate.",
    }
    print("Training full winner model", scores, flush=True)
    final = fit(x, y, weight, "final")
    p = probability(final, target[names].astype(float))
    reloaded = probability(joblib.load(OUT / "final.joblib"), target[names].astype(float))
    assert np.allclose(p, reloaded, rtol=0, atol=1e-15)
    np.savez_compressed(OUT / "test_predictions.npz", rally_uid=target.rally_uid, server=p)
    baseline = pd.read_csv(source_paths["best"])
    aligned = baseline.set_index("rally_uid").loc[target.rally_uid].reset_index()
    candidates = {}
    for name, new_weight in (("submission_known_sgp_blend.csv", .5),
                             ("submission_known_sgp_model.csv", 1.)):
        result = aligned.copy()
        result["serverGetPoint"] = (1-new_weight)*aligned.serverGetPoint + new_weight*p
        result = result.set_index("rally_uid").loc[baseline.rally_uid].reset_index()
        path = OUT / name
        result.to_csv(path, index=False, lineterminator="\n")
        readback = pd.read_csv(path)
        assert len(readback) == 1845 and readback.rally_uid.is_unique
        for column in ("rally_uid", "actionId", "pointId"):
            assert np.array_equal(readback[column], baseline[column])
        assert not readback.isna().any().any() and readback.serverGetPoint.between(0, 1).all()
        assert np.allclose(readback.serverGetPoint, result.serverGetPoint, rtol=0, atol=1e-15)
        candidates[name] = {"sha256": sha(path), "new_model_weight": new_weight,
                            "action_changes": 0, "point_changes": 0,
                            "winner_changes": int(readback.serverGetPoint.ne(baseline.serverGetPoint).sum())}
    save("scores.json", scores)
    save("verification.json", {"status": "PASS", "exact_matching_visible_rows": len(common),
         "known_rallies": len(extra), "unknown_test_rallies": len(target)-len(extra),
         "official_rallies": int(official.rally_uid.nunique()),
         "combined_matches": int(frame.match.nunique()), "features": len(names),
         "group_disjoint": True, "checkpoints_reloaded": True, "candidates": candidates})
    # User-reported results are kept separate from local metrics.
    save("leaderboard_feedback.json", {"source": "user reported; not independently fetched",
         "best": {"path": str(source_paths["best"].relative_to(ROOT)), "score": .37846},
         "rejected_candidates": {
             "clean_extra_cat/submission_extra_cat_selected.csv": .36775,
             "clean_extra_cat/submission_cat_action_phase_point.csv": .36765}})
    report = f"""# 已確認舊測試勝負加入訓練的獨立實驗

使用者已明確要求加入確定的洩漏結果，本實驗不再宣稱無洩漏。舊資料 README 明示可自行將 serverGetPoint 用於研究或模型設計。本輪只使用這個可確認的勝負標籤；不使用錯配的 direct_target_labels.csv、外部推測標籤，也沒有把答案直接覆寫到提交欄位。

## 來源核對

1,236 回合、3,589 筆可見擊球與 test_new.csv 的全部 17 欄逐列完全一致。每回合勝負標籤唯一，且 UID 與官方訓練回合沒有交集。它們只提供勝負答案，不提供下一拍球種或落點。其餘 609 個測試回合沒有這批已知標籤。

## 訓練與驗證

官方 prefix_train_v2 的每回合五個切點，加上 1,236 個目前實際測試前綴與已確認勝負。193 個可見特徵，移除 UID、match 與所有答案欄。每回合總訓練權重相同。LightGBM 固定 240 棵樹、31 葉、學習率 0.035，完成按 match 分組的五折與全量重訓。

- 官方訓練回合的按比賽留出、每回合加權 AUC：{scores['official_match_heldout_rally_weighted_auc']:.6f}。
- 已知測試子集的按比賽留出 AUC：{scores['known_test_match_heldout_auc']:.6f}。

留出比賽的全部官方與新增回合一起排除，沒有將其勝負放進該折模型。以上只評估這個新勝負模型；已知測試子集現在已成開發資料，不能作獨立測試分數。五折也無法保證對 609 個無答案回合的效果。

## 提交檔

- submission_known_sgp_blend.csv：事前固定 50% 新勝負模型＋50% 原最佳勝負。
- submission_known_sgp_model.csv：100% 新勝負模型，供單獨比較。

兩份都沿用使用者回報 0.37846 版的球種、落點，未採用已掉分的 CatBoost 球種。所有勝負值來自模型推論，未直接填入 0/1 答案。這是訓練增補，不等同直接利用已知答案計分。新候選線上分數未知，不保證超過 0.37846。

## 前一輪線上回饋

使用者回報 CatBoost 全選版 0.36775、CatBoost 球種＋分階段落點 0.36765，均低於 0.37846；暫停推薦這兩份。兩份球種完全相同，均更動 131 筆，勝負也完全相同。兩次成績僅能推得其落點在當次線上評估的總分貢獻非常接近，不能分別推斷球種與落點相對原最佳版的損益。重新校正球種類別先驗 beta 由 0.25 變成 0，類別 8 的預測由 13 筆降到 2 筆，是值得檢查的分布變動，尚非掉分原因的證明。

原最佳檔案、舊權重與無洩漏實驗均保留。模型、輸入雜湊、逐折預測和提交檔檢查結果在本目錄。
"""
    (OUT / "實驗結果.md").write_text(report, encoding="utf-8")
    print("Completed verified-label training and candidate checks", scores, candidates, flush=True)


if __name__ == "__main__":
    main()
