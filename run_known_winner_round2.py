"""Run the preregistered player-category, masking, and winner-only GRU experiments."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import known_winner_models as models
import run_known_sgp_training as previous

ROOT = previous.ROOT
OUT = ROOT / "known_winner_round2"
KINDS = ["M0", "M1a", "M1b", "M2"]
SEEDS = [11, 22, 33]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def log(message):
    print(message, flush=True)
    with (OUT / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def stress_scope(frame):
    # Selection uses identities/sex only, before inspecting outcomes or model results.
    matches = frame[["match", "sex", "first_gamePlayerId", "first_gamePlayerOtherId"]].copy()
    matches[["first_gamePlayerId", "first_gamePlayerOtherId"]] = np.sort(
        matches[["first_gamePlayerId", "first_gamePlayerOtherId"]].to_numpy(), axis=1)
    matches = matches.drop_duplicates()
    assert matches.match.is_unique
    rng = np.random.default_rng(216043)
    players, chosen = set(), []
    for sex in (1, 2):
        options = matches.loc[matches.sex.eq(sex)].sort_values("match")
        accepted = 0
        for index in rng.permutation(len(options)):
            row = options.iloc[index]
            pair = {int(row.first_gamePlayerId), int(row.first_gamePlayerOtherId)}
            if pair.isdisjoint(players):
                players.update(pair)
                chosen.append(int(row.match))
                accepted += 1
                if accepted == 3:
                    break
        assert accepted == 3
    contains = matches.first_gamePlayerId.isin(players) | matches.first_gamePlayerOtherId.isin(players)
    held_matches = sorted(int(v) for v in matches.loc[contains, "match"])
    return {"held_players": sorted(players), "seed_matches": chosen, "held_matches": held_matches,
            "selection_seed": 216043, "selection_uses_outcomes": False,
            "noninferiority_mean_auc_tolerance": .002}


def data():
    source = read(previous.OUT / "manifest.json")
    assert previous.sha(ROOT / "run_known_sgp_training.py") == source["code_sha256"]
    for item in source["inputs"].values():
        assert previous.sha(ROOT / item["path"]) == item["sha256"]
    raw = pd.read_csv(previous.recipe.ref.first.DATA / "train.csv")
    old = pd.read_csv(previous.recipe.ref.first.DATA / "Reference_Only_Old_Test_Data/test.csv")
    test = pd.read_csv(previous.recipe.ref.first.DATA / "test_new.csv")
    assert set(raw.rally_uid).isdisjoint(old.rally_uid)
    common = test.loc[test.rally_uid.isin(old.rally_uid)].sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(common, old.sort_values(["rally_uid", "strikeNumber"])[list(test)].reset_index(drop=True))
    original = pd.read_parquet(ROOT / "samson/artifacts/prefix_train_v2.parquet")
    names = read(ROOT / "clean_recipe/second_source_verification.json")["features"]
    assert len(names) == 193 and not set(names) & {
        "rally_uid", "match", "target_strikeNumber", "serverGetPoint", "y_serverGetPoint"}
    target = previous.recipe.build_test_dataset(test).sort_values("rally_uid").reset_index(drop=True)
    known = target.loc[target.rally_uid.isin(old.rally_uid)].copy()
    labels = old.groupby("rally_uid").serverGetPoint.first()
    assert old.groupby("rally_uid").serverGetPoint.nunique().eq(1).all()
    known["y_serverGetPoint"] = known.rally_uid.map(labels).astype(int)
    columns = names + ["rally_uid", "match", "y_serverGetPoint"]
    frame = pd.concat([original[columns], known[columns]], ignore_index=True)
    weight = 1 / frame.groupby("rally_uid").rally_uid.transform("size").to_numpy(float)
    old_oof = np.load(previous.OUT / "oof.npz")
    assert np.array_equal(old_oof["rally_uid"], frame.rally_uid)
    assert np.array_equal(old_oof["label"], frame.y_serverGetPoint)
    splits = list(GroupKFold(5).split(frame, groups=frame.match))
    for f, (tr, va) in enumerate(splits):
        assert np.all(old_oof["fold"][va] == f)
        assert set(frame.iloc[tr].match).isdisjoint(frame.iloc[va].match)
    valid = pd.read_parquet(ROOT / "clean_round2/validation_samples.parquet")
    saved = np.load(ROOT / "known_sgp_blend_validation/validation_predictions.npz")
    assert np.array_equal(saved["row_index"], valid.index)
    foldmap = pd.DataFrame({"match": frame.match, "fold": old_oof["fold"]}).drop_duplicates()
    assert foldmap.match.is_unique
    vf = valid.match.map(foldmap.set_index("match").fold).to_numpy(int)
    dist = test.groupby("rally_uid").size().value_counts(normalize=True)
    eval_weights = []
    for seed in SEEDS:
        mask = valid[f"seed_{seed}"].to_numpy(bool)
        w = np.zeros(len(valid))
        w[mask] = previous.recipe.weights(valid.loc[mask, "prefix_len"].to_numpy(), dist)
        assert valid.loc[mask, "rally_uid"].is_unique
        eval_weights.append(w)
    stress = stress_scope(frame)
    train_stress = ~frame.match.isin(stress["held_matches"]).to_numpy()
    assert set(models.vocabulary(frame.loc[train_stress], names)).isdisjoint(stress["held_players"])
    one = frame.drop_duplicates("rally_uid", keep="first")
    test_stress = one.loc[one.match.isin(stress["held_matches"])].reset_index(drop=True)
    assert test_stress.rally_uid.is_unique
    stress_weight = previous.recipe.weights(test_stress.prefix_len.to_numpy(), dist)
    return {"raw": raw, "old": old, "test": test, "frame": frame, "known": known,
            "original_count": len(original), "weight": weight, "names": names, "target": target,
            "splits": splits, "valid": valid, "vf": vf, "dist": dist, "eval_weights": eval_weights,
            "old_oof": old_oof["probability"], "old_valid": saved["new_model"],
            "ft_valid": saved["old_model"], "stress": stress,
            "stress_train": train_stress, "stress_frame": test_stress, "stress_weight": stress_weight}


def manifest(d):
    paths = [ROOT / "run_known_winner_round2.py", ROOT / "known_winner_models.py",
             ROOT / "勝負模型下一輪實驗計畫.md", previous.OUT / "manifest.json",
             previous.OUT / "oof.npz", previous.OUT / "test_predictions.npz",
             ROOT / "known_sgp_blend_validation/validation_predictions.npz",
             ROOT / "clean_fttoken/selected_oof.npz", ROOT / "clean_fttoken/test_predictions.npz",
             ROOT / "clean_round2/validation_samples.parquet",
             ROOT / "clean_recipe/second_source_verification.json",
             previous.OUT / "submission_known_sgp_blend.csv"]
    value = {"input_hashes": {str(p.relative_to(ROOT)): previous.sha(p) for p in paths},
             "known_source_hashes": read(previous.OUT / "manifest.json")["inputs"],
             "stress": d["stress"], "kinds": KINDS, "epochs": models.EPOCHS,
             "seed": models.SEED, "fixed_new_weight": .5,
             "policy": "Explicit known-test winner augmentation; no AP changes or answer overrides",
             "selection": "mean improvement, >=2 seeds, paired 95% lower>0, stress mean>=-0.002 and CI upper>=0"}
    path = OUT / "manifest.json"
    if path.exists():
        assert read(path) == value, "Different cached experiment; do not reuse checkpoints"
    save(path, value)
    save(OUT / "player_stress_split.json", d["stress"])


def weights_subset(d, positions):
    # Splits remove whole rallies/matches, so the original per-rally sums remain one.
    return d["weight"][positions]


def run_stage(d, kind, sequences=None):
    folder = OUT / kind
    folder.mkdir(exist_ok=True)
    if kind == "M0":
        oof, valid = d["old_oof"], d["old_valid"]
    else:
        oof, valid = np.zeros(len(d["frame"])), np.zeros(len(d["valid"]))
        unseen = np.zeros(len(valid), int)
        for fold, (tr, va) in enumerate(d["splits"]):
            mask = d["vf"] == fold
            allowed = d["frame"].iloc[tr]
            assert set(allowed.match).isdisjoint(d["valid"].loc[mask, "match"])
            seen = models.vocabulary(allowed, d["names"])
            unseen[mask] = (~d["valid"].loc[mask, ["first_gamePlayerId", "first_gamePlayerOtherId"]].isin(seen)).sum(axis=1)
            cache = folder / f"fold{fold}_predictions.npz"
            if cache.exists():
                z = np.load(cache)
                assert np.array_equal(z["positions"], va) and np.array_equal(z["valid_positions"], np.flatnonzero(mask))
                oof[va], valid[mask] = z["oof"], z["valid"]
                continue
            log(f"{kind}: train match fold {fold+1}/5, rows={len(tr)}")
            if kind == "M2":
                model = models.gru_fit(sequences, allowed, weights_subset(d, tr), folder/f"fold{fold}.pt", log)
                p = models.gru_predict(model, sequences, d["frame"].iloc[va])
                v = models.gru_predict(model, sequences, d["valid"].loc[mask])
            else:
                model = models.tree_fit(allowed, d["names"], weights_subset(d, tr), kind, folder/f"fold{fold}.joblib")
                p = models.tree_predict(model, d["frame"].iloc[va])
                v = models.tree_predict(model, d["valid"].loc[mask])
            oof[va], valid[mask] = p, v
            np.savez_compressed(cache, positions=va, valid_positions=np.flatnonzero(mask), oof=p, valid=v)
            save(folder/f"fold{fold}_scope.json", {"train_matches": sorted(int(v) for v in allowed.match.unique()),
                 "seen_players": seen, "validation_matches": sorted(int(v) for v in d["frame"].iloc[va].match.unique())})
            log(f"{kind}: match fold {fold+1}/5 finished")
    stress_path = folder / "stress_predictions.npz"
    if stress_path.exists():
        z = np.load(stress_path)
        assert np.array_equal(z["rally_uid"], d["stress_frame"].rally_uid)
        stress_probability = z["probability"]
    else:
        allowed = d["frame"].loc[d["stress_train"]]
        weight = d["weight"][d["stress_train"]]
        log(f"{kind}: train player-holdout stress model, train rallies={allowed.rally_uid.nunique()}, eval rallies={len(d['stress_frame'])}")
        if kind == "M2":
            model = models.gru_fit(sequences, allowed, weight, folder/"stress.pt", log)
            stress_probability = models.gru_predict(model, sequences, d["stress_frame"])
        else:
            model = models.tree_fit(allowed, d["names"], weight, kind, folder/"stress.joblib")
            stress_probability = models.tree_predict(model, d["stress_frame"])
        np.savez_compressed(stress_path, rally_uid=d["stress_frame"].rally_uid, probability=stress_probability)
    np.savez_compressed(folder/"predictions.npz", row_index=d["valid"].index, oof=oof, valid=valid, stress=stress_probability)
    report = metrics(d, oof, valid, stress_probability)
    save(folder/"scores.json", report)
    log(f"{kind}: completed, official blend AUC={report['official_blend_mean_auc']:.6f}, known heldout={report['known_blend_auc']:.6f}, stress={report['stress_component_auc']:.6f}")


def auc(y, p, w=None):
    if w is None:
        keep = np.ones(len(y), bool)
    else:
        keep = w > 0
    if keep.sum() < 20 or len(np.unique(np.asarray(y)[keep])) < 2:
        return None
    return float(roc_auc_score(np.asarray(y)[keep], np.asarray(p)[keep], sample_weight=None if w is None else w[keep]))


def metrics(d, oof, valid, stress):
    p = .5*d["ft_valid"]+.5*valid
    y = d["valid"].y_serverGetPoint.to_numpy()
    scores = [auc(y, p, w) for w in d["eval_weights"]]
    base = pd.read_csv(ROOT / "clean_recipe/submission_dqlpoint_keepwin.csv").set_index("rally_uid")
    known_p = .5*base.loc[d["known"].rally_uid].serverGetPoint.to_numpy()+.5*oof[d["original_count"]:]
    slices = {}
    # These slices use the actual fold-local player availability of the new component.
    unseen = np.zeros(len(d["valid"]), int)
    for f, (tr, _) in enumerate(d["splits"]):
        mask = d["vf"] == f
        seen = models.vocabulary(d["frame"].iloc[tr], d["names"])
        unseen[mask] = (~d["valid"].loc[mask, ["first_gamePlayerId", "first_gamePlayerOtherId"]].isin(seen)).sum(axis=1)
    for name, mask in {"prefix_1": d["valid"].prefix_len.eq(1).to_numpy(),
                       "prefix_2": d["valid"].prefix_len.eq(2).to_numpy(),
                       "prefix_3plus": d["valid"].prefix_len.ge(3).to_numpy(),
                       "both_players_seen": unseen == 0, "at_least_one_unseen": unseen > 0}.items():
        values = [auc(y, p, w*mask) for w in d["eval_weights"]]
        slices[name] = {"rows": int(mask.sum()), "seed_auc": values,
                        "mean_auc": None if any(v is None for v in values) else float(np.mean(values))}
    held_seen = models.vocabulary(d["frame"].loc[d["stress_train"]], d["names"])
    missing = (~d["stress_frame"][["first_gamePlayerId", "first_gamePlayerOtherId"]].isin(held_seen)).sum(axis=1).to_numpy()
    stress_slices = {}
    for count in (1, 2):
        mask = missing == count
        stress_slices[str(count)] = {"rallies": int(mask.sum()),
            "auc": auc(d["stress_frame"].y_serverGetPoint.to_numpy(), stress, d["stress_weight"]*mask)}
    return {"official_blend_seed_auc": dict(zip(map(str, SEEDS), scores)),
            "official_blend_mean_auc": float(np.mean(scores)),
            "known_blend_auc": auc(d["known"].y_serverGetPoint.to_numpy(), known_p),
            "stress_component_auc": auc(d["stress_frame"].y_serverGetPoint.to_numpy(), stress, d["stress_weight"]),
            "official_slices": slices, "stress_player_slices": stress_slices}


def intervals(y, probabilities, groups, weights, seed):
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    gains = {kind: [] for kind in probabilities}
    for _ in range(300):
        count = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        totals = {}
        for kind, p in probabilities.items():
            values = [auc(y, p, w*count[inverse]) for w in weights]
            assert all(v is not None for v in values)
            totals[kind] = np.mean(values)
        for kind in gains:
            gains[kind].append(totals[kind]-totals["M0"])
    return {kind: np.quantile(value, [.025, .975]).tolist() for kind, value in gains.items()}


def summarize(d, stages):
    stages = [kind for kind in KINDS if (OUT/kind/"predictions.npz").exists()]
    saved = {kind: np.load(OUT/kind/"predictions.npz") for kind in stages}
    scores = {kind: read(OUT/kind/"scores.json") for kind in stages}
    expected = read(ROOT / "known_sgp_blend_validation/scores.json")["official_development"]["0.5"]["mean_auc"]
    assert abs(scores["M0"]["official_blend_mean_auc"]-expected) < 1e-12
    official_ci = intervals(d["valid"].y_serverGetPoint.to_numpy(),
        {k: .5*d["ft_valid"]+.5*z["valid"] for k, z in saved.items()},
        d["valid"].match.to_numpy(), d["eval_weights"], 216044)
    stress_ci = intervals(d["stress_frame"].y_serverGetPoint.to_numpy(),
        {k: z["stress"] for k, z in saved.items()}, d["stress_frame"].match.to_numpy(),
        [d["stress_weight"]], 216045)
    passing, decisions = [], {}
    for kind in stages:
        if kind == "M0":
            continue
        result = scores[kind]
        improved = sum(result["official_blend_seed_auc"][str(seed)] >
                       scores["M0"]["official_blend_seed_auc"][str(seed)] for seed in SEEDS)
        stress_delta = result["stress_component_auc"]-scores["M0"]["stress_component_auc"]
        passed = (result["official_blend_mean_auc"] > expected and improved >= 2 and
                  official_ci[kind][0] > 0 and stress_delta >= -.002 and stress_ci[kind][1] >= 0)
        decisions[kind] = {"improved_seeds": improved, "official_delta_auc_95pct": official_ci[kind],
                           "stress_delta_auc": stress_delta, "stress_delta_auc_95pct": stress_ci[kind],
                           "pass": bool(passed)}
        if passed:
            passing.append(kind)
    choice = max(passing, key=lambda k: scores[k]["official_blend_mean_auc"]) if passing else "M0"
    result = {"completed_stages": stages, "scores": scores, "decisions": decisions,
              "selected": choice, "selection_complete": len(stages) == len(KINDS),
              "existing_user_reported_score": "approximately 0.398; filename inferred from preceding recommendation",
              "online_new_score": None}
    save(OUT/"comparison.json", result)
    log(f"Selection among completed stages: {choice}, decisions={decisions}")
    return result


def deployment(d, result, sequences=None, test_sequences=None):
    kind = result["selected"]
    if kind == "M0":
        return {"selected_file": "known_sgp_training/submission_known_sgp_blend.csv",
                "new_submission_generated": False}
    folder = OUT / kind
    log(f"{kind}: training full deployment model after passing selection")
    if kind == "M2":
        model = models.gru_fit(sequences, d["frame"], d["weight"], folder/"final.pt", log)
        p = models.gru_predict(model, test_sequences, d["target"])
    else:
        model = models.tree_fit(d["frame"], d["names"], d["weight"], kind, folder/"final.joblib")
        p = models.tree_predict(model, d["target"])
    base = pd.read_csv(ROOT / "clean_recipe/submission_dqlpoint_keepwin.csv")
    out = base.set_index("rally_uid").loc[d["target"].rally_uid].reset_index()
    out["serverGetPoint"] = .5*out.serverGetPoint+.5*p
    out = out.set_index("rally_uid").loc[base.rally_uid].reset_index()
    path = OUT / f"submission_{kind}_selected.csv"
    out.to_csv(path, index=False, lineterminator="\n")
    check = pd.read_csv(path)
    for name in ("rally_uid", "actionId", "pointId"):
        assert np.array_equal(check[name], base[name])
    assert len(check) == 1845 and check.rally_uid.is_unique and not check.isna().any().any()
    assert check.serverGetPoint.between(0, 1).all()
    np.savez_compressed(folder/"test_predictions.npz", rally_uid=d["target"].rally_uid, server=p)
    return {"selected_file": str(path.relative_to(ROOT)), "sha256": previous.sha(path),
            "new_submission_generated": True, "action_changes": 0, "point_changes": 0}


def report(d, result, deploy):
    lines = ["# 勝負模型第二輪實驗結果", "",
        "球種、落點與 50% 新勝負融合比例固定。延續官方資料＋1,236 個已核對舊測試勝負標籤，這是含已知測試標籤的獨立分支。", "",
        "| 配置 | 官方開發集融合 AUC | 已知子集比賽留出融合 AUC | 球員留出子模型 AUC |",
        "|---|---:|---:|---:|"]
    for kind in result["completed_stages"]:
        s = result["scores"][kind]
        lines.append(f"| {kind} | {s['official_blend_mean_auc']:.6f} | {s['known_blend_auc']:.6f} | {s['stress_component_auc']:.6f} |")
    lines.extend(["", "M0 是原數值 ID LightGBM；M1a 使用折內球員類別及未知標記；M1b 再以固定 30% 機率按回合隱藏各球員身分；M2 是 48 維共享 GRU 加發接角色因果累計池化、單一勝負 BCE。M2 使用與樹模型完全相同的訓練切點和回合總權重，沒有增加終結拍或虛構下一拍標籤。", "",
        "官方開發集是既有 11,942 回合／172 場的三組切點，加權方式沿用前輪。已知子集的每個預測也排除該回合整場比賽。神經輸入只含可見前綴，發接比分轉成一致視角。", "",
        f"球員壓力測試事先固定留出 {len(d['stress']['held_players'])} 位球員，移除他們參與的全部 {len(d['stress']['held_matches'])} 場訓練比賽，評估 {len(d['stress_frame'])} 個回合。每個子模型（包括 M0）都在同一允許範圍另行訓練，沒有混入看過這些球員的 FT 模型。球員測試是預先固定的一組壓力測試，不代表 609 個未知答案回合的真實成績。", "",
        "## 選擇條件與結果", "",
        "保留規則：官方融合平均 AUC 提升、至少兩組切點提升、完整比賽配對重抽樣 300 次的差值區間下界大於零。球員留出子模型 AUC 平均差值須不低於 -0.002，且其差值區間上界不低於零。最後兩條將原計畫的『沒有明顯退步』在訓練前明確化並寫入 manifest。", "",
        "| 配置 | 官方 AUC 差值 95% 區間 | 球員留出 AUC 差值 | 通過 |", "|---|---:|---:|---|"])
    for kind, item in result["decisions"].items():
        lo, hi = item["official_delta_auc_95pct"]
        lines.append(f"| {kind} | [{lo:+.6f}, {hi:+.6f}] | {item['stress_delta_auc']:+.6f} | {'是' if item['pass'] else '否'} |")
    lines.extend(["", f"選中：{result['selected']}。部署檔案：{deploy['selected_file']}。",
        "", "以上均為本地開發／壓力測試結果。開發資料已被多輪使用，區間不涵蓋過往模型選擇偏差；本地 AUC 不能直接換算成新的排行榜總分。通過者仍須線上提交確認。原回報約 0.398 的檔案和所有原模型均保留。",
        "", "詳細分前綴與陌生球員切片、每折範圍、原始預測、選擇結果及來源雜湊見各配置 scores.json、fold*_scope.json、comparison.json 與 manifest.json。"])
    (OUT/"實驗結果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "trees", "gru", "report"], default="all")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    d = data()
    manifest(d)
    if args.stage in ("all", "trees"):
        for kind in ("M0", "M1a", "M1b"):
            run_stage(d, kind)
        partial = summarize(d, KINDS[:3])
        report(d, partial, {"selected_file": "known_sgp_training/submission_known_sgp_blend.csv"})
    sequences, test_sequences = None, None
    if args.stage in ("all", "gru"):
        sequences, test_sequences = models.sequence_data(d["raw"], d["old"], d["test"])
        run_stage(d, "M2", sequences)
    result = summarize(d, KINDS)
    if result["selection_complete"]:
        if result["selected"] == "M2" and sequences is None:
            sequences, test_sequences = models.sequence_data(d["raw"], d["old"], d["test"])
        deploy = deployment(d, result, sequences, test_sequences)
        save(OUT/"deployment.json", deploy)
        report(d, result, deploy)
    log("Requested experiment stages completed")


if __name__ == "__main__":
    main()
