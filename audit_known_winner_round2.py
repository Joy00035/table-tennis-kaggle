"""Reload each trained model, check fold scope and prefix independence, verify deployment."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import known_winner_models as models
import run_known_winner_round2 as run


def load_gru(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = models.RoleWinner(state["seen"])
    model.load_state_dict(state)
    return model.eval()


def compare(actual, expected):
    assert np.isfinite(actual).all() and ((actual >= 0) & (actual <= 1)).all()
    assert np.allclose(actual, expected, rtol=1e-6, atol=2e-7)


def sample_source(raw, ids):
    return raw.loc[raw.rally_uid.isin(ids)].copy()


def input_checks(d):
    # Winner labels may supervise training but must never be encoder inputs.
    sources = [sample_source(raw, raw.rally_uid.drop_duplicates().iloc[:2])
               for raw in (d["raw"], d["old"], d["test"])]
    changed = []
    for raw in sources:
        copy = raw.copy()
        copy["serverGetPoint"] = np.arange(len(copy)) % 2
        changed.append(copy)
    first = models.sequence_data(*sources)
    second = models.sequence_data(*changed)
    for left, right in zip(first, second):
        assert all(torch.equal(a, b) for a, b in zip(left["x"], right["x"]))
    allowed = d["frame"].iloc[d["splits"][0][0]]
    seen = models.vocabulary(allowed, d["names"])
    features = models.tree_features(allowed, d["names"], seen, hidden=True)
    pairs = []
    for c in (c for c in d["names"] if "Player" in c):
        pairs.append(pd.DataFrame({"uid": allowed.rally_uid.to_numpy(),
                                   "physical_id": allowed[c].to_numpy(),
                                   "masked_id": features[c].astype(int).to_numpy()}))
    pairs = pd.concat(pairs, ignore_index=True)
    assert pairs.groupby(["uid", "physical_id"]).masked_id.nunique().le(1).all()
    # An actually unseen identity must map to the same explicit UNK in every column.
    probe = allowed.loc[allowed.first_gamePlayerId.ne(allowed.first_gamePlayerOtherId)].iloc[:4].copy()
    server = probe.first_gamePlayerId.to_numpy(copy=True)
    for c in (c for c in d["names"] if "Player" in c):
        probe[c] = np.where(probe[c].to_numpy() == server, 999999, 999998)
    mapped = models.tree_features(probe, d["names"], seen)
    for c in (c for c in d["names"] if "Player" in c):
        assert mapped[c].astype(int).eq(0).all()
        assert mapped[c+"_is_known"].eq(0).all()


def causal_replay(model, dataset, frame):
    probe = frame.drop_duplicates("rally_uid").iloc[:12]
    rows, cuts = models.sequence_positions(dataset, probe)
    baseline = models.gru_predict(model, dataset, probe)
    row_tensor = torch.tensor(rows.copy())
    x = [v[row_tensor].clone() for v in dataset["x"]]
    for index, cut in enumerate(cuts):
        for field in (0, 2, 3):
            x[field][index, cut+1:] = 0
    meta = dataset["meta"].iloc[rows].reset_index(drop=True).copy()
    meta["length"] = cuts+1
    cropped = {"x": tuple(x), "meta": meta}
    compare(models.gru_predict(model, cropped, probe), baseline)


def main():
    torch.set_num_threads(3)
    d = run.data()
    manifest = run.read(run.OUT/"manifest.json")
    for relative, checksum in manifest["input_hashes"].items():
        assert run.previous.sha(run.ROOT/relative) == checksum
    result = run.read(run.OUT/"comparison.json")
    assert result["selection_complete"] and result["completed_stages"] == run.KINDS
    input_checks(d)
    sequences, test_sequences = models.sequence_data(d["raw"], d["old"], d["test"])
    checksums = {}
    for kind in run.KINDS:
        folder = run.OUT/kind
        saved = np.load(folder/"predictions.npz")
        assert np.array_equal(saved["row_index"], d["valid"].index)
        if kind != "M0":
            for fold, (tr, va) in enumerate(d["splits"]):
                scope = run.read(folder/f"fold{fold}_scope.json")
                train = d["frame"].iloc[tr]
                assert scope["seen_players"] == models.vocabulary(train, d["names"])
                assert set(scope["train_matches"]).isdisjoint(scope["validation_matches"])
                mask = np.flatnonzero(d["vf"] == fold)
                sample = mask[::43]
                if kind == "M2":
                    path = folder/f"fold{fold}.pt"
                    model = load_gru(path)
                    model_seen = torch.nonzero(model.seen, as_tuple=True)[0].tolist()
                    # Ambiguous source identities are intentionally omitted by the encoder.
                    train_rows, _ = models.sequence_positions(sequences, train)
                    expected = sorted(int(v) for v in sequences["x"][1][np.unique(train_rows)].unique().tolist() if v > 0)
                    assert model_seen == expected
                    p = models.gru_predict(model, sequences, d["valid"].iloc[sample])
                    q = models.gru_predict(model, sequences, d["frame"].iloc[va[::137]])
                    if fold == 0:
                        causal_replay(model, sequences, d["valid"].iloc[mask])
                else:
                    path = folder/f"fold{fold}.joblib"
                    model = joblib.load(path)
                    assert model["seen"] == scope["seen_players"]
                    assert len(model["model"].feature_name_) == 199
                    p = models.tree_predict(model, d["valid"].iloc[sample])
                    q = models.tree_predict(model, d["frame"].iloc[va[::137]])
                compare(p, saved["valid"][sample])
                compare(q, saved["oof"][va[::137]])
                checksums[str(path.relative_to(run.ROOT))] = run.previous.sha(path)
        else:
            for fold, (_, _) in enumerate(d["splits"]):
                sample = np.flatnonzero(d["vf"] == fold)[::71]
                model = joblib.load(run.previous.OUT/f"fold{fold}.joblib")
                compare(run.previous.probability(model, d["valid"].iloc[sample][d["names"]].astype(float)),
                        saved["valid"][sample])
        allowed = d["frame"].loc[d["stress_train"]]
        assert set(models.vocabulary(allowed, d["names"])).isdisjoint(d["stress"]["held_players"])
        if kind == "M2":
            path = folder/"stress.pt"
            model = load_gru(path)
            for player in d["stress"]["held_players"]:
                assert player >= len(model.seen) or not model.seen[player]
            p = models.gru_predict(model, sequences, d["stress_frame"].iloc[::31])
        else:
            path = folder/"stress.joblib"
            model = joblib.load(path)
            assert model["seen"] == models.vocabulary(allowed, d["names"])
            p = models.tree_predict(model, d["stress_frame"].iloc[::31])
        compare(p, saved["stress"][::31])
        checksums[str(path.relative_to(run.ROOT))] = run.previous.sha(path)
        print("Reproduced all checkpoints for", kind, flush=True)
    deployment = run.read(run.OUT/"deployment.json")
    selected = result["selected"]
    if selected == "M0":
        assert not deployment["new_submission_generated"]
        original_hashes = {key.replace("\\", "/"): value for key, value in manifest["input_hashes"].items()}
        assert run.previous.sha(run.ROOT/deployment["selected_file"]) == original_hashes["known_sgp_training/submission_known_sgp_blend.csv"]
    else:
        path = run.OUT/selected/("final.pt" if selected == "M2" else "final.joblib")
        model = load_gru(path) if selected == "M2" else joblib.load(path)
        p = (models.gru_predict(model, test_sequences, d["target"]) if selected == "M2" else
             models.tree_predict(model, d["target"]))
        base = pd.read_csv(run.ROOT/"clean_recipe/submission_dqlpoint_keepwin.csv")
        expected = base.set_index("rally_uid").loc[d["target"].rally_uid].copy()
        expected["serverGetPoint"] = .5*expected.serverGetPoint+.5*p
        expected = expected.loc[base.rally_uid].reset_index()
        actual = pd.read_csv(run.ROOT/deployment["selected_file"])
        pd.testing.assert_frame_equal(expected, actual, rtol=1e-7, atol=1e-12)
        checksums[str(path.relative_to(run.ROOT))] = run.previous.sha(path)
    run.save(run.OUT/"verification.json", {"status": "PASS", "selected": selected,
             "all_checkpoints_reproduced": True, "all_folds_match_disjoint": True,
             "player_stress_training_excludes_all_held_players": True,
             "winner_label_independence_of_inputs": True, "neural_causal_prefix_replay": 12,
             "identity_mask_consistent_across_cuts_and_columns": True,
             "existing_best_submission_unchanged": True, "checkpoint_hashes": checksums})
    report = run.OUT/"實驗結果.md"
    text = report.read_text(encoding="utf-8")
    if "## 複核結果" not in text:
        text += ("\n\n## 複核結果\n\n已重新載入本輪 19 個模型核對抽樣預測，"
                 "另重現沿用的五個基準折模型。比賽隔離、球員留出、身分隱藏一致性、"
                 "勝負標籤未進入輸入及 12 個神經前綴重播檢查通過。"
                 "原約 0.398 提交檔雜湊保持一致。完整權重雜湊與 PASS 紀錄見 verification.json。\n")
        report.write_text(text, encoding="utf-8")
    print("All model, data-scope, causality, and deployment audits passed", flush=True)


if __name__ == "__main__":
    main()
