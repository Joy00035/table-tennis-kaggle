"""Reload 18 point models and audit visible-only styles and three frozen-AP candidates."""
import joblib
import numpy as np
import pandas as pd

import point_upgrade_models as model
import run_point_upgrades as run


def equal_banks(left, right):
    assert left.keys() == right.keys()
    for key in left:
        pd.testing.assert_frame_equal(left[key], right[key], check_exact=True)


def feature_invariants(d):
    tr, va = d["splits"][0]
    train = d["frame"].iloc[tr]
    public = d["frame"].iloc[va]
    public = public.loc[public.seed.eq(11)].copy()
    probe = public.iloc[:8].copy()
    bank = d["visible"].bank(train, public)
    # Outcome/next-point labels are never consumed by visible-style construction.
    changed_train = train.copy()
    changed_public = public.copy()
    for frame in (changed_train, changed_public):
        frame["known_server_outcome"] = 1-frame.known_server_outcome
        frame["y_pointId"] = (frame.y_pointId+1) % 10
    changed_bank = d["visible"].bank(changed_train, changed_public)
    equal_banks(bank, changed_bank)
    a = model.features(probe, d["names"], "style", d["visible"], {"full": bank})
    changed_probe = probe.copy()
    changed_probe["known_server_outcome"] = 1-probe.known_server_outcome
    changed_probe["y_pointId"] = (probe.y_pointId+1) % 10
    pd.testing.assert_frame_equal(a, model.features(changed_probe, d["names"], "style", d["visible"], {"full": changed_bank}))
    # Alter hidden future strokes of one public query. Neither public banks nor
    # that query's local prefix is allowed to consume the altered rows.
    query = public.iloc[0]
    raw = pd.concat([d["raw"][list(d["test"])], d["test"]], ignore_index=True)
    mask = raw.rally_uid.eq(query.rally_uid) & raw.strikeNumber.gt(query.prefix_len)
    assert mask.any()
    raw.loc[mask, model.FIELDS] = 0
    alternate = model.VisibleStrokes(raw)
    equal_banks(bank, alternate.bank(train, public))
    pd.testing.assert_frame_equal(a, model.features(probe, d["names"], "style", alternate, {"full": bank}))
    # Even adding later observations from the SAME query match to the population
    # cannot change that query's profile, because its whole match is subtracted.
    expanded = public.copy()
    rows = d["visible"].raw
    length = int(rows.loc[rows.rally_uid.eq(query.rally_uid), "strikeNumber"].max())
    expanded.loc[expanded.rally_uid.eq(query.rally_uid), "prefix_len"] = length
    expanded_bank = d["visible"].bank(train, expanded)
    single = public.iloc[:1]
    pd.testing.assert_frame_equal(d["visible"].styles(single, bank), d["visible"].styles(single, expanded_bank))
    print("Style labels, hidden-future independence and same-match subtraction PASS", flush=True)


def main():
    d = run.prepare()
    manifest = run.read(run.OUT/"manifest.json")
    for relative, checksum in manifest["sha256"].items():
        assert run.sha(run.ROOT/relative) == checksum
    feature_invariants(d)
    saved = np.load(run.OUT/"oof.npz")
    assert np.array_equal(saved["rally_uid"], d["frame"].rally_uid)
    assert np.array_equal(saved["prefix_len"], d["frame"].prefix_len)
    checksums = {}
    for fold, (tr, va) in enumerate(d["splits"]):
        assert set(d["frame"].iloc[tr].match).isdisjoint(d["frame"].iloc[va].match)
        sample = va[::79]
        for kind, dimension in (("control", 193), ("conditioned", 194), ("style", 327)):
            path = run.OUT/kind/f"fold{fold}.joblib"
            bundle = joblib.load(path)
            scope = run.read(run.OUT/kind/f"fold{fold}_scope.json")
            assert set(scope["train_matches"]).isdisjoint(scope["held_matches"])
            assert bundle["names"] == d["names"]
            assert len(bundle["model"].feature_name_) == dimension
            assert not set(bundle["model"].feature_name_) & {"rally_uid", "match", "y_pointId", "y_serverGetPoint"}
            counts = np.bincount(d["frame"].iloc[tr].y_pointId.to_numpy(int), minlength=10)
            expected_weight = {int(c):float(np.sqrt(len(tr)/(10*counts[c]))) for c in np.flatnonzero(counts)}
            assert bundle["model"].get_params()["class_weight"] == expected_weight
            p = model.predict(bundle, d["frame"].iloc[sample], d["visible"])
            assert np.allclose(p, saved[kind][sample], rtol=1e-7, atol=1e-9)
            if kind == "style":
                # Reconstruct one independently selected public batch per fold.
                public = d["frame"].iloc[va]
                seed = model.SEEDS[fold]
                bank = d["visible"].bank(d["frame"].iloc[tr], public.loc[public.seed.eq(seed)])
                equal_banks(bank, bundle["banks"][str(seed)])
            checksums[str(path.relative_to(run.ROOT))] = run.sha(path)
        print(f"Reproduced all point checkpoints in fold {fold+1}/5", flush=True)
    full_saved = np.load(run.OUT/"test_raw.npz")
    assert np.array_equal(full_saved["rally_uid"], d["target"].rally_uid)
    assert np.array_equal(full_saved["known_test"], d["known_test"])
    full = {}
    for kind, dimension in (("control", 193), ("conditioned", 194), ("style", 327)):
        path = run.OUT/kind/"final.joblib"
        bundle = joblib.load(path)
        assert len(bundle["model"].feature_name_) == dimension
        if kind == "conditioned":
            p = np.zeros((len(d["target"]), 10))
            p[d["known_test"]] = model.predict(bundle, d["target"].loc[d["known_test"]], d["visible"])
            assert np.all(full_saved[kind][~d["known_test"]] == 0)
        else:
            p = model.predict(bundle, d["target"], d["visible"])
        assert np.allclose(p, full_saved[kind], rtol=1e-7, atol=1e-9)
        full[kind] = p
        checksums[str(path.relative_to(run.ROOT))] = run.sha(path)
    print("Full point model predictions reproduced", flush=True)
    # Recreate candidates from reloaded model outputs, not by copying saved classes.
    expected_files = run.read(run.OUT/"candidates.json")
    actual_files = run.candidates(d, full)
    assert expected_files == actual_files
    baseline = d["baseline"]
    known_ids = set(d["target"].loc[d["known_test"], "rally_uid"])
    for kind, info in actual_files.items():
        result = pd.read_csv(run.ROOT/info["path"])
        for column in ("rally_uid", "actionId"):
            assert np.array_equal(result[column], baseline[column])
        assert np.allclose(result.serverGetPoint, baseline.serverGetPoint, rtol=0, atol=1e-15)
        if kind == "conditioned":
            unknown = ~result.rally_uid.isin(known_ids)
            assert np.array_equal(result.loc[unknown, "pointId"], baseline.loc[unknown, "pointId"])
    hashes = {key.replace("\\", "/"): value for key, value in manifest["sha256"].items()}
    assert run.sha(run.ROOT/"known_sgp_training/submission_known_sgp_blend.csv") == hashes["known_sgp_training/submission_known_sgp_blend.csv"]
    run.save(run.OUT/"verification.json", {"status": "PASS", "model_count": len(checksums),
        "all_fold_and_full_predictions_reproduced": True,
        "style_target_label_independence": True, "style_hidden_future_independence": True,
        "style_excludes_query_match": True, "style_public_batches_single_cut_per_rally": True,
        "conditioned_unknown_609_point_outputs_unchanged": True,
        "all_candidate_action_and_winner_unchanged": True, "all_candidates_reconstructed": True,
        "source_baseline_unchanged": True, "checkpoint_sha256": checksums,
        "recipe_warning": "DQL original point upstream dependence remains; local recipe scores are diagnostics"})
    report = run.OUT/"實驗結果.md"
    text = report.read_text(encoding="utf-8")
    if "## 複核結果" not in text:
        text += ("\n\n## 複核結果\n\n18 個權重重新載入、三份提交重建、"
                 "風格特徵的目標標籤獨立性、隱藏未來不變性、整場比賽排除、"
                 "已知條件式版本的 609 個未知落點保持原樣等檢查全部通過。"
                 "原約 0.398 檔案雜湊保持一致。見 verification.json 的 PASS 紀錄。\n")
        report.write_text(text, encoding="utf-8")
    print("All 18 models and three controlled candidates audited PASS", flush=True)


if __name__ == "__main__":
    main()
