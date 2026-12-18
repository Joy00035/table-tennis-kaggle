"""Audit legacy source provenance and isolate external matches before augmentation."""
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import run_clean_round2 as ref
from extra_second import norm_another,build_extra_pairs

ROOT = ref.ROOT
OUT = ROOT/"clean_recipe"
CONTENT = ["sex","numberGame","rally_id","strikeNumber","scoreSelf","scoreOther",
           "strikeId","handId","strengthId","spinId","pointId","actionId","positionId"]


def save(name,value):
    ref.first.write_json(OUT/name,value)


def rallies(frame):
    frame = frame.sort_values(["rally_uid","strikeNumber"]).reset_index(drop=True)
    hashes = pd.util.hash_pandas_object(frame[CONTENT],index=False).to_numpy()
    rows = []
    for uid,positions in frame.groupby("rally_uid",sort=True).indices.items():
        group = frame.iloc[positions]
        rows.append({"uid":int(uid),"match":int(group.match.iloc[0]),"n":len(group),
                     "sequence":hashes[positions],"contiguous":bool(np.array_equal(group.strikeNumber,np.arange(1,len(group)+1)))})
    return rows


def signature(sequence):
    return hashlib.sha256(sequence.tobytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    trainpath = ref.first.DATA/"train.csv"
    testpath = ref.first.DATA/"test_new.csv"
    train,test = pd.read_csv(trainpath),pd.read_csv(testpath)
    extra_paths = [ROOT/"samson/another_data"/f"{name}.csv" for name in ("train","test")]
    extra = pd.concat([norm_another(pd.read_csv(p)) for p in extra_paths],ignore_index=True)
    official,visible,external = rallies(train),rallies(test),rallies(extra)
    complete_lookup = defaultdict(list)
    for row in official:
        complete_lookup[signature(row["sequence"])].append(row)
    test_lookup = defaultdict(list)
    for row in visible:
        test_lookup[(row["n"],signature(row["sequence"]))].append(row)
    matched,matched_prefix = [],[]
    quarantine = set()
    bad_rallies = {row["uid"] for row in external if not row["contiguous"]}
    test_lengths = sorted({r["n"] for r in visible})
    short_pairs = defaultdict(set)
    for row in external:
        for found in complete_lookup.get(signature(row["sequence"]),[]):
            matched.append({"external_uid":row["uid"],"external_match":row["match"],
                            "official_uid":found["uid"],"official_match":found["match"],"length":row["n"]})
            quarantine.add(row["match"])
        for length in test_lengths:
            if length>=row["n"]:
                continue
            for found in test_lookup.get((length,signature(row["sequence"][:length])),[]):
                matched_prefix.append({"external_uid":row["uid"],"external_match":row["match"],
                    "test_uid":found["uid"],"test_match":found["match"],"prefix_len":length})
                if length>=2:
                    quarantine.add(row["match"])
                else:
                    short_pairs[(row["match"],found["match"])].add(found["uid"])
    for (external_match,_),uids in short_pairs.items():
        if len(uids)>=2:
            quarantine.add(external_match)
    clean = extra.loc[~extra.match.isin(quarantine)&~extra.rally_uid.isin(bad_rallies)].copy()
    assert not clean.empty
    assert clean.actionId.between(0,18).all() and clean.pointId.between(0,9).all()
    pd.DataFrame(matched).to_csv(OUT/"external_official_rally_matches.csv",index=False)
    pd.DataFrame(matched_prefix).to_csv(OUT/"external_test_prefix_matches.csv",index=False)
    source_counts = {"normalized_rows":len(extra),"normalized_rallies":int(extra.rally_uid.nunique()),
        "normalized_matches":int(extra.match.nunique()),"noncontiguous_rallies":len(bad_rallies),
        "matched_official_rallies":len({r["external_uid"] for r in matched}),
        "test_prefix_matches":len({r["test_uid"] for r in matched_prefix}),
        "test_prefix_matches_length3plus":len({r["test_uid"] for r in matched_prefix if r["prefix_len"]>=3}),
        "quarantined_external_matches":sorted(quarantine),"retained_rows":len(clean),
        "retained_rallies":int(clean.rally_uid.nunique()),"retained_matches":int(clean.match.nunique())}
    for column,offset in [("rally_uid",2000000),("match",3000000),("gamePlayerId",1000000),("gamePlayerOtherId",1000000)]:
        clean[column] += offset
    # External winner labels never enter this experiment, including those in the source train file.
    clean = clean.drop(columns=["serverGetPoint"],errors="ignore")
    clean.to_parquet(OUT/"external_sanitized.parquet",index=False)
    print(source_counts,flush=True)
    pairs = build_extra_pairs(clean)
    pairs.to_parquet(OUT/"external_features.parquet",index=False)
    source_counts["retained_training_pairs"] = len(pairs)
    # Independently recover the actual training split stored incorrectly in second_model_oof.npz.
    from sklearn.model_selection import GroupKFold
    v2 = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    actual = np.full(len(v2),-1)
    for fold,(_,va) in enumerate(GroupKFold(5).split(v2,groups=v2.match)):
        actual[va] = fold
    old = np.load(ROOT/"second_model_oof.npz")
    source_counts["legacy_second_saved_vs_actual_fold_agreement"] = float(np.mean(old["fold"]==actual))
    source_counts["input_hashes"] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [trainpath,testpath,*extra_paths]}
    source_counts["preparation_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source_counts["excluded_legacy_sources"] = {
        "DQL point OOF":"Upstream action hidden averaged across all five folds, including models trained on validation matches",
        "LYchoon DL/SGP":"TRAIN_S includes old test winner labels",
        "legacy extra_second":"External duplicate matches and player-ID namespace collisions were not excluded",
        "samson production ensemble":"Uses unfiltered external-data bases; no safe provenance for this experiment"}
    save("source_audit.json",source_counts)
    print("Prepared independently namespaced and match-quarantined external features",len(pairs),flush=True)


if __name__=="__main__":
    main()
