"""Audit retrieval input boundaries and report paired development uncertainty."""
import hashlib
import numpy as np
import pandas as pd

import run_clean_retrieval as run
from evaluate_clean_joint import paired_interval


def main():
    joint = run.joint
    manifest = joint.read(run.OUT/"manifest.json")
    assert manifest["script_sha256"]==hashlib.sha256((run.ROOT/"run_clean_retrieval.py").read_bytes()).hexdigest()
    raw = pd.read_csv(joint.ref.first.DATA/"train.csv")
    bank = run.serve_frame(raw,True)
    query = bank.iloc[:12].copy()
    control = run.retrieval(bank,query,run.SPECS[2])[0]
    query[joint.ref.LABELS] = 0
    assert all(np.array_equal(a,b) for a,b in zip(control,run.retrieval(bank,query,run.SPECS[2])[0]))
    # Corrupt every bank label from the first query's match. Its forecast must stay identical.
    perturbed = bank.copy()
    perturbed.loc[perturbed.match.eq(query.match.iloc[0]),joint.ref.LABELS] = 0
    first = run.retrieval(perturbed,query.iloc[:1],run.SPECS[2])[0]
    assert all(np.allclose(a[:1],b,rtol=0,atol=1e-14) for a,b in zip(control,first))
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    old = np.load(joint.R2/"selected_oof.npz")
    net = np.load(joint.OUT/"oof.npz")
    candidate = np.load(run.OUT/"selected_oof.npz")
    base = joint.combine([old[k] for k in run.NAMES],[net[k] for k in run.NAMES])
    fold = valid.rally_uid.map(pd.read_csv(run.ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold)
    base_pred = [np.zeros(len(valid),int) for _ in range(2)]
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    for f in range(5):
        mask = fold.eq(f).to_numpy()
        for dest,pred in zip(base_pred,joint.decisions([v[mask] for v in base],rules[str(f)])):
            dest[mask] = pred
    probs = [candidate[k] for k in run.NAMES]
    pred = [candidate[k+"_prediction"] for k in run.NAMES[:2]]
    long = valid.prefix_len.ne(1).to_numpy()
    assert all(np.array_equal(a[long],b[long]) for a,b in zip(base,probs))
    assert np.array_equal(base[0],probs[0]) and np.array_equal(base[2],probs[2])
    ci = paired_interval(valid,base,probs,base_pred,pred)
    submission = pd.read_csv(run.OUT/"submission_retrieval.csv")
    baseline = pd.read_csv(joint.OUT/"submission_joint_blend.csv")
    assert np.array_equal(submission.rally_uid,baseline.rally_uid)
    assert np.array_equal(submission.actionId,baseline.actionId)
    assert np.allclose(submission.serverGetPoint,baseline.serverGetPoint,rtol=0,atol=1e-15)
    changed = submission.pointId.ne(baseline.pointId)
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    length = test.groupby("rally_uid").size()
    assert submission.loc[changed,"rally_uid"].map(length).eq(1).all()
    audit = joint.read(run.OUT/"verification.json")
    audit.update({"query_labels_independent":True,"same_match_bank_labels_independent":True,
                  "longer_prefix_identical":True,"test_point_changes":int(changed.sum()),
                  "development_paired_match_bootstrap_95pct":ci,
                  "bootstrap_note":"300 paired match resamples; interval excludes model-selection uncertainty"})
    run.save("verification.json",audit)
    print(audit)


if __name__=="__main__":
    main()
