"""Evaluate winner ranking on a forward match split with hidden rally outcomes."""
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import run_point_upgrades as exp

ROOT = exp.ROOT
OUT = ROOT / "private_match_strength"
SEEDS = (11, 22, 33)
OPTIONS = {"baseline": (0., 0.), "player": (.6, 0.), "scoreboard": (0., .6), "both": (.6, .6)}


def player_strength(fit, target):
    ids = np.union1d(fit.gamePlayerId, fit.gamePlayerOtherId)
    design = np.zeros((len(fit), len(ids)))
    row = np.arange(len(fit))
    design[row, np.searchsorted(ids, fit.gamePlayerId)] += 1
    design[row, np.searchsorted(ids, fit.gamePlayerOtherId)] -= 1
    model = LogisticRegression(C=.05, max_iter=300).fit(design, fit.serverGetPoint)
    rating = pd.Series(model.coef_[0], index=ids)
    return (target.gamePlayerId.map(rating).fillna(0) - target.gamePlayerOtherId.map(rating).fillna(0))


def scoreboard(target, observed):
    signal = pd.Series(0., index=target.index)
    for _, match in target.groupby("match"):
        previous = defaultdict(int)
        for _, game in match.groupby("numberGame", sort=True):
            for row in game.itertuples():
                a, b = row.gamePlayerId, row.gamePlayerOtherId
                if a != b:
                    signal.at[row.Index] = np.log((18+previous[a]+row.scoreSelf)/(18+previous[b]+row.scoreOther))
            visible = game.loc[game.index.isin(observed) & game.gamePlayerId.ne(game.gamePlayerOtherId)]
            if len(visible):
                last = visible.sort_values("rally_id", kind="stable").iloc[-1]
                previous[last.gamePlayerId] += last.scoreSelf
                previous[last.gamePlayerOtherId] += last.scoreOther
    return signal


def adjustment(p, signals, option):
    a, b = OPTIONS[option]
    return expit(logit(np.clip(p, 1e-8, 1-1e-8)) + a*signals[:,0] + b*signals[:,1])


def proxy(fit, target, features):
    model = lgb.LGBMClassifier(n_estimators=240, learning_rate=.035, num_leaves=31,
        min_child_samples=30, colsample_bytree=.9, reg_alpha=.05, reg_lambda=.2,
        n_jobs=6, verbosity=-1, random_state=4026, deterministic=True, force_col_wise=True)
    model.fit(fit[features].astype(float), fit.y_serverGetPoint)
    return model.predict_proba(target[features].astype(float))[:,1]


def evaluate(frame, p, signal, dist, options, bootstrap=False):
    data = []
    for seed in SEEDS:
        m = frame.seed.eq(seed).to_numpy()
        assert frame.loc[m,"rally_uid"].is_unique
        w = exp.base.weights(frame.loc[m,"prefix_len"].to_numpy(), dist)
        data.append((frame.loc[m,"y_serverGetPoint"].to_numpy(), w, frame.loc[m,"match"].to_numpy(),
                     {k: adjustment(p[m], signal[m], k) for k in options}))
    def auc(rows, mult):
        y,w,g,preds = rows
        return [roc_auc_score(y, pred, sample_weight=w*mult[g]) for pred in preds.values()]
    mult = np.ones(frame.match.max()+1)
    values = np.array([auc(rows, mult) for rows in data])
    result = {k:float(v) for k,v in zip(options,values.mean(0))}
    extra = {"per_cut":values.tolist()}
    if bootstrap and len(options)==2:
        rng = np.random.default_rng(216090)
        groups = frame.match.unique()
        gains = []
        for _ in range(300):
            mult = np.bincount(rng.choice(groups,len(groups)),minlength=len(mult))
            pair = np.mean([auc(rows,mult) for rows in data],axis=0)
            gains.append(pair[1]-pair[0])
        extra["paired_gain_95pct"] = np.quantile(gains,[.025,.975]).tolist()
    return result, extra


def main():
    OUT.mkdir(exist_ok=True)
    source = exp.base.ref.first.DATA
    train = pd.read_csv(source/"train.csv").query("strikeNumber == 1").set_index("rally_uid",drop=False)
    raw_test = pd.read_csv(source/"test_new.csv")
    test = raw_test.query("strikeNumber == 1").set_index("rally_uid",drop=False)
    private = raw_test.rally_uid.drop_duplicates().to_numpy()[-615:]
    known = pd.read_csv(ROOT/"known_sgp_training/verified_known_labels.csv").rally_uid
    unknown = private[~np.isin(private,known)]
    assert len(unknown)==609 and train.index.is_unique and test.index.is_unique
    dist = raw_test.groupby("rally_uid").size().loc[unknown].value_counts(normalize=True)
    frame = pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
    assert np.array_equal(frame.y_serverGetPoint, train.loc[frame.rally_uid].serverGetPoint)
    features = exp.read(ROOT/"clean_recipe/second_source_verification.json")["features"]
    early, middle, late = np.array_split(np.sort(train.match.unique()),3)
    rng = np.random.default_rng(216089)
    observed = train.index[rng.random(len(train)) < .34]
    past = scoreboard(train.drop(columns="serverGetPoint"),observed)
    report = {}
    options = list(OPTIONS)
    for label, fit_matches, val_matches in [("development",early,middle),("tail",np.r_[early,middle],late)]:
        assert max(fit_matches)<min(val_matches)
        fit = frame[frame.match.isin(fit_matches)]
        val = frame[frame.match.isin(val_matches)&frame.seed.isin(SEEDS)]
        train_rallies = train[train.match.isin(fit_matches)]
        strength = player_strength(train_rallies,train)
        sig = np.column_stack([strength.loc[val.rally_uid],past.loc[val.rally_uid]])
        p = proxy(fit,val,features)
        scores, detail = evaluate(val,p,sig,dist,options,bootstrap=(label=="tail"))
        report[label] = dict(auc=scores, **detail, matches=len(val_matches),rallies=val.rally_uid.nunique(),
                             match_range=[int(min(val_matches)),int(max(val_matches))],options=options)
        print(label, scores, flush=True)
        if label=="development":
            selected=max(options,key=scores.get)
            options=list(dict.fromkeys(["baseline",selected]))
    report["selected"]=selected
    # Compare with the actual winner ensemble on its match-held-out rows from the same tail.
    v = pd.read_parquet(ROOT/"clean_round2/validation_samples.parquet")
    z = np.load(ROOT/"known_sgp_blend_validation/validation_predictions.npz")
    assert np.array_equal(z["rally_uid"],v.rally_uid) and np.array_equal(z["row_index"],v.index)
    v = v.reset_index(drop=True)
    parts = [v.loc[v.match.isin(late)&v[f"seed_{seed}"]].assign(seed=seed) for seed in SEEDS]
    v = pd.concat(parts)
    orig = .5*(z["new_model"][v.index]+z["old_model"][v.index])
    sig = np.column_stack([strength.loc[v.rally_uid],past.loc[v.rally_uid]])
    scores, detail = evaluate(v,orig,sig,dist,options,bootstrap=True)
    report["ensemble_tail_oof"] = dict(auc=scores,**detail,matches=v.match.nunique())
    passed = selected!="baseline" and report["tail"]["paired_gain_95pct"][0]>0 and scores[selected]>scores["baseline"]
    report["passed"]=bool(passed)
    if passed:
        baseline = pd.read_csv(ROOT/"action_outcome_likelihood/submission_action_outcome.csv",
                               float_precision="round_trip").set_index("rally_uid")
        signal = np.column_stack([player_strength(train,test).loc[unknown],scoreboard(test,test.index).loc[unknown]])
        output = baseline.copy()
        output.loc[unknown,"serverGetPoint"] = adjustment(baseline.loc[unknown,"serverGetPoint"].to_numpy(),signal,selected)
        path = OUT/"submission_private_strength.csv"
        output.to_csv(path,lineterminator="\n")
        read = pd.read_csv(path,float_precision="round_trip").set_index("rally_uid")
        pd.testing.assert_frame_equal(read, output,check_exact=True)
        assert len(read)==1845 and read.index.is_unique and read.serverGetPoint.between(0,1).all()
        changed = read.serverGetPoint.ne(baseline.serverGetPoint)
        assert set(read.index[changed]) <= set(unknown)
        report["changed"] = int(changed.sum())
    exp.save(OUT/"scores.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
