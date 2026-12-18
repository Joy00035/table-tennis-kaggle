"""Auditable point models: privileged known outcome and target-free visible style."""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

FIELDS = ["actionId", "pointId", "spinId", "strengthId", "handId", "positionId", "strikeId"]
SIZES = [19, 10, 6, 4, 3, 4, 5]
OFFSETS = np.cumsum([0] + SIZES[:-1])
DIM = sum(SIZES)
COUNT_NAMES = [f"f{i}" for i in range(DIM)] + ["support"]
SEEDS = [11, 22, 33, 44, 55]
ALPHA = .15


class VisibleStrokes:
    def __init__(self, raw):
        # Explicit allowlist. Winner labels and future AP targets are never read here.
        columns = ["rally_uid", "match", "sex", "strikeNumber", "gamePlayerId", "gamePlayerOtherId"] + FIELDS
        self.raw = raw[columns].sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
        assert not self.raw.duplicated(["rally_uid", "strikeNumber"]).any()
        uid = self.raw.rally_uid.to_numpy()
        start = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]])
        lengths = np.diff(np.r_[start, len(uid)])
        first = np.repeat(start, lengths)
        role = (self.raw.strikeNumber.to_numpy(int)-1) % 2
        values = self.raw[FIELDS].to_numpy(int)
        assert ((values >= 0) & (values < SIZES)).all()
        self.role = role
        self.ambiguous = (self.raw.gamePlayerId.to_numpy()[first] ==
                          self.raw.gamePlayerOtherId.to_numpy()[first])
        counts = np.zeros((len(uid), DIM+1), np.float32)
        for i in range(len(FIELDS)):
            counts[np.arange(len(uid)), values[:, i]+OFFSETS[i]] = 1
        counts[:, -1] = 1
        self.counts = counts
        local = np.zeros((len(uid), 2, DIM+1), np.float32)
        local[np.arange(len(uid)), role] = counts
        cumulative = local.cumsum(axis=0)
        before = np.zeros((len(start), 2, DIM+1), np.float32)
        before[1:] = cumulative[start[1:]-1]
        self.local = cumulative-np.repeat(before, lengths, axis=0)
        self.index = pd.MultiIndex.from_frame(self.raw[["rally_uid", "strikeNumber"]])

    def cut_counts(self, frame):
        target = pd.MultiIndex.from_arrays([frame.rally_uid, frame.prefix_len])
        positions = self.index.get_indexer(target)
        assert (positions >= 0).all()
        return self.local[positions].astype(float)

    def observed(self, queries):
        limits = queries.groupby("rally_uid").prefix_len.max()
        limit = self.raw.rally_uid.map(limits).fillna(0).to_numpy()
        return (self.raw.strikeNumber.to_numpy() <= limit) & ~self.ambiguous

    def bank(self, train, public):
        # Public query batches contain one cut per rally for the given seed.
        assert public.rally_uid.is_unique
        selected = self.observed(pd.concat([train, public], ignore_index=True))
        meta = self.raw.loc[selected, ["match", "sex", "gamePlayerId"]].copy()
        meta["role"] = self.role[selected]
        meta = meta.rename(columns={"gamePlayerId": "player"})
        values = pd.DataFrame(self.counts[selected], columns=COUNT_NAMES, index=meta.index)
        table = pd.concat([meta, values], axis=1)
        return {
            "player": table.groupby(["sex", "role", "player"])[COUNT_NAMES].sum(),
            "match_player": table.groupby(["match", "sex", "role", "player"])[COUNT_NAMES].sum(),
            "global": table.groupby(["sex", "role"])[COUNT_NAMES].sum(),
            "match_global": table.groupby(["match", "sex", "role"])[COUNT_NAMES].sum(),
        }

    def styles(self, frame, bank):
        local = self.cut_counts(frame)
        columns, probabilities = {}, []
        for role, column in enumerate(("first_gamePlayerId", "first_gamePlayerOtherId")):
            keys = pd.DataFrame({"sex": frame.sex.to_numpy(), "role": role,
                                 "player": frame[column].to_numpy(), "match": frame.match.to_numpy()})
            def lookup(name, dimensions):
                index = pd.MultiIndex.from_frame(keys[dimensions])
                return bank[name].reindex(index).fillna(0).to_numpy(float)
            counts = lookup("player", ["sex", "role", "player"])-lookup(
                "match_player", ["match", "sex", "role", "player"])
            population = lookup("global", ["sex", "role"])-lookup("match_global", ["match", "sex", "role"])
            assert (counts >= -1e-6).all() and (population >= -1e-6).all()
            counts, population = np.maximum(counts, 0), np.maximum(population, 0)
            # Local observations supplement sparse/cold-player profiles, strictly at this cut.
            support = counts[:, -1]
            local_support = local[:, role, -1]
            parts = []
            for field, size in enumerate(SIZES):
                start = OFFSETS[field]
                prior = population[:, start:start+size]+.5
                prior /= prior.sum(1, keepdims=True)
                probability = (counts[:, start:start+size]+4*local[:, role, start:start+size]+20*prior)
                probability /= (support+4*local_support+20)[:, None]
                assert np.allclose(probability.sum(1), 1)
                parts.append(probability)
                for c in range(size):
                    columns[f"visible_style_{role}_{FIELDS[field]}_{c}"] = probability[:, c]
                columns[f"visible_style_{role}_{FIELDS[field]}_entropy"] = -(probability*np.log(probability.clip(1e-12))).sum(1)
            columns[f"visible_style_{role}_support"] = np.log1p(support)
            columns[f"visible_style_{role}_local_support"] = local_support
            probabilities.append(parts)
        for field in range(len(FIELDS)):
            p, q = probabilities[0][field], probabilities[1][field]
            columns[f"visible_style_matchup_{field}_dot"] = (p*q).sum(1)
            columns[f"visible_style_matchup_{field}_l1"] = abs(p-q).sum(1)
        result = pd.DataFrame(columns, index=frame.index)
        assert np.isfinite(result.to_numpy()).all()
        return result


def features(frame, names, kind, visible=None, banks=None):
    x = frame[names].astype(float).copy()
    if kind == "conditioned":
        assert frame.known_server_outcome.isin([0, 1]).all()
        x["known_server_outcome"] = frame.known_server_outcome.to_numpy(float)
    elif kind == "style":
        result = pd.DataFrame(index=frame.index)
        if "full" in banks:
            result = visible.styles(frame, banks["full"])
        else:
            for seed in SEEDS:
                mask = frame.seed.eq(seed)
                if mask.any():
                    block = visible.styles(frame.loc[mask], banks[str(seed)])
                    result.loc[mask, block.columns] = block
        assert len(result.columns) == 134 and not result.isna().any().any()
        x = pd.concat([x, result], axis=1)
    return x


def fit(frame, names, kind, path, visible=None, banks=None, seed=3026):
    if path.exists():
        bundle = joblib.load(path)
        assert bundle["kind"] == kind and bundle["names"] == names
        return bundle
    x = features(frame, names, kind, visible, banks)
    y = frame.y_pointId.to_numpy(int)
    counts = np.bincount(y, minlength=10)
    cw = {int(c):float(np.sqrt(len(y)/(10*counts[c]))) for c in np.unique(y)}
    model = lgb.LGBMClassifier(objective="multiclass", num_class=10,
        n_estimators=240, learning_rate=.035, num_leaves=31, min_child_samples=30,
        subsample=.9, colsample_bytree=.9, reg_alpha=.05, reg_lambda=.2,
        random_state=seed, n_jobs=6, verbosity=-1, class_weight=cw,
        deterministic=True, force_col_wise=True)
    model.fit(x, y)
    bundle = {"model": model, "kind": kind, "names": names, "banks": banks}
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    return bundle


def predict(bundle, frame, visible=None):
    x = features(frame, bundle["names"], bundle["kind"], visible, bundle["banks"])
    model = bundle["model"]
    out = np.zeros((len(frame), 10))
    out[:, model.classes_.astype(int)] = model.predict_proba(x)
    assert np.isfinite(out).all() and np.allclose(out.sum(1), 1)
    return out


def fixed_point_block(base, components, config, new_probability=None, apply=None):
    matrices = [components[f"{label}_1"] for label in ("d", "e", "s")]
    core = base.mixture(matrices, config)
    if new_probability is not None:
        if apply is None:
            apply = np.ones(len(core), bool)
        core[apply] = base.norm((1-ALPHA)*core[apply]+ALPHA*new_probability[apply])
    cfg = {"weights": [1., 0., 0.], "rule": config["rule"]}
    return base.finish_block([core, core, core], cfg, components["dl_1"], components["ml_1"],
                              components["sam_1"], components["sam_pred_1"], 1, "hard").argmax(1)
