"""Fold-local player categories and a causal, role-pooled winner-only GRU."""
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

TOKEN_COLUMNS = ["actionId", "pointId", "spinId", "strengthId", "handId", "positionId", "strikeId"]
TOKEN_SIZES = [19, 10, 6, 4, 3, 4, 5]
EPOCHS = 18
SEED = 361116


def vocabulary(frame, names):
    columns = [c for c in names if "Player" in c]
    return sorted(int(v) for v in np.unique(frame[columns]) if v > 0)


def tree_features(frame, names, seen, hidden=False):
    x = frame[names].astype(float).copy()
    players = [c for c in names if "Player" in c]
    if hidden:
        # One deterministic mask per rally and physical player, shared by all cuts/columns.
        unique = frame[["rally_uid", "first_gamePlayerId", "first_gamePlayerOtherId"]].drop_duplicates()
        assert unique.rally_uid.is_unique
        unique = unique.sort_values("rally_uid")
        rng = np.random.default_rng(SEED)
        hide = rng.random((len(unique), 2)) < .3
        lookup = pd.Series(np.arange(len(unique)), index=unique.rally_uid)
        positions = frame.rally_uid.map(lookup).to_numpy()
        for c in players:
            values = x[c].to_numpy()
            is_server = values == frame.first_gamePlayerId.to_numpy()
            is_receiver = values == frame.first_gamePlayerOtherId.to_numpy()
            assert (is_server | is_receiver).all()
            mask = (is_server & hide[positions, 0]) | (is_receiver & hide[positions, 1])
            x.loc[mask, c] = 0
    # A few source rallies encode both opponents with the same ID. Preserve their
    # observed strokes/labels, but do not pretend these are identifiable opponents.
    ambiguous = frame.first_gamePlayerId.eq(frame.first_gamePlayerOtherId)
    x.loc[ambiguous, players] = 0
    categories = [0] + list(seen)
    for c in players:
        values = x[c].astype(int)
        present = values.isin(seen)
        x[c + "_is_known"] = present.astype(float)
        x[c] = pd.Categorical(values.where(present, 0), categories=categories)
    assert not x.isna().any().any()
    return x


def tree_fit(frame, names, weight, kind, path):
    path = Path(path)
    if path.exists():
        bundle = joblib.load(path)
        assert bundle["kind"] == kind and bundle["names"] == names
        assert bundle["seen"] == vocabulary(frame, names)
        return bundle
    seen = vocabulary(frame, names)
    x = frame[names].astype(float) if kind == "M0" else tree_features(frame, names, seen, kind == "M1b")
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=240, learning_rate=.035,
        num_leaves=31, min_child_samples=30, colsample_bytree=.9,
        reg_alpha=.05, reg_lambda=.2, n_jobs=6, verbosity=-1,
        random_state=4026, deterministic=True, force_col_wise=True,
    )
    model.fit(x, frame.y_serverGetPoint.to_numpy(int), sample_weight=weight / weight.mean())
    bundle = {"model": model, "kind": kind, "names": names, "seen": seen}
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    return bundle


def tree_predict(bundle, frame):
    x = (frame[bundle["names"]].astype(float) if bundle["kind"] == "M0" else
         tree_features(frame, bundle["names"], bundle["seen"]))
    model = bundle["model"]
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def sequence_data(official, old, test):
    """Official terminal strokes are removed; all other inputs are visible only."""
    datasets = []
    for raw, complete in ((official, True), (old, False), (test, False)):
        groups = []
        for uid, group in raw.groupby("rally_uid", sort=True):
            group = group.sort_values("strikeNumber").reset_index(drop=True)
            assert np.array_equal(group.strikeNumber, np.arange(1, len(group) + 1))
            if complete:
                group = group.iloc[:-1]
            assert len(group) > 0
            groups.append((uid, group))
        maxlen = max(len(g) for _, g in groups)
        tokens = np.zeros((len(groups), maxlen, 7), np.int64)
        roles = np.zeros((len(groups), maxlen), np.int64)
        context = np.zeros((len(groups), maxlen, 9), np.float32)
        players = np.zeros((len(groups), 2), np.int64)
        rows = []
        for i, (uid, g) in enumerate(groups):
            n = len(g)
            sid, rid = int(g.gamePlayerId.iloc[0]), int(g.gamePlayerOtherId.iloc[0])
            role = (g.strikeNumber.to_numpy(np.int64)-1) % 2
            assert np.array_equal(g.gamePlayerId, np.where(role == 0, sid, rid))
            assert np.array_equal(g.gamePlayerOtherId, np.where(role == 0, rid, sid))
            raw_tokens = g[TOKEN_COLUMNS].to_numpy(np.int64)
            assert ((raw_tokens >= 0) & (raw_tokens < TOKEN_SIZES)).all()
            tokens[i, :n] = raw_tokens + 1
            roles[i, :n] = role
            players[i] = (sid, rid) if sid != rid else (0, 0)
            a = np.where(role == 0, g.scoreSelf, g.scoreOther)
            b = np.where(role == 0, g.scoreOther, g.scoreSelf)
            k = np.arange(1, n+1)
            context[i, :n] = np.column_stack([
                np.log1p(k), k == 1, k == 2, a/11, b/11, (a-b)/8,
                g.sex.eq(2), g.numberGame/7, role,
            ])
            rows.append({"rally_uid": int(uid), "match": int(g.match.iloc[0]), "length": n})
        datasets.append({"x": tuple(torch.from_numpy(v) for v in (tokens, players, context, roles)),
                         "meta": pd.DataFrame(rows)})
    # Combine official and old rallies. Test is a separate inference-only view.
    a, b, test_set = datasets
    width = max(a["x"][0].shape[1], b["x"][0].shape[1])
    combined = []
    for field in range(4):
        parts = []
        for dataset in (a, b):
            block = dataset["x"][field]
            if field != 1:
                shape = list(block.shape)
                shape[1] = width
                padded = torch.zeros(shape, dtype=block.dtype)
                padded[:, :block.shape[1]] = block
                block = padded
            parts.append(block)
        combined.append(torch.cat(parts))
    result = {"x": tuple(combined), "meta": pd.concat([a["meta"], b["meta"]], ignore_index=True)}
    assert result["meta"].rally_uid.is_unique
    return result, test_set


class RoleWinner(nn.Module):
    def __init__(self, seen):
        super().__init__()
        self.register_buffer("seen", seen)
        self.register_buffer("offsets", torch.tensor(np.cumsum([0] + [n+1 for n in TOKEN_SIZES[:-1]])))
        self.token = nn.Embedding(sum(n+1 for n in TOKEN_SIZES), 6)
        self.player = nn.Embedding(len(seen), 8, padding_idx=0)
        self.role = nn.Embedding(2, 4)
        self.project = nn.Sequential(nn.Linear(42, 32), nn.LayerNorm(32), nn.GELU())
        self.gru = nn.GRU(32+4+9, 48, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(48*3+16+9+2, 96), nn.LayerNorm(96), nn.GELU(),
                                     nn.Dropout(.2), nn.Linear(96, 1))

    def forward(self, tokens, players, context, roles):
        players = players.masked_fill((players < 1) | (players >= len(self.seen)), 0)
        players = players.masked_fill(~self.seen[players], 0)
        if self.training:
            players = players.masked_fill(torch.rand(players.shape) < .3, 0)
        stroke = self.project(self.token(tokens+self.offsets).flatten(2))
        hidden, _ = self.gru(torch.cat([stroke, self.role(roles), context], dim=2))
        valid = tokens[:, :, 0].ne(0)
        pools = []
        for side in (0, 1):
            mask = ((roles == side) & valid).unsqueeze(-1)
            pools.append((hidden*mask).cumsum(1) / mask.cumsum(1).clamp_min(1))
        identities = torch.cat([self.player(players).flatten(1), players.ne(0).float()], 1)
        identity = identities[:, None].expand(-1, tokens.shape[1], -1)
        return self.readout(torch.cat([hidden, *pools, identity, context], 2)).squeeze(-1)


def sequence_positions(dataset, frame):
    lookup = pd.Series(np.arange(len(dataset["meta"])), index=dataset["meta"].rally_uid)
    row = frame.rally_uid.map(lookup)
    assert row.notna().all()
    row = row.to_numpy(np.int64)
    cut = frame.prefix_len.to_numpy(np.int64)-1
    assert (cut >= 0).all() and (cut < dataset["meta"].length.to_numpy()[row]).all()
    return row, cut


def gru_fit(dataset, frame, weight, path, log):
    path = Path(path)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = RoleWinner(state["seen"])
        model.load_state_dict(state)
        return model.eval()
    torch.manual_seed(SEED)
    row, cut = sequence_positions(dataset, frame)
    ids = torch.tensor(np.unique(row))
    x = dataset["x"]
    seen = torch.zeros(int(x[1][ids].max())+1, dtype=torch.bool)
    seen[x[1][ids].unique()] = True
    seen[0] = False
    loss_weight = np.zeros(x[0].shape[:2], np.float32)
    np.add.at(loss_weight, (row, cut), weight)
    assert np.allclose(loss_weight[ids.numpy()].sum(1), 1)
    labels = np.zeros(len(x[0]), np.float32)
    assert frame.groupby("rally_uid").y_serverGetPoint.nunique().eq(1).all()
    labels[row] = frame.y_serverGetPoint.to_numpy()
    loss_weight, labels = torch.from_numpy(loss_weight), torch.from_numpy(labels)
    model = RoleWinner(seen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00025)
    resume = path.with_suffix(".progress.pt")
    start = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert torch.equal(state["model"]["seen"], seen)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        start = state["epoch"]
    for epoch in range(start, EPOCHS):
        model.train()
        total = 0.
        for batch in ids[torch.randperm(len(ids))].split(192):
            width = int(dataset["meta"].length.to_numpy()[batch.numpy()].max())
            logits = model(x[0][batch, :width], x[1][batch], x[2][batch, :width], x[3][batch, :width])
            target = labels[batch, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            value = (loss*loss_weight[batch, :width]).sum()/len(batch)
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            total += float(value.detach())*len(batch)
        schedule.step()
        if (epoch+1) % 3 == 0:
            log(f"{path.stem}: epoch {epoch+1}/{EPOCHS}, BCE={total/len(ids):.5f}")
            temporary = resume.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(), "epoch": epoch+1, "rng": torch.get_rng_state()}, temporary)
            temporary.replace(resume)
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)
    return model.eval()


@torch.inference_mode()
def gru_predict(model, dataset, frame):
    rows, cuts = sequence_positions(dataset, frame)
    unique, inverse = np.unique(rows, return_inverse=True)
    out = np.zeros((len(unique), dataset["x"][0].shape[1]), np.float32)
    x = dataset["x"]
    for start in range(0, len(unique), 192):
        batch = torch.tensor(unique[start:start+192])
        width = int(dataset["meta"].length.to_numpy()[batch.numpy()].max())
        logits = model(x[0][batch, :width], x[1][batch], x[2][batch, :width], x[3][batch, :width])
        out[start:start+len(batch), :width] = logits.sigmoid().numpy()
    result = out[inverse, cuts].astype(float)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    return result
