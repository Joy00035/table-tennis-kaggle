"""Train and evaluate a supervised latent-state next-stroke model on match splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_clean_round2 as ref
from run_clean_round3 import previous_model_predictions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "clean_joint"
R2 = ROOT / "clean_round2"
TOKENS = ["actionId", "pointId", "spinId", "strengthId", "handId", "positionId", "strikeId"]
SIZES = [19, 10, 6, 4, 3, 4, 5]
EPOCHS = 16
BATCH = 512
SEED = 14027
FRACTION = 1 / 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(raw, training):
    # Only these observed rows enter inputs. The next row is accessed separately for supervision.
    raw = raw.sort_values(["rally_uid", "strikeNumber"], kind="stable").reset_index(drop=True)
    uid = raw.rally_uid.to_numpy()
    start = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]])
    stop = np.r_[start[1:], len(raw)]
    length = stop - start
    first = np.repeat(start, length)
    end = np.repeat(stop - 1, length)
    i = np.flatnonzero(np.arange(len(raw)) < end) if training else stop - 1
    k = i - first[i] + 1
    raw_tokens = raw[TOKENS].to_numpy(dtype=np.int64)
    assert ((raw_tokens >= 0) & (raw_tokens < SIZES)).all()
    # Serve, latest stroke, latest by the upcoming hitter, and two earlier exchanges.
    index = np.column_stack([first[i], *(i - lag for lag in range(6))])
    tokens = (raw_tokens[np.maximum(index, 0)] + 1) * (index >= first[i, None])[:, :, None]
    players = raw.loc[i, ["gamePlayerOtherId", "gamePlayerId"]].to_numpy(dtype=np.int64)
    score = raw.scoreSelf.to_numpy()[i]
    other = raw.scoreOther.to_numpy()[i]
    context = np.column_stack([np.log1p(k), k == 1, k == 2, k % 2, score / 11, other / 11,
                               (score-other) / 8, raw.sex.to_numpy()[i] == 2, raw.numberGame.to_numpy()[i] / 7])
    x = (torch.from_numpy(tokens), torch.from_numpy(players), torch.tensor(context, dtype=torch.float32))
    meta = pd.DataFrame({"rally_uid": uid[i], "target_strikeNumber": raw.strikeNumber.to_numpy()[i]+1,
                         "match": raw.match.to_numpy()[i]})
    if not training:
        return x, meta
    nxt = raw.iloc[i+1]
    assert np.array_equal(nxt.strikeNumber, meta.target_strikeNumber) and np.array_equal(nxt.rally_uid, uid[i])
    state = nxt.handId.to_numpy()*2 + (i+1 == end[i])
    y = np.column_stack([nxt.actionId, nxt.pointId, raw.serverGetPoint.to_numpy()[first[i]], state])
    return x, meta, torch.tensor(y, dtype=torch.long), torch.tensor(1/(end[i]-first[i]), dtype=torch.float32)


class JointStroke(nn.Module):
    def __init__(self, seen):
        super().__init__()
        self.register_buffer("seen", seen)
        self.register_buffer("offsets", torch.tensor(np.cumsum([0]+[n+1 for n in SIZES[:-1]])))
        self.stroke = nn.Embedding(sum(n+1 for n in SIZES), 8)
        self.player = nn.Embedding(len(seen), 10, padding_idx=0)
        self.project = nn.Sequential(nn.Linear(7*8, 32), nn.LayerNorm(32), nn.GELU())
        self.context = nn.Sequential(nn.Linear(7*32+20+9, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Dropout(.16), nn.Linear(128, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(.12))
        self.gate = nn.Linear(80, 6)
        self.action = nn.Linear(80, 19)
        self.action_state = nn.Parameter(torch.zeros(6, 19))
        self.point = nn.Linear(80, 6*10)
        self.action_point = nn.Parameter(torch.zeros(19, 10))
        self.winner = nn.Linear(80, 6)

    def forward(self, tokens, players, context):
        players = players.masked_fill((players < 1) | (players >= len(self.seen)), 0)
        players = players.masked_fill(~self.seen[players], 0)
        if self.training:
            players = players.masked_fill(torch.rand(players.shape, device=players.device) < .25, 0)
        obs = self.stroke(tokens + self.offsets).flatten(2)
        obs = self.project(obs) * tokens[:, :, :1].ne(0)
        h = self.context(torch.cat((obs.flatten(1), self.player(players).flatten(1), context), 1))
        gate = self.gate(h).log_softmax(-1)
        action = (self.action(h)[:, None] + self.action_state).log_softmax(-1)
        point = (self.point(h).reshape(-1, 6, 1, 10) + self.action_point).log_softmax(-1)
        return gate, action, point, self.winner(h)


def fit(x, y, w, ids, tag):
    torch.manual_seed(SEED)
    players = x[1][ids]
    seen = torch.zeros(int(players.max())+1, dtype=torch.bool)
    seen[players.unique()] = True
    model = JointStroke(seen)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=.0003)
    weights = w / w[ids].mean()
    priors = []
    for task, n in enumerate([19, 10]):
        count = torch.bincount(y[ids, task], weights=weights[ids], minlength=n)
        priors.append(count / count.sum())
    for _ in range(EPOCHS):
        model.train()
        batches = ids[torch.randperm(len(ids))].split(BATCH)
        for batch in batches:
            gate, act, pt, win = model(*(block[batch] for block in x))
            a, p, s, z = y[batch].T
            row = torch.arange(len(batch))
            # Train the conditionals with observed states. Also optimize the forecast made without them.
            joint = gate[:, :, None] + act
            marginal_a = torch.logsumexp(joint, dim=1)
            marginal_p = torch.logsumexp(joint[:, :, :, None] + pt, dim=(1, 2))
            loss = -gate[row, z] - act[row, z, a] - pt[row, z, a, p]
            loss += F.binary_cross_entropy_with_logits(win[row, z], s.float(), reduction="none") * .6
            loss -= .35 * (marginal_a[row, a] + marginal_p[row, p])
            opt.zero_grad()
            (loss*weights[batch]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        decay.step()
    if tag == "final":
        torch.save({"model": model.state_dict(), "priors": priors}, OUT / "final.pt")
    return model.eval(), priors


@torch.inference_mode()
def predict(bundle, x, ids):
    model, priors = bundle
    result = [[], [], []]
    for batch in ids.split(1024):
        g, a, p, s = model(*(block[batch] for block in x))
        joint = g.exp()[:, :, None] * a.exp()
        probs = [joint.sum(1), (joint[:, :, :, None]*p.exp()).sum((1, 2)), (g.exp()*s.sigmoid()).sum(1)]
        for j in range(2):
            # Put both branches on the round-two sqrt-class-weight scale before averaging.
            probs[j] *= torch.where(priors[j]>0, priors[j].clamp_min(.0001).rsqrt(), 0.)
            probs[j] /= probs[j].sum(1, keepdim=True)
        for target, prob in zip(result, probs):
            target.append(prob.numpy())
    result = [np.concatenate(parts) for parts in result]
    assert all(np.isfinite(p).all() and (p >= 0).all() and (p <= 1.000001).all() for p in result)
    assert all(np.allclose(p.sum(1), 1, atol=1e-5) for p in result[:2])
    return result


def combine(base, net):
    return [(1-FRACTION)*b + FRACTION*n for b, n in zip(base, net)]


def decisions(probs, rules):
    return [ref.decision(p, r) for p, r in zip(probs[:2], rules)]


def ids(mask):
    return torch.from_numpy(np.flatnonzero(mask))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    data = ref.first.DATA / "train.csv"
    checksum = hashlib.sha256(data.read_bytes()).hexdigest()
    assert checksum == read(R2/"manifest.json")["train_sha256"]
    raw = pd.read_csv(data)
    x, meta, y, w = encode(raw, True)
    # Probe the normal inference path on truncated rallies, including short and long cuts.
    probe = meta.iloc[::401].drop_duplicates("rally_uid")
    short = raw.merge(probe[["rally_uid", "target_strikeNumber"]], on="rally_uid")
    short = short.loc[short.strikeNumber < short.target_strikeNumber].drop(columns=["serverGetPoint"])
    replay, replay_meta = encode(short, False)
    assert np.array_equal(probe.rally_uid, replay_meta.rally_uid)
    assert all(torch.equal(a[probe.index], b) for a, b in zip(x, replay))
    valid = pd.read_parquet(R2/"validation_samples.parquet")
    matches = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv")[["match", "fold"]].drop_duplicates()
    assert matches.match.is_unique
    folds = meta.match.map(matches.set_index("match").fold).fillna(-1).to_numpy()
    index = pd.MultiIndex.from_frame(meta[["rally_uid", "target_strikeNumber"]])
    assert index.is_unique
    def align(frame):
        pos = index.get_indexer(pd.MultiIndex.from_frame(frame[["rally_uid", "target_strikeNumber"]]))
        assert pos.min() >= 0 and np.array_equal(y[pos, :3].numpy(), frame[ref.LABELS].to_numpy())
        assert np.array_equal(meta.match.to_numpy()[pos], frame.match)
        return torch.tensor(pos)
    v = align(valid)
    saved = np.load(R2/"selected_oof.npz")
    assert np.array_equal(saved["row_index"], valid.index)
    base = [saved[n] for n in ref.NAMES]
    net = [np.zeros_like(p) for p in base]
    vrules = read(R2/"outer_calibration_rules.json")
    pred = {name: [np.zeros(len(v), dtype=int) for _ in range(2)] for name in ("joint", "blend", "round2")}
    for fold in range(5):
        mask = folds[v.numpy()] == fold
        bundle = fit(x, y, w, ids((folds >= 0) & (folds != fold)), str(fold))
        new = predict(bundle, x, v[mask])
        old = [p[mask] for p in base]
        for dest, prob in zip(net, new):
            dest[mask] = prob
        for name, probs in [("joint", new), ("blend", combine(old, new)), ("round2", old)]:
            for dest, decision in zip(pred[name], decisions(probs, vrules[str(fold)])):
                dest[mask] = decision
        print(f"Completed match fold {fold+1}/5", flush=True)
    assert all(np.array_equal(p, saved[f"{n}_prediction"]) for p,n in zip(pred["round2"], ref.NAMES))
    report = {"development": {name: ref.seed_scores(valid, probs, pred[name])
              for name, probs in [("round2", base), ("joint", net), ("blend", combine(base, net))]}}
    ref.first.write_json(OUT/"scores.json", report)
    np.savez_compressed(OUT/"oof.npz", row_index=valid.index, **dict(zip(ref.NAMES,net)))
    print("Development complete", {k:v["mean"]["overall"] for k,v in report["development"].items()}, flush=True)
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    h = align(hold)
    assert np.all(folds[h.numpy()] == -1)
    fields = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet")
    extra = pd.read_parquet(R2/"extra_features.parquet")
    enriched = fields.merge(extra, on=["rally_uid","target_strikeNumber"], validate="one_to_one").iloc[hold.row_index]
    assert np.array_equal(enriched.rally_uid, hold.rally_uid)
    base_h = [previous_model_predictions(enriched,"monitor",t) for t in range(3)]
    net_h = predict(fit(x,y,w,ids(folds>=0),"monitor"), x, h)
    rules = read(R2/"deployment_rules.json")
    report["monitor"] = {name: ref.evaluate(hold, probs, decisions(probs, rules)) for name, probs in
                         [("round2", base_h), ("joint", net_h), ("blend", combine(base_h, net_h))]}
    assert abs(report["monitor"]["round2"]["overall"] - read(R2/"scores.json")["historical_monitor_selected"]["overall"]) < 1e-8
    ref.first.write_json(OUT/"scores.json", report)
    print("Monitor complete", report["monitor"], flush=True)
    bundle = fit(x, y, w, torch.arange(len(y)), "final")
    test = pd.read_csv(ref.first.DATA/"test_new.csv")
    xt, mt = encode(test, False)
    new = predict(bundle, xt, torch.arange(len(mt)))
    bt = np.load(R2/"test_predictions.npz")
    assert np.array_equal(bt["rally_uid"], mt.rally_uid)
    probs = combine([bt[n] for n in ref.NAMES], new)
    a, p = decisions(probs, rules)
    output = pd.DataFrame({"rally_uid":mt.rally_uid, "actionId":a, "pointId":p, "serverGetPoint":probs[2]})
    output = output.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(output)==1845 and output.rally_uid.is_unique and output.serverGetPoint.between(0,1).all()
    output.to_csv(OUT/"submission_joint_blend.csv", index=False, lineterminator="\n")
    ref.first.write_json(OUT/"verification.json", {"official_train_sha256":checksum, "training_code_sha256":
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "training_pairs":len(y), "prefix_replay":len(probe),
        "split_matches":len(matches), "monitor_matches":int(hold.match.nunique()), "submission_rows":len(output),
        "neural_fraction":FRACTION, "epochs":EPOCHS, "seed":SEED, "reproduced_baseline":True, "torch":torch.__version__})
    print("Verified final candidate", flush=True)


if __name__ == "__main__":
    main()
