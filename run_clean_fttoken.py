"""Feature-token attention adapted from DQL, with official-train-only grouped evaluation."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_clean_joint as joint
import run_clean_sequence as sequence
import run_clean_retrieval as retrieval

ROOT = joint.ROOT
OUT = ROOT/"clean_fttoken"
EPOCHS = 16
SEED = 26121
FRACTIONS = [0.,.15,.3,.5]
SOURCE = "https://github.com/DQL-3264/AICUP-2026/blob/main/action_point_final/workbase/models/temporal_gnn.py"


def save(name,value):
    joint.ref.first.write_json(OUT/name,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


class FeatureTokens(nn.Module):
    def __init__(self,seen):
        super().__init__()
        self.register_buffer("seen",seen)
        self.register_buffer("offsets",torch.tensor(np.cumsum([0]+[n+1 for n in joint.SIZES[:-1]])))
        self.token = nn.Embedding(sum(n+1 for n in joint.SIZES),8)
        self.history = nn.Sequential(nn.Linear(7*8,32),nn.LayerNorm(32),nn.GELU())
        self.player = nn.Embedding(len(seen),32,padding_idx=0)
        self.context = nn.Linear(9,32)
        self.types = nn.Parameter(torch.randn(1,10,32)*.02)
        self.cls = nn.Parameter(torch.randn(1,1,32)*.02)
        layer = nn.TransformerEncoderLayer(d_model=32,nhead=4,dim_feedforward=64,
            dropout=.15,activation="gelu",batch_first=True,norm_first=True)
        self.attention = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Dropout(.15))
        self.heads = nn.ModuleList([nn.Linear(64,n) for n in (19,10,1)])

    def forward(self,tokens,players,context):
        players = players.masked_fill((players<1)|(players>=len(self.seen)),0)
        players = players.masked_fill(~self.seen[players],0)
        if self.training:
            players = players.masked_fill(torch.rand(players.shape)<.3,0)
        embeddings = self.token(tokens+self.offsets)
        embeddings = embeddings*tokens.ne(0).unsqueeze(-1)
        # One token per feature contains serve + last six observations, in fixed temporal slots.
        history = self.history(embeddings.transpose(1,2).flatten(2))
        field = torch.cat([history,self.player(players),self.context(context)[:,None]],dim=1)+self.types
        field = torch.cat([self.cls.expand(len(tokens),-1,-1),field],dim=1)
        pooled = self.output(self.attention(field)[:,0])
        return [head(pooled) for head in self.heads]


def fit(x,y,w,ids,tag):
    path = OUT/f"{tag}.pt"
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        model = FeatureTokens(state["seen"])
        model.load_state_dict(state)
        return model.eval()
    torch.manual_seed(SEED)
    seen = torch.zeros(int(x[1][ids].max())+1,dtype=torch.bool)
    seen[x[1][ids].unique()] = True
    model = FeatureTokens(seen)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.0002)
    weights = w/w[ids].mean()
    factors = []
    for task,n in enumerate((19,10)):
        count = torch.bincount(y[ids,task],weights=weights[ids],minlength=n)
        f = count.clamp_min(.05).rsqrt()
        f /= (f*count).sum()/count.sum()
        factors.append(f)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.
        for batch in ids[torch.randperm(len(ids))].split(512):
            pred = model(*(v[batch] for v in x))
            loss = sum(F.cross_entropy(pred[t],y[batch,t],weight=factors[t],reduction="none") for t in (0,1))
            loss += .6*F.binary_cross_entropy_with_logits(pred[2].flatten(),y[batch,2].float(),reduction="none")
            value = (loss*weights[batch]).mean()
            opt.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            total += float(value.detach())*len(batch)
        schedule.step()
        if (epoch+1)%4==0:
            log(f"{tag}: epoch {epoch+1}/{EPOCHS}, loss {total/len(ids):.4f}")
    torch.save(model.state_dict(),path)
    return model.eval()


@torch.inference_mode()
def predict(model,x,ids):
    out = [[],[],[]]
    for batch in ids.split(1024):
        raw = model(*(v[batch] for v in x))
        for t,v in enumerate(raw):
            out[t].append(v.sigmoid().flatten().numpy() if t==2 else v.softmax(1).numpy())
    p = [np.concatenate(v) for v in out]
    assert all(np.isfinite(v).all() and (v>=0).all() and (v<=1.00001).all() for v in p)
    assert all(np.allclose(v.sum(1),1,atol=1e-5) for v in p[:2])
    return p


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    trainpath = joint.ref.first.DATA/"train.csv"
    manifest = {"train_sha256":hashlib.sha256(trainpath.read_bytes()).hexdigest(),
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"epochs":EPOCHS,
        "seed":SEED,"fractions":FRACTIONS,"source":SOURCE,"policy":"official train only; match grouped folds",
        "source_local_sha256":hashlib.sha256((ROOT/"dql/action_point_final/workbase/models/temporal_gnn.py").read_bytes()).hexdigest()}
    assert manifest["train_sha256"]==joint.read(joint.OUT/"verification.json")["official_train_sha256"]
    if (OUT/"manifest.json").exists():
        assert joint.read(OUT/"manifest.json")==manifest,"Different cache configuration"
    save("manifest.json",manifest)
    raw = pd.read_csv(trainpath)
    x,meta,y,w = joint.encode(raw,True)
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    v = retrieval.align(meta,valid)
    assert np.array_equal(y[v,:3].numpy(),valid[joint.ref.LABELS].to_numpy())
    foldmap = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    folds = meta.rally_uid.map(foldmap).fillna(-1).to_numpy()
    vf = folds[v.numpy()]
    z = np.load(ROOT/"clean_sequence/selected_oof.npz")
    assert np.array_equal(z["row_index"],valid.index)
    baseline = [z[k] for k in joint.ref.NAMES]
    net = [np.zeros_like(p) for p in baseline]
    for f in range(5):
        train = (folds>=0)&(folds!=f)
        mask = vf==f
        assert set(meta.loc[train,"match"]).isdisjoint(valid.loc[mask,"match"])
        model = fit(x,y,w,joint.ids(train),f"fold{f}")
        for dest,p in zip(net,predict(model,x,v[mask])):
            dest[mask] = p
        log(f"FT-token fold {f+1}/5 complete")
    probe = valid.iloc[::487].drop_duplicates("rally_uid")
    short = raw.merge(probe[["rally_uid","prefix_len"]],on="rally_uid")
    short = short.loc[short.strikeNumber<=short.prefix_len].drop(columns=["serverGetPoint"])
    px,pm = joint.encode(short,False)
    assert np.array_equal(probe.rally_uid,pm.rally_uid)
    assert all(torch.equal(block[retrieval.align(meta,probe)],b) for block,b in zip(x,px))
    np.savez_compressed(OUT/"fttoken_oof.npz",row_index=valid.index,**dict(zip(joint.ref.NAMES,net)))
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    report,decision = {},{}
    for fraction in FRACTIONS:
        p = sequence.blend(baseline,net,[fraction]*3)
        d = [np.zeros(len(valid),int) for _ in range(2)]
        for f in range(5):
            mask = vf==f
            for dest,value in zip(d,joint.decisions([b[mask] for b in p],rules[str(f)])):
                dest[mask] = value
        report[str(fraction)] = joint.ref.seed_scores(valid,p,d)
        decision[fraction] = d
    assert abs(report["0.0"]["mean"]["overall"]-joint.read(ROOT/"clean_sequence/scores.json")["development"]["selected"]["mean"]["overall"])<1e-10
    fractions = [max(FRACTIONS,key=lambda f:report[str(f)]["mean"][k]) for k in retrieval.KEYS]
    selected = sequence.blend(baseline,net,fractions)
    d = [decision[f][t] for t,f in enumerate(fractions[:2])]
    report["selected"] = joint.ref.seed_scores(valid,selected,d)
    save("selection.json",dict(zip(joint.ref.NAMES,fractions)))
    save("scores.json",{"development":report})
    np.savez_compressed(OUT/"selected_oof.npz",row_index=valid.index,**dict(zip(joint.ref.NAMES,selected)),
                        action_prediction=d[0],point_prediction=d[1])
    log(f"Selected {fractions}: {report['selected']['mean']}")
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    model = fit(x,y,w,joint.ids(folds>=0),"monitor")
    net = predict(model,x,retrieval.align(meta,hold))
    saved = np.load(ROOT/"clean_sequence/monitor_predictions.npz")
    b = [saved[k] for k in joint.ref.NAMES]
    deploy = joint.read(joint.R2/"deployment_rules.json")
    baseline_score = joint.ref.evaluate(hold,b,joint.decisions(b,deploy))
    assert abs(baseline_score["overall"]-joint.read(ROOT/"clean_sequence/scores.json")["historical_monitor_selected"]["overall"])<1e-8
    p = sequence.blend(b,net,fractions)
    monitor = joint.ref.evaluate(hold,p,joint.decisions(p,deploy))
    save("scores.json",{"development":report,"historical_monitor_baseline":baseline_score,"historical_monitor_selected":monitor})
    np.savez_compressed(OUT/"monitor_predictions.npz",**dict(zip(joint.ref.NAMES,p)))
    log(f"Historical monitor {monitor}")
    model = fit(x,y,w,torch.arange(len(meta)),"final")
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    xt,mt = joint.encode(test,False)
    net = predict(model,xt,torch.arange(len(mt)))
    bt = np.load(ROOT/"clean_sequence/test_predictions.npz")
    assert np.array_equal(bt["rally_uid"],mt.rally_uid)
    probs = sequence.blend([bt[k] for k in joint.ref.NAMES],net,fractions)
    a,p = joint.decisions(probs,deploy)
    out = pd.DataFrame({"rally_uid":mt.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    out = out.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
    assert out.actionId.between(0,18).all() and out.pointId.between(0,9).all() and out.serverGetPoint.between(0,1).all()
    out.to_csv(OUT/"submission_fttoken.csv",index=False,lineterminator="\n")
    np.savez_compressed(OUT/"test_predictions.npz",rally_uid=mt.rally_uid,**dict(zip(joint.ref.NAMES,probs)))
    save("verification.json",{"audit":"PASS","rows":len(out),"train_sha256":manifest["train_sha256"],
        "script_sha256":manifest["script_sha256"],"prefix_replay":len(probe),"baseline_reproduced":True})
    log("FT-token full training and submission verified")


if __name__=="__main__":
    main()
