"""Causal full-rally GRU with balanced multitask losses, official train only."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_clean_joint as joint
import run_clean_retrieval as retrieval

ROOT = joint.ROOT
OUT = ROOT/"clean_sequence"
EPOCHS = 18
SEED = 24119
FRACTIONS = [0., .15, .3, .5]
NAMES = joint.ref.NAMES


def save(name,value):
    joint.ref.first.write_json(OUT/name,value)


def log(message):
    print(message,flush=True)
    with (OUT/"progress.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def dataset(raw,training):
    groups = [g.sort_values("strikeNumber") for _,g in raw.groupby("rally_uid",sort=True)]
    max_len = max(len(g)-(1 if training else 0) for g in groups)
    size = len(groups)
    tokens = np.zeros((size,max_len,7),np.int64)
    players = np.zeros((size,max_len,2),np.int64)
    context = np.zeros((size,max_len,9),np.float32)
    labels = np.full((size,max_len,5),-1,np.int64)
    lengths,meta = [],[]
    for i,g in enumerate(groups):
        n = len(g)-(1 if training else 0)
        prefix = g.iloc[:n]
        assert np.array_equal(g.strikeNumber,np.arange(1,len(g)+1))
        tokens[i,:n] = prefix[joint.TOKENS].to_numpy()+1
        players[i,:n] = prefix[["gamePlayerOtherId","gamePlayerId"]]
        k = np.arange(1,n+1)
        a,b = prefix.scoreSelf.to_numpy(),prefix.scoreOther.to_numpy()
        context[i,:n] = np.column_stack([np.log1p(k),k==1,k==2,k%2,a/11,b/11,(a-b)/8,
                                         prefix.sex.eq(2),prefix.numberGame/7])
        if training:
            target = g.iloc[1:]
            labels[i,:n] = np.column_stack([target.actionId,target.pointId,target.serverGetPoint,
                                             target.handId,target.spinId])
        lengths.append(n)
        meta.append({"rally_uid":int(g.rally_uid.iloc[0]),"match":int(g.match.iloc[0])})
    return tuple(torch.from_numpy(v) for v in (tokens,players,context)),torch.tensor(labels),torch.tensor(lengths),pd.DataFrame(meta)


class SequenceModel(nn.Module):
    def __init__(self,seen):
        super().__init__()
        self.register_buffer("seen",seen)
        self.register_buffer("offsets",torch.tensor(np.cumsum([0]+[n+1 for n in joint.SIZES[:-1]])))
        self.token = nn.Embedding(sum(n+1 for n in joint.SIZES),6)
        self.player = nn.Embedding(len(seen),8,padding_idx=0)
        self.project = nn.Sequential(nn.Linear(42,32),nn.LayerNorm(32),nn.GELU())
        self.recurrent = nn.GRU(32+9,48,batch_first=True)
        self.readout = nn.Sequential(nn.Linear(48+32+16+9,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.2),
                                     nn.Linear(96,64),nn.GELU(),nn.Dropout(.1))
        self.heads = nn.ModuleList([nn.Linear(64,n) for n in (19,10,1,3,6)])

    def forward(self,tokens,players,context):
        players = players.masked_fill((players<1)|(players>=len(self.seen)),0)
        players = players.masked_fill(~self.seen[players],0)
        if self.training:
            # Keep the same identity mask across the full training rally.
            mask = torch.rand((len(players),1,2))<.3
            players = players.masked_fill(mask,0)
        stroke = self.project(self.token(tokens+self.offsets).flatten(2))
        hidden,_ = self.recurrent(torch.cat([stroke,context],2))
        serve = stroke[:,:1].expand(-1,tokens.shape[1],-1)
        state = self.readout(torch.cat([hidden,serve,self.player(players).flatten(2),context],2))
        return [head(state) for head in self.heads]


def train(x,y,lengths,ids,tag):
    path = OUT/f"{tag}.pt"
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        model = SequenceModel(state["seen"])
        model.load_state_dict(state)
        return model.eval()
    torch.manual_seed(SEED)
    seen = torch.zeros(int(x[1][ids].max())+1,dtype=torch.bool)
    seen[x[1][ids].unique()] = True
    model = SequenceModel(seen)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS,eta_min=.00025)
    mask = torch.arange(y.shape[1])[None]<lengths[ids,None]
    w = (torch.ones_like(mask,dtype=torch.float32)/lengths[ids,None])[mask]
    classweights = []
    for t,n in enumerate((19,10)):
        counts = torch.bincount(y[ids,:,t][mask],weights=w,minlength=n)
        factor = counts.clamp_min(.05).rsqrt()
        factor /= (factor*counts).sum()/counts.sum()
        classweights.append(factor)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.
        for batch in ids[torch.randperm(len(ids))].split(192):
            length = int(lengths[batch].max())
            predictions = model(*(v[batch,:length] for v in x))
            use = torch.arange(length)[None]<lengths[batch,None]
            target = y[batch,:length][use]
            loss = sum(F.cross_entropy(predictions[t][use],target[:,t],weight=classweights[t],reduction="none") for t in (0,1))
            loss += .6*F.binary_cross_entropy_with_logits(predictions[2][use].flatten(),target[:,2].float(),reduction="none")
            loss += .15*sum(F.cross_entropy(predictions[t][use],target[:,t],reduction="none") for t in (3,4))
            weight = (torch.ones_like(use,dtype=torch.float32)/lengths[batch,None])[use]
            value = (loss*weight).sum()/len(batch)
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            total += float(value.detach())*len(batch)
        schedule.step()
        if (epoch+1)%6==0:
            log(f"{tag}: epoch {epoch+1}/{EPOCHS}, loss {total/len(ids):.4f}")
    torch.save(model.state_dict(),path)
    return model.eval()


@torch.inference_mode()
def predict(model,x,lengths,meta,target):
    mapping = pd.Series(np.arange(len(meta)),index=meta.rally_uid)
    rally = target.rally_uid.map(mapping).to_numpy()
    cut = target.prefix_len.to_numpy(dtype=int)-1
    assert np.all(rally>=0) and np.all(cut>=0) and np.all(cut<lengths.numpy()[rally])
    unique,inverse = np.unique(rally,return_inverse=True)
    parts = [[],[],[]]
    for start in range(0,len(unique),192):
        batch = torch.tensor(unique[start:start+192])
        p = model(*(v[batch] for v in x))[:3]
        for i,values in enumerate(p):
            parts[i].append(values.sigmoid().squeeze(-1).numpy() if i==2 else values.softmax(-1).numpy())
    full = [np.concatenate(v) for v in parts]
    out = [v[inverse,cut] for v in full]
    assert all(np.isfinite(v).all() and (v>=0).all() and (v<=1.00001).all() for v in out)
    assert all(np.allclose(v.sum(1),1,atol=1e-5) for v in out[:2])
    return out


def retrieval_update(base,target,raw,train_bank):
    out = [v.copy() for v in base]
    serve = target.prefix_len.eq(1).to_numpy()
    if serve.any():
        query = retrieval.serve_frame(raw,False).loc[target.loc[serve,"rally_uid"]]
        p = retrieval.retrieval(train_bank,query,retrieval.SPECS[2])[0][1]
        out[1][serve] = .7*out[1][serve]+.3*p
    return out


def blend(base,net,fractions):
    return [(1-f)*b+f*n for b,n,f in zip(base,net,fractions)]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    path = joint.ref.first.DATA/"train.csv"
    manifest = {"train_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "epochs":EPOCHS,"seed":SEED,"fractions":FRACTIONS,
                "public_baseline_user_report":.36476,"policy":"official train only, causal full rally GRU, grouped matches"}
    assert manifest["train_sha256"]==joint.read(joint.OUT/"verification.json")["official_train_sha256"]
    if (OUT/"manifest.json").exists():
        assert joint.read(OUT/"manifest.json")==manifest,"Different run configuration"
    save("manifest.json",manifest)
    raw = pd.read_csv(path)
    x,y,lengths,meta = dataset(raw,True)
    foldmap = pd.read_csv(ROOT/"clean_experiments/validation_samples.csv").set_index("rally_uid").fold
    folds = meta.rally_uid.map(foldmap).fillna(-1).to_numpy()
    valid = pd.read_parquet(joint.R2/"validation_samples.parquet")
    baseline_z = np.load(ROOT/"clean_retrieval/selected_oof.npz")
    assert np.array_equal(baseline_z["row_index"],valid.index)
    baseline = [baseline_z[k] for k in NAMES]
    net = [np.zeros_like(v) for v in baseline]
    valid_folds = valid.rally_uid.map(foldmap).to_numpy()
    for f in range(5):
        model = train(x,y,lengths,joint.ids((folds>=0)&(folds!=f)),f"fold{f}")
        mask = valid_folds==f
        assert set(meta.loc[(folds>=0)&(folds!=f),"match"]).isdisjoint(valid.loc[mask,"match"])
        for dest,p in zip(net,predict(model,x,lengths,meta,valid.loc[mask])):
            dest[mask] = p
        log(f"Completed sequence fold {f+1}/5")
    # Verify causal prefixes through the normal test input builder.
    probe = valid.iloc[::503].drop_duplicates("rally_uid")
    short = raw.merge(probe[["rally_uid","prefix_len"]],on="rally_uid")
    short = short.loc[short.strikeNumber<=short.prefix_len].drop(columns=["serverGetPoint"])
    px,_,pl,pm = dataset(short,False)
    a = predict(model,x,lengths,meta,probe)
    b = predict(model,px,pl,pm,probe)
    assert all(np.allclose(v,z,rtol=1e-5,atol=1e-6) for v,z in zip(a,b))
    np.savez_compressed(OUT/"sequence_oof.npz",row_index=valid.index,**dict(zip(NAMES,net)))
    rules = joint.read(joint.R2/"outer_calibration_rules.json")
    report,decisions = {},{}
    for fraction in FRACTIONS:
        p = blend(baseline,net,[fraction]*3)
        d = [np.zeros(len(valid),int) for _ in range(2)]
        for f in range(5):
            mask = valid_folds==f
            for dest,value in zip(d,joint.decisions([v[mask] for v in p],rules[str(f)])):
                dest[mask] = value
        report[str(fraction)] = joint.ref.seed_scores(valid,p,d)
        decisions[fraction] = d
    assert abs(report["0.0"]["mean"]["overall"]-joint.read(ROOT/"clean_retrieval/scores.json")["development"]["selected"]["mean"]["overall"])<1e-10
    fractions = [max(FRACTIONS,key=lambda f:report[str(f)]["mean"][key]) for key in retrieval.KEYS]
    selected = blend(baseline,net,fractions)
    selected_d = [decisions[f][t] for t,f in enumerate(fractions[:2])]
    report["selected"] = joint.ref.seed_scores(valid,selected,selected_d)
    save("selection.json",dict(zip(NAMES,fractions)))
    save("scores.json",{"development":report})
    log(f"Development selection {fractions}, {report['selected']['mean']}")
    np.savez_compressed(OUT/"selected_oof.npz",row_index=valid.index,**dict(zip(NAMES,selected)),
                        action_prediction=selected_d[0],point_prediction=selected_d[1])
    hold = pd.read_csv(ROOT/"clean_experiments/holdout_samples.csv")
    # Rebuild the established monitoring predictions, then lock in the development choice.
    ex = pd.read_parquet(ROOT/"clean_experiments/prefix_features.parquet").merge(
        pd.read_parquet(joint.R2/"extra_features.parquet"),on=["rally_uid","target_strikeNumber"],validate="one_to_one").iloc[hold.row_index]
    old = [joint.previous_model_predictions(ex,"monitor",t) for t in range(3)]
    jx,jm,jy,jw = joint.encode(raw,True)
    jm_model = joint.fit(jx,jy,jw,joint.ids(jm.rally_uid.map(foldmap).notna().to_numpy()),"sequence_monitor")
    jp = joint.predict(jm_model,jx,retrieval.align(jm,hold))
    bank = retrieval.serve_frame(raw,True)
    dev_bank = bank.loc[bank.index.isin(foldmap.index)]
    old = retrieval_update(joint.combine(old,jp),hold,raw,dev_bank)
    deploy = joint.read(joint.R2/"deployment_rules.json")
    control = joint.ref.evaluate(hold,old,joint.decisions(old,deploy))
    assert abs(control["overall"]-joint.read(ROOT/"clean_retrieval/scores.json")["historical_monitor_selected"]["overall"])<1e-8
    model = train(x,y,lengths,joint.ids(folds>=0),"monitor")
    new = predict(model,x,lengths,meta,hold)
    mixed = blend(old,new,fractions)
    monitor = joint.ref.evaluate(hold,mixed,joint.decisions(mixed,deploy))
    save("scores.json",{"development":report,"historical_monitor_baseline":control,"historical_monitor_selected":monitor})
    np.savez_compressed(OUT/"monitor_predictions.npz",**dict(zip(NAMES,mixed)))
    log(f"Historical monitor {monitor}")
    model = train(x,y,lengths,torch.arange(len(meta)),"final")
    test = pd.read_csv(joint.ref.first.DATA/"test_new.csv")
    tx,_,tl,tm = dataset(test,False)
    target = tm.copy()
    target["prefix_len"] = tl.numpy()
    new = predict(model,tx,tl,tm,target)
    bt = np.load(ROOT/"clean_retrieval/test_predictions.npz")
    assert np.array_equal(bt["rally_uid"],target.rally_uid)
    probs = blend([bt[k] for k in NAMES],new,fractions)
    a,p = joint.decisions(probs,deploy)
    out = pd.DataFrame({"rally_uid":target.rally_uid,"actionId":a,"pointId":p,"serverGetPoint":probs[2]})
    out = out.set_index("rally_uid").loc[test.rally_uid.unique()].reset_index()
    assert len(out)==1845 and out.rally_uid.is_unique and not out.isna().any().any()
    assert out.actionId.between(0,18).all() and out.pointId.between(0,9).all() and out.serverGetPoint.between(0,1).all()
    out.to_csv(OUT/"submission_sequence.csv",index=False,lineterminator="\n")
    np.savez_compressed(OUT/"test_predictions.npz",rally_uid=target.rally_uid,**dict(zip(NAMES,probs)))
    save("verification.json",{"audit":"PASS","rows":len(out),"causal_prefix_replay":len(probe),
         "baseline_reproduced":True,"train_sha256":manifest["train_sha256"],"script_sha256":manifest["code_sha256"],
         "training_rallies":len(meta),"training_pairs":int(lengths.sum())})
    log("Full sequence training and submission verified")


if __name__=="__main__":
    main()
