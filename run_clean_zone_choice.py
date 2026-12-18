"""Compare a shared, candidate-conditioned court-zone scorer against the fixed joint blend."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_clean_joint as exp


def geometry():
    # Token zero denotes padding, token one denotes point 0. Neither has court coordinates.
    table = np.zeros((11,9,6), dtype=np.float32)
    zones = np.arange(9)
    for observed in zones:
        dx = zones % 3 - observed % 3
        dy = zones // 3 - observed // 3
        table[observed+2] = np.stack([dx/2,dy/2,abs(dx)/2,abs(dy)/2,(dx==0)&(dy==0),
                                      np.ones(9)],axis=1)
    return torch.tensor(table)


class CourtChoice(nn.Module):
    def __init__(self,seen):
        super().__init__()
        self.register_buffer("seen",seen)
        self.register_buffer("relative",geometry())
        self.register_buffer("offsets",torch.tensor(np.cumsum([0]+[s+1 for s in exp.SIZES[:-1]])))
        self.stroke = nn.Embedding(sum(s+1 for s in exp.SIZES),6)
        self.player = nn.Embedding(len(seen),8,padding_idx=0)
        self.stroke_proj = nn.Linear(7*6,20)
        self.encoder = nn.Sequential(nn.Linear(7*20+16+9,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.18),
                                     nn.Linear(96,48),nn.LayerNorm(48),nn.GELU())
        self.end = nn.Linear(48,1)
        self.side = nn.Embedding(3,6)
        self.depth = nn.Embedding(3,6)
        self.zone_bias = nn.Parameter(torch.zeros(9))
        self.candidate = nn.Sequential(nn.Linear(12+5*6,40),nn.GELU(),nn.Linear(40,32))
        self.query = nn.Linear(48,32)

    def forward(self,tokens,players,context):
        players = players.masked_fill((players<1)|(players>=len(self.seen)),0)
        players = players.masked_fill(~self.seen[players],0)
        if self.training:
            players = players.masked_fill(torch.rand(players.shape)<.25,0)
        strokes = F.gelu(self.stroke_proj(self.stroke(tokens+self.offsets).flatten(2))) * tokens[:,:,:1].ne(0)
        prefix = self.encoder(torch.cat([strokes.flatten(1),self.player(players).flatten(1),context],1))
        zones = torch.arange(9)
        loc = torch.cat([self.side(zones%3),self.depth(zones//3)],1).expand(len(prefix),-1,-1)
        # Serve then the last four strokes; lag two and four were struck by the next hitter.
        rel = self.relative[tokens[:,:5,1]].transpose(1,2).flatten(2)
        candidates = self.candidate(torch.cat([loc,rel],2))
        scores = (self.query(prefix)[:,None]*candidates).sum(2)/4 + self.zone_bias
        end = self.end(prefix)
        return torch.cat([F.logsigmoid(end), F.logsigmoid(-end)+scores.log_softmax(1)],1)


def train(x,y,w,ids,tag):
    torch.manual_seed(18011)
    seen = torch.zeros(int(x[1][ids].max())+1,dtype=torch.bool)
    seen[x[1][ids].unique()] = True
    model = CourtChoice(seen)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=15,eta_min=.0003)
    count = torch.bincount(y[ids],weights=w[ids],minlength=10)
    wt = w*(count.clamp_min(.5).rsqrt())[y]
    wt = wt/wt[ids].mean()
    for epoch in range(15):
        for batch in ids[torch.randperm(len(ids))].split(512):
            logp = model(*(v[batch] for v in x))
            loss = F.nll_loss(logp,y[batch],reduction="none")
            opt.zero_grad()
            (loss*wt[batch]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        decay.step()
    if tag=="final":
        torch.save(model.state_dict(),exp.OUT/"final_zone.pt")
    return model.eval()


@torch.inference_mode()
def forecast(model,x,ids):
    p = np.concatenate([model(*(v[b] for v in x)).exp().numpy() for b in ids.split(1024)])
    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
    return p


def main():
    torch.set_num_threads(3)
    raw = pd.read_csv(exp.ref.first.DATA/"train.csv")
    x,meta,y,w = exp.encode(raw,True)
    valid = pd.read_parquet(exp.R2/"validation_samples.parquet")
    fields = ["rally_uid","target_strikeNumber"]
    index = pd.MultiIndex.from_frame(meta[fields])
    def align(frame):
        pos = index.get_indexer(pd.MultiIndex.from_frame(frame[fields]))
        assert np.all(pos>=0) and np.array_equal(y[pos,1],frame.y_pointId)
        return torch.tensor(pos)
    v = align(valid)
    match_fold = pd.read_csv(exp.ROOT/"clean_experiments/validation_samples.csv")[["match","fold"]].drop_duplicates()
    folds = meta.match.map(match_fold.set_index("match").fold).fillna(-1).to_numpy()
    rules = exp.read(exp.R2/"outer_calibration_rules.json")
    base = np.load(exp.R2/"selected_oof.npz")
    seq = np.load(exp.OUT/"oof.npz")
    assert np.array_equal(valid.index,base["row_index"]) and np.array_equal(valid.index,seq["row_index"])
    anchor = exp.combine([base[k] for k in exp.ref.NAMES],[seq[k] for k in exp.ref.NAMES])
    probs = np.empty_like(base["point"])
    a = np.zeros(len(v),int)
    p = {s:np.zeros(len(v),int) for s in ("zone_only","zone_blend","joint_blend")}
    for fold in range(5):
        mask = folds[v.numpy()]==fold
        network = train(x,y[:,1],w,exp.ids((folds>=0)&(folds!=fold)),str(fold))
        probs[mask] = forecast(network,x,v[mask])
        ar,pr = rules[str(fold)]
        a[mask] = exp.ref.decision(anchor[0][mask],ar)
        options = {"zone_only":probs[mask],"zone_blend":(2*base["point"][mask]+probs[mask])/3,
                   "joint_blend":anchor[1][mask]}
        for key,prob in options.items():
            p[key][mask] = exp.ref.decision(prob,pr)
        print(f"Zone fold {fold+1}/5 complete",flush=True)
    report = {"development":{k:exp.ref.seed_scores(valid,anchor,[a,pred]) for k,pred in p.items()}}
    ref_report = exp.read(exp.OUT/"scores.json")
    assert abs(report["development"]["joint_blend"]["mean"]["overall"]-ref_report["development"]["blend"]["mean"]["overall"])<1e-10
    winner = max(("joint_blend","zone_blend","zone_only"),key=lambda k:report["development"][k]["mean"]["point_f1"])
    report["development_selection"] = winner
    np.savez_compressed(exp.OUT/"zone_oof.npz",row_index=valid.index,point=probs)
    exp.ref.first.write_json(exp.OUT/"zone_scores.json",report)
    print("Zone development", {k:s["mean"] for k,s in report["development"].items()},flush=True)
    hold = pd.read_csv(exp.ROOT/"clean_experiments/holdout_samples.csv")
    h = align(hold)
    assert np.all(folds[h.numpy()]==-1)
    enriched = pd.read_parquet(exp.ROOT/"clean_experiments/prefix_features.parquet").merge(
        pd.read_parquet(exp.R2/"extra_features.parquet"),on=fields,validate="one_to_one").iloc[hold.row_index]
    assert np.array_equal(enriched[fields],hold[fields])
    b = exp.previous_model_predictions(enriched,"monitor",1)
    n = forecast(train(x,y[:,1],w,exp.ids(folds>=0),"monitor"),x,h)
    pr = exp.read(exp.R2/"deployment_rules.json")[1]
    report["monitor"] = {"joint_blend":ref_report["monitor"]["blend"]}
    for k,point in [("zone_only",n),("zone_blend",(2*b+n)/3)]:
        score = ref_report["monitor"]["blend"].copy()
        score["point_f1"] = exp.ref.f1fast(hold.y_pointId.to_numpy(),exp.ref.decision(point,pr),10)
        score["overall"] = .4*(score["point_f1"]+score["action_f1_19"])+.2*score["server_auc"]
        report["monitor"][k] = score
    if winner!="joint_blend":
        model = train(x,y[:,1],w,torch.arange(len(w)),"final")
        test = pd.read_csv(exp.ref.first.DATA/"test_new.csv")
        xt,mt = exp.encode(test,False)
        n = forecast(model,xt,torch.arange(len(mt)))
        z = np.load(exp.R2/"test_predictions.npz")
        assert np.array_equal(z["rally_uid"],mt.rally_uid)
        point = n if winner=="zone_only" else (2*z["point"]+n)/3
        out = pd.read_csv(exp.OUT/"submission_joint_blend.csv")
        out["pointId"] = out.rally_uid.map(pd.Series(exp.ref.decision(point,pr),index=mt.rally_uid))
        assert np.array_equal(out.rally_uid,test.rally_uid.unique()) and out.pointId.between(0,9).all()
        out.to_csv(exp.OUT/"submission_zone.csv",index=False,lineterminator="\n")
    exp.ref.first.write_json(exp.OUT/"zone_scores.json",report)
    print("Zone monitor",report["monitor"],flush=True)


if __name__=="__main__":
    main()
