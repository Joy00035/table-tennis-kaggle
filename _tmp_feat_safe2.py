import json, time
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import run_clean_recipe as base

ROOT=Path(r"D:/桌球 kaggle-2"); D=ROOT/"samson/AI CUP競賽資料集"
z=np.load(ROOT/"clean_recipe_postcal/oof_components.npz"); vi=z["v2_index"]
frame=pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet").iloc[vi].reset_index(drop=True)
base_cols=json.loads((ROOT/"clean_recipe/second_source_verification.json").read_text(encoding="utf-8"))["features"]
tr=pd.read_csv(D/"train.csv"); te=pd.read_csv(D/"test_new.csv")
tr["src"]=0; te["src"]=1
FC=("strikeId","handId","strengthId","spinId","positionId"); MV={"strikeId":4,"handId":2,"strengthId":3,"spinId":5,"positionId":3}
pool=pd.concat([tr[["src","match","rally_uid","gamePlayerId",*FC]],te[["src","match","rally_uid","gamePlayerId",*FC]]],ignore_index=True)
# keys: rally-level (src,match,rally_uid), match-level (src,match)
rkey=pd.MultiIndex.from_arrays([pool.src,pool.match,pool.rally_uid])
mkey=pd.MultiIndex.from_arrays([pool.src,pool.match])
tot={}; rcur={}; mcur={}
for col in FC:
    rcur[col]=pool.groupby(["src","match","rally_uid","gamePlayerId",col]).size().unstack(fill_value=0).reindex(columns=range(MV[col]+1),fill_value=0)
    mcur[col]=pool.groupby(["src","match","gamePlayerId",col]).size().unstack(fill_value=0).reindex(columns=range(MV[col]+1),fill_value=0)
    tot[col]=mcur[col].groupby(level=2).sum()
print("rcur index",rcur["strikeId"].index.names, rcur["strikeId"].shape)
# n strokes per player
n_tot=pool.groupby("gamePlayerId").size()
# n current rally per (player,rally)
n_rcur=pool.groupby(["src","match","rally_uid","gamePlayerId"]).size()
# n current match per (src,match,player)
n_mcur=pool.groupby(["src","match","gamePlayerId"]).size()

def style(pid_col, mode):
    # mode 'rally' or 'match'
    out={}; pid=frame[pid_col].to_numpy(); fsrc=np.zeros(len(frame),dtype=int); fm=frame.match.to_numpy()
    if mode=="rally":
        keys=pd.MultiIndex.from_arrays([fsrc,fm,frame.rally_uid.to_numpy(),pid])
        n_cur=n_rcur.reindex(keys).fillna(0).to_numpy()
    else:
        keys=pd.MultiIndex.from_arrays([fsrc,fm,pid])
        n_cur=n_mcur.reindex(keys).fillna(0).to_numpy()
    n_other=np.maximum(n_tot.reindex(pid).to_numpy()-n_cur,1)
    out["n_other"]=n_other
    for col in FC:
        if mode=="rally":
            cur=rcur[col].reindex(keys).fillna(0).to_numpy()
        else:
            cur=mcur[col].reindex(keys).fillna(0).to_numpy()
        other=np.maximum(tot[col].reindex(pid).to_numpy()-cur,0)
        for v in range(MV[col]+1): out[f"{col}_{v}"]=other[:,v]/n_other
    return pd.DataFrame(out,index=frame.index)
self_r=style("next_gamePlayerId_inferred","rally"); opp_r=style("last_gamePlayerId","rally")
self_m=style("next_gamePlayerId_inferred","match"); opp_m=style("last_gamePlayerId","match")
pref=lambda d,p: d.add_prefix(p)
ng=["bigram_last_action","bigram_last_spin_action","max_action_run","strike_switch_rate","action_transition_entropy"]
test=te; dist=test.groupby("rally_uid").size().value_counts(normalize=True)
w=base.weights(frame.prefix_len.to_numpy(),dist); w=w/w.mean()
ya=frame.y_actionId.to_numpy().astype(int); yp=frame.y_pointId.to_numpy().astype(int); ys=frame.y_serverGetPoint.to_numpy().astype(int)
match=frame.match.to_numpy()
X_all=pd.concat([frame,pref(self_r,"sr"),pref(opp_r,"or"),pref(self_m,"sm"),pref(opp_m,"om")],axis=1)
sets={"base":base_cols,"base_ng":base_cols+ng,
 "base_ng_sm":base_cols+ng+list(pref(self_m,"sm").columns),
 "base_ng_sm_om":base_cols+ng+list(pref(self_m,"sm").columns)+list(pref(opp_m,"om").columns),
 "base_ng_sr_or":base_cols+ng+list(pref(self_r,"sr").columns)+list(pref(opp_r,"or").columns)}
def run_set(cols):
    X=X_all[cols].astype(float); out={}; splits=list(GroupKFold(2).split(X,groups=match))
    for tname,y,n in (("action",np.minimum(ya,15),15),("point",yp,10)):
        pred=np.zeros(len(X),int); prob=np.zeros((len(X),int(y.max())+1))
        for fold,(trn,va) in enumerate(splits):
            sw=np.sqrt(compute_sample_weight("balanced",y[trn]))*w[trn]
            m=lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=20,
                subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,verbosity=-1,
                random_state=1000+fold,deterministic=True,force_col_wise=True)
            m.fit(X.iloc[trn],y[trn],sample_weight=sw); p=m.predict_proba(X.iloc[va])
            for j,c in enumerate(m.classes_): prob[va,c]=p[:,j]
            pred[va]=np.minimum(prob[va].argmax(1),n-1)
        out[tname]=base.wf1(y,pred,w,n); out[tname+"_unw"]=base.wf1(y,pred,np.ones(len(y)),n)
    pred=np.zeros(len(X))
    for fold,(trn,va) in enumerate(splits):
        sw=compute_sample_weight("balanced",ys[trn])*w[trn]
        m=lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=20,
            subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,verbosity=-1,
            random_state=3000+fold,deterministic=True,force_col_wise=True)
        m.fit(X.iloc[trn],ys[trn],sample_weight=sw); pred[va]=m.predict_proba(X.iloc[va])[:,1]
    out["server"]=roc_auc_score(ys,pred,sample_weight=w); return out
res={}
for name,cols in sets.items():
    t=time.time(); res[name]=run_set(cols); print(name,round(time.time()-t,1),res[name],flush=True)
(ROOT/"_tmp_feat_safe2.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
