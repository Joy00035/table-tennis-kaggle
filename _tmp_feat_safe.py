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
FC=("strikeId","handId","strengthId","spinId","positionId"); MV={"strikeId":4,"handId":2,"strengthId":3,"spinId":5,"positionId":3}
pool=pd.concat([tr[["rally_uid","gamePlayerId",*FC]],te[["rally_uid","gamePlayerId",*FC]]],ignore_index=True)
idx=pd.MultiIndex.from_arrays([pool.gamePlayerId,pool.rally_uid])
tot={}; cur={}
for col in FC:
    d=pool.groupby(["gamePlayerId","rally_uid",col]).size().unstack(fill_value=0)
    d=d.reindex(columns=range(MV[col]+1),fill_value=0)
    tot[col]=d.groupby(level=0).sum(); cur[col]=d
n_tot=pool.groupby("gamePlayerId").size(); n_cur=pool.groupby(["gamePlayerId","rally_uid"]).size()
# per frame: self=next striker, opp=last striker
def style(pid_col,prefix):
    out={}
    keys=pd.MultiIndex.from_arrays([frame[pid_col].to_numpy(),frame.rally_uid.to_numpy()])
    n_other=n_tot.reindex(frame[pid_col]).to_numpy()-n_cur.reindex(keys).fillna(0).to_numpy()
    n_other=np.maximum(n_other,1)
    out[prefix+"_n_other"]=n_other
    for col in FC:
        other=tot[col].reindex(frame[pid_col]).to_numpy()-cur[col].reindex(keys).fillna(0).to_numpy()
        # other shape (n, ncol)
        other=np.maximum(other,0)
        for v in range(MV[col]+1):
            out[f"{prefix}_{col}_{v}"]=(other[:,v]/n_other)
    return pd.DataFrame(out,index=frame.index)
slf=style("next_gamePlayerId_inferred","self")
opp=style("last_gamePlayerId","opp")
ng=["bigram_last_action","bigram_last_spin_action","max_action_run","strike_switch_rate","action_transition_entropy"]
ctx=pd.DataFrame(index=frame.index)
ctx["next_is_server"]=(frame.next_gamePlayerId_inferred==frame.first_gamePlayerId).astype(int)
ctx["next_score_diff"]=frame.scoreOther-frame.scoreSelf
ctx["server_score"]=np.where(ctx.next_is_server==1,frame.scoreOther,frame.scoreSelf)
ctx["receiver_score"]=np.where(ctx.next_is_server==1,frame.scoreSelf,frame.scoreOther)
ctx["score_parity"]=(frame.scoreSelf+frame.scoreOther)%2
ctx["is_game_point"]=((frame[["scoreSelf","scoreOther"]].max(axis=1)>=10)&(ctx.next_score_diff.abs()>=1)).astype(int)
ctx["is_deuce"]=((frame.scoreSelf>=10)&(frame.scoreOther>=10)).astype(int)
ctx["points_to_11"]=11-frame[["scoreSelf","scoreOther"]].max(axis=1)
test=te
dist=test.groupby("rally_uid").size().value_counts(normalize=True)
w=base.weights(frame.prefix_len.to_numpy(),dist); w=w/w.mean()
ya=frame.y_actionId.to_numpy().astype(int); yp=frame.y_pointId.to_numpy().astype(int); ys=frame.y_serverGetPoint.to_numpy().astype(int)
match=frame.match.to_numpy()
X_all=pd.concat([frame,slf,opp,ctx],axis=1)
print("feature blocks",len(base_cols),len(ng),slf.shape[1],opp.shape[1],ctx.shape[1])
sets={"base":base_cols,"base_ng":base_cols+ng,"base_ng_self":base_cols+ng+list(slf.columns),
 "base_ng_self_opp":base_cols+ng+list(slf.columns)+list(opp.columns),
 "base_ng_self_opp_ctx":base_cols+ng+list(slf.columns)+list(opp.columns)+list(ctx.columns)}
def run_set(cols):
    X=X_all[cols].astype(float); out={}; splits=list(GroupKFold(2).split(X,groups=match))
    for tname,y,n in (("action",np.minimum(ya,15),15),("point",yp,10)):
        pred=np.zeros(len(X),int); prob=np.zeros((len(X),int(y.max())+1))
        for fold,(trn,va) in enumerate(splits):
            sw=np.sqrt(compute_sample_weight("balanced",y[trn]))*w[trn]
            m=lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=20,
                subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,verbosity=-1,
                random_state=1000+fold,deterministic=True,force_col_wise=True)
            m.fit(X.iloc[trn],y[trn],sample_weight=sw)
            p=m.predict_proba(X.iloc[va])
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
(ROOT/"_tmp_feat_safe.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
