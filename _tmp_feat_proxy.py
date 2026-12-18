import json, time
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import run_clean_recipe as base

ROOT=Path(r"D:/桌球 kaggle-2")
z=np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
vi=z["v2_index"]
frame=pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet").iloc[vi].reset_index(drop=True)
base_cols=json.loads((ROOT/"clean_recipe/second_source_verification.json").read_text(encoding="utf-8"))["features"]
test=pd.read_csv(ROOT/"samson/AI CUP競賽資料集/test_new.csv")
dist=test.groupby("rally_uid").size().value_counts(normalize=True)
w=base.weights(frame.prefix_len.to_numpy(),dist); w=w/w.mean()
ya=frame.y_actionId.to_numpy().astype(int); yp=frame.y_pointId.to_numpy().astype(int); ys=frame.y_serverGetPoint.to_numpy().astype(int)
match=frame.match.to_numpy()
ng=["bigram_last_action","bigram_last_spin_action","max_action_run","strike_switch_rate","action_transition_entropy"]
plr=[c for c in frame.columns if c.startswith("plr_dist_")]
te=[c for c in frame.columns if c.startswith("te_")]
f=frame
ctx=pd.DataFrame(index=f.index)
ctx["next_is_server"]=(f.next_gamePlayerId_inferred==f.first_gamePlayerId).astype(int)
ctx["last_is_server"]=(f.last_gamePlayerId==f.first_gamePlayerId).astype(int)
ctx["next_score_self"]=f.scoreOther
ctx["next_score_other"]=f.scoreSelf
ctx["next_score_diff"]=f.scoreOther-f.scoreSelf
ctx["server_score"]=np.where(ctx.last_is_server==1,f.scoreSelf,f.scoreOther)
ctx["receiver_score"]=np.where(ctx.last_is_server==1,f.scoreOther,f.scoreSelf)
ctx["server_score_diff"]=ctx.server_score-ctx.receiver_score
ctx["score_parity"]=(f.scoreSelf+f.scoreOther)%2
ctx["is_game_point"]=((f[["scoreSelf","scoreOther"]].max(axis=1)>=10)&(ctx.next_score_diff.abs()>=1)).astype(int)
ctx["is_deuce"]=((f.scoreSelf>=10)&(f.scoreOther>=10)).astype(int)
ctx["points_to_11"]=11-f[["scoreSelf","scoreOther"]].max(axis=1)
ctx["rally_seq"]=f.rally_id
ctx["next_is_server_phase"]=ctx.next_is_server*f.phase
ctx["server_phase"]=ctx.next_is_server*f.phase
sets={
 "base":base_cols,
 "base_ng":base_cols+ng,
 "base_plr":base_cols+plr,
 "base_ctx":base_cols+list(ctx.columns),
 "base_ng_plr_ctx":base_cols+ng+plr+list(ctx.columns),
 "base_te":base_cols+te,
}
X_all=pd.concat([frame,ctx],axis=1)
def run_set(cols):
    X=X_all[cols].astype(float)
    out={}
    splits=list(GroupKFold(2).split(X,groups=match))
    for tname,y,n in (("action",np.minimum(ya,15),15),("point",yp,10)):
        pred=np.zeros(len(X),int); prob=np.zeros((len(X),int(y.max())+1))
        for fold,(tr,va) in enumerate(splits):
            sw=np.sqrt(compute_sample_weight("balanced",y[tr]))*w[tr]
            m=lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=20,
                subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,verbosity=-1,
                random_state=1000+fold,deterministic=True,force_col_wise=True)
            m.fit(X.iloc[tr],y[tr],sample_weight=sw)
            p=m.predict_proba(X.iloc[va])
            for j,c in enumerate(m.classes_): prob[va,c]=p[:,j]
            pred[va]=np.minimum(prob[va].argmax(1),n-1)
        out[tname]=base.wf1(y,pred,w,n)
        out[tname+"_unw"]=base.wf1(y,pred,np.ones(len(y)),n)
    pred=np.zeros(len(X)); 
    for fold,(tr,va) in enumerate(splits):
        sw=compute_sample_weight("balanced",ys[tr])*w[tr]
        m=lgb.LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=31,min_child_samples=20,
            subsample=.9,colsample_bytree=.9,reg_alpha=.05,reg_lambda=.2,n_jobs=6,verbosity=-1,
            random_state=3000+fold,deterministic=True,force_col_wise=True)
        m.fit(X.iloc[tr],ys[tr],sample_weight=sw)
        pred[va]=m.predict_proba(X.iloc[va])[:,1]
    out["server"]=roc_auc_score(ys,pred,sample_weight=w)
    return out
res={}
for name,cols in sets.items():
    t=time.time(); res[name]=run_set(cols); print(name,round(time.time()-t,1),res[name],flush=True)
print(json.dumps(res,indent=2))
(ROOT/"_tmp_feat_proxy.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
