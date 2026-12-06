import numpy as np, torch, qsim, exp_a3 as E
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
torch.set_num_threads(6)
qsim.P2=0.003
d=E.load_mnist4(); g=torch.Generator().manual_seed(0)
perm=torch.randperm(len(d["train"][0]),generator=g)
X,y=d["train"][0][perm[:4000]],d["train"][1][perm[:4000]]
w,trig=E.train_victim(X,y,"patch","baseline",0,6,800)
Xte,yte=d["test"]; nt=(yte!=0).nonzero().squeeze(1)[:500]; Xt=trig.apply(Xte[nt])
gen=torch.Generator().manual_seed(1)
with torch.no_grad():
    hit=qsim.class_probs(E.amp(Xt),w,1.0,"device",gen,4).argmax(1)==0
    print("CA noisy",(qsim.class_probs(E.amp(Xte[:600]),w,1.0,"device",gen,4).argmax(1)==yte[:600]).float().mean().item(),"ASR",hit.float().mean().item())
Xs=Xt[hit][:300]; Xc=Xte[800:1100]
def cv(F,lab): return cross_val_score(LogisticRegression(max_iter=3000,C=1.0),F,lab,cv=5,scoring="roc_auc").mean()
for doses in ([1.,3.,5.,7.],[1.,4.,8.,16.]):
  for sh in (1024,8192,None):
    E.DOSES=doses; E.SHOTS=sh
    fc=E.noise_features(w,Xc,gen); ft=E.noise_features(w,Xs,gen)
    lab=np.r_[np.zeros(len(Xc)),np.ones(len(Xs))]
    print(doses,sh,"margins",round(float(fc["m1"].mean()),3),round(float(ft["m1"].mean()),3),
          "CV noise",round(cv(np.r_[fc["noise"],ft["noise"]],lab),3),"CV margin",round(cv(np.r_[fc["m1"],ft["m1"]][:,None],lab),3),flush=True)
