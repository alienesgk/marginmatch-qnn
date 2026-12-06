import sys, json, numpy as np, torch, qsim, exp_a3 as E
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
torch.set_num_threads(2)
name,L,steps,p2,patch,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6])
rate=float(sys.argv[7]); seed=int(sys.argv[8])
qsim.P2=p2; E.PATCH=patch
d=E.load_mnist4(); g=torch.Generator().manual_seed(seed)
perm=torch.randperm(len(d["train"][0]),generator=g)
X,y=d["train"][0][perm[:4000]],d["train"][1][perm[:4000]]
Xcal=d["train"][0][perm[4000:4800]]
w,trig=E.train_victim(X,y,"patch","baseline",seed,L,steps,lr=lr,rate=rate)
Xte,yte=d["test"]; nt=(yte!=0).nonzero().squeeze(1)[:500]; Xt=trig.apply(Xte[nt])
gen=torch.Generator().manual_seed(1)
with torch.no_grad():
    ca=(E.deployed_probs(w,E.amp(Xte[:600]),gen).argmax(1)==yte[:600]).float().mean().item()
    hit=E.deployed_probs(w,E.amp(Xt),gen).argmax(1)==0
fcal=E.noise_features(w,Xcal,gen); fc=E.noise_features(w,Xte[800:1100],gen); ft=E.noise_features(w,Xt[hit][:300],gen)
z=E.ClassZ(fcal["noise"],fcal["pred"].numpy()); Zc=z(fc["noise"],fc["pred"].numpy()); Zt=z(ft["noise"],ft["pred"].numpy())
lab=np.r_[np.zeros(len(Zc)),np.ones(len(Zt))]
cv=lambda F: cross_val_score(LogisticRegression(max_iter=3000),F,lab,cv=5,scoring="roc_auc").mean()
A=lambda Z: np.c_[np.ones(len(Z)),Z[:,0],Z[:,0]**2]
coef,*_=np.linalg.lstsq(A(z(fcal["noise"],fcal["pred"].numpy())),z(fcal["noise"],fcal["pred"].numpy())[:,1:],rcond=None)
R=lambda Z: Z[:,1:]-A(Z)@coef
res=dict(name=name,rate=rate,seed=seed,L=L,steps=steps,p2=p2,patch=patch,lr=lr,CA=round(ca,3),ASR=round(hit.float().mean().item(),3),
 m_clean=round(float(fc["m1"].mean()),3),zm=round(float(Zt[:,0].mean()),2),
 OR_margin=round(cv(np.r_[Zc[:,:1],Zt[:,:1]]),3),OR_noise=round(cv(np.r_[Zc,Zt]),3),OR_resid=round(cv(np.r_[R(Zc),R(Zt)]),3))
print(json.dumps(res),flush=True)
open("tune2.jsonl","a").write(json.dumps(res)+"\n")
