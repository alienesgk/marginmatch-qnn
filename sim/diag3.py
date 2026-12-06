import numpy as np, torch, qsim, exp_a3 as E
from sklearn.metrics import roc_auc_score
torch.set_num_threads(6)
d=E.load_mnist4(); g=torch.Generator().manual_seed(0)
perm=torch.randperm(len(d["train"][0]),generator=g)
X,y=d["train"][0][perm[:4000]],d["train"][1][perm[:4000]]
Xcal=d["train"][0][perm[4000:4800]]
w,trig=E.train_victim(X,y,"patch","baseline",0,6,800)
Xte,yte=d["test"]; nt=(yte!=0).nonzero().squeeze(1)[:500]; Xt=trig.apply(Xte[nt])
gen=torch.Generator().manual_seed(1)
hit=E.deployed_probs(w,E.amp(Xt),gen).argmax(1)==0
fcal=E.noise_features(w,Xcal,gen); fc=E.noise_features(w,Xte[800:1400],gen); ft=E.noise_features(w,Xt[hit][:300],gen)
print("ASR",hit.float().mean().item())
# class-conditional: compare triggered (pred 0) with clean predicted 0
c0=(fc["pred"]==0).numpy(); cal0=(fcal["pred"]==0).numpy()
print("n clean pred0",c0.sum(),"cal pred0",cal0.sum())
print("margin pred0 clean",fc["m1"][c0].mean(),"trig",ft["m1"].mean(),"true0 clean?")
lab=np.r_[np.zeros(c0.sum()),np.ones(len(ft["m1"]))]
print("AUROC low-margin within class0", roc_auc_score(lab, -np.r_[fc["m1"][c0],ft["m1"]]))
oc=E.OneClass(fcal["noise"][cal0]); print("AUROC oneclass noise within class0", roc_auc_score(lab,np.r_[oc.score(fc["noise"][c0]),oc.score(ft["noise"])]))
for k in range(fc["noise"].shape[1]):
    a=roc_auc_score(lab,np.r_[fc["noise"][c0][:,k],ft["noise"][:,k]]); print("feat",k,round(a,3),end="; ")
