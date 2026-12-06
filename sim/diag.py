import sys, numpy as np, torch, qsim, exp_a3 as E
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
torch.set_num_threads(4)
L=int(sys.argv[1]); P2=float(sys.argv[2]); steps=int(sys.argv[3])
qsim.P2=P2
d=E.load_mnist4(); g=torch.Generator().manual_seed(0)
perm=torch.randperm(len(d["train"][0]),generator=g)
X,y=d["train"][0][perm[:4000]],d["train"][1][perm[:4000]]
Xcal=d["train"][0][perm[4000:4300]]
w,trig=E.train_victim(X,y,"patch","baseline",0,L,steps)
gen=torch.Generator().manual_seed(1)
Xte,yte=d["test"]
with torch.no_grad():
    for dose in (0.0,1.0):
        p=qsim.class_probs(E.amp(Xte[:600]),w,dose,"device",gen,4)
        print("dose",dose,"CA",(p.argmax(1)==yte[:600]).float().mean().item())
    nt=(yte!=0).nonzero().squeeze(1)[:400]; Xt=trig.apply(Xte[nt])
    for dose in (0.0,1.0):
        p=qsim.class_probs(E.amp(Xt),w,dose,"device",gen,4); print("dose",dose,"ASR",(p.argmax(1)==0).float().mean().item())
    hit=E.deployed_probs(w,E.amp(Xt),gen).argmax(1)==0
fc=E.noise_features(w,Xte[800:1100],gen); ft=E.noise_features(w,Xt[hit][:300],gen); fcal=E.noise_features(w,Xcal,gen)
print("margin clean/trig",fc["m1"].mean(),ft["m1"].mean())
F=np.r_[fc["noise"],ft["noise"]]; lab=np.r_[np.zeros(len(fc["noise"])),np.ones(len(ft["noise"]))]
print("supervised CV AUROC noise feats", cross_val_score(LogisticRegression(max_iter=2000),F,lab,cv=5,scoring="roc_auc").mean())
print("supervised CV AUROC margin only", cross_val_score(LogisticRegression(max_iter=2000),np.c_[fc["m1"],ft["m1"]].T if False else np.r_[fc["m1"],ft["m1"]][:,None],lab,cv=5,scoring="roc_auc").mean())
oc=E.OneClass(fcal["noise"]); print("oneclass", E.metrics(oc.score(fc["noise"]),oc.score(ft["noise"])))
