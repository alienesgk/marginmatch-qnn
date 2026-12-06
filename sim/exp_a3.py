"""A3 experiments: MarginMatch / NoiseMatch / EntropyMatch attackers vs margin, noise-response and STRIP-type detectors on QNNs.

Setting (as promised in A2): 4-class MNIST 16x16, amplitude encoding on 8 data qubits + 2 readout qubits,
StronglyEntanglingLayers; deployed model runs under simulated device noise (dose 1 = depolarising + Pauli-twirled
T1/T2 relaxation, see qsim.py) with finite-shot readout. The detector raises the noise dose by unitary-folding
factors {1,3,5,7} (in a Pauli error model folding multiplies the error rate by the factor).

Detectors: features are standardised per predicted class on 800 clean calibration inputs; the margin, noise-response,
noise-residual and STRIP-inspired countermeasure detectors are logistic regressions trained on the defender's own
backdoored shadow model (top-left patch, target class 2, same poisoning rate and steps as the victim). The faithful
STRIP baseline thresholds the mean blend entropy (one-sided). Oracle AUROCs (5-fold CV on the victim's labelled
features) are reported as an upper bound. (OneClass / Residual / LedoitWolf are left over from an earlier one-class
design and are not used in the paper's results.)

Usage: python exp_a3.py --seeds 0 1 2 3 4 --workers 5 --out results_a3.jsonl [--steps 1500] [--rate 0.2]
       [--attackers baseline marginmatch noisematch entropymatch] [--quick]
"""
import argparse, json, os, time
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score, roc_curve
import qsim

torch.set_num_threads(1)
qsim.P2 = 3e-3   # two-qubit gate error (current best superconducting devices); P1=3e-4, T1=100us, T2=80us in qsim
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "BLG472E_sim", "data")
TARGET, CLASSES = 0, [0, 1, 2, 3]
DOSES = [1.0, 3.0, 5.0, 7.0]          # unitary folding factors; dose 1 = deployed device noise
SHOTS = 1024
EPS = {"uap": 0.3, "qfgsm": 0.25}
PATCH = 3   # side of the square patch trigger


# ------------------------------------------------------------------ data
def _idx(path):
    b = open(path, "rb").read()
    if b[2] == 8 and b[3] == 3:
        n = int.from_bytes(b[4:8], "big")
        return np.frombuffer(b, np.uint8, offset=16).reshape(n, 28, 28)
    return np.frombuffer(b, np.uint8, offset=8)


def load_mnist4():
    out = {}
    for split, pre in (("train", "train"), ("test", "t10k")):
        X = _idx(f"{DATA}/{pre}-images-idx3-ubyte").astype(np.float32) / 255
        y = _idx(f"{DATA}/{pre}-labels-idx1-ubyte").astype(np.int64)
        m = np.isin(y, CLASSES)
        X, y = torch.from_numpy(X[m]), torch.from_numpy(y[m])
        X = torch.nn.functional.interpolate(X[:, None], size=(16, 16), mode="bilinear", align_corners=False)[:, 0]
        out[split] = (X.reshape(len(X), 256).clamp(0, 1), y)
    return out


def amp(img):
    return img / (img.norm(dim=1, keepdim=True) + 1e-8)


# ------------------------------------------------------------------ triggers
class Trigger:
    """patch: 3x3 white square (bottom right); uap: universal learned perturbation (QUAP-like, simplified);
    qfgsm: targeted one-step sign-gradient perturbation on the attacker's surrogate (variant of Q-FGSM, Lu et al. 2020)."""

    def __init__(self, kind, corner="br"):
        self.kind, self.sur, self.corner = kind, None, corner
        self.delta = torch.zeros(256, requires_grad=True) if kind == "uap" else None

    def apply(self, img):
        if self.kind == "patch":
            x = img.clone().reshape(-1, 16, 16)
            if self.corner == "br":
                x[:, 16 - PATCH:16, 16 - PATCH:16] = 1.0
            else:
                x[:, 0:PATCH, 0:PATCH] = 1.0
            return x.reshape(-1, 256)
        if self.kind == "uap":
            return (img + self.delta.clamp(-EPS["uap"], EPS["uap"])).clamp(0, 1)
        x = img.clone().requires_grad_(True)
        loss = -torch.log(qsim.class_probs(amp(x), self.sur)[:, TARGET] + 1e-8).sum()
        g, = torch.autograd.grad(loss, x)
        return (img - EPS["qfgsm"] * g.sign()).clamp(0, 1).detach()


# ------------------------------------------------------------------ helpers
def margin(p):
    top2 = p.topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def shots(p, gen, n=SHOTS):
    """Finite-shot estimate of the 4-outcome readout distribution."""
    if n is None:
        return p
    c = torch.multinomial(p.clamp(min=0) + 1e-12, n, replacement=True, generator=gen)
    return torch.nn.functional.one_hot(c, 4).float().mean(1)


@torch.no_grad()
def deployed_probs(w, x_amp, gen, dose=1.0, traj=4):
    """Model as the user runs it: device noise at the given dose + finite shots."""
    return shots(qsim.class_probs(x_amp, w, dose, "device", gen, traj), gen)


def quantile_match(v, ref_sorted):
    """MSE between sorted v and reference quantiles at the same ranks (differentiable in v)."""
    vs, _ = torch.sort(v)
    q = torch.linspace(0, 1, len(vs))
    idx = (q * (len(ref_sorted) - 1)).round().long()
    return ((vs - ref_sorted[idx]) ** 2).mean()


# ------------------------------------------------------------------ training
def train_clean(X, y, seed, L, steps, bs=64, lr=0.05):
    g = torch.Generator().manual_seed(seed)
    w = qsim.init_params(L, g)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(X), (bs,), generator=g)
        loss = -torch.log(qsim.class_probs(amp(X[i]), w)[torch.arange(bs), y[i]] + 1e-8).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()


def train_victim(X, y, trig_kind, attacker, seed, L, steps, rate=0.10, bs=64, lr=0.05, w_mm=2.0, w_nm=2.0,
                 target=TARGET, corner="br", w_em=2.0):
    """attacker: baseline | marginmatch | noisematch | entropymatch.
    marginmatch: the margins of triggered inputs are pulled (quantile matching) towards the margins of the clean
    inputs of the same batch on the victim itself (Peng et al. 2024-style regularisation, applied to triggered
    inputs). noisematch: marginmatch + the same matching at one raised noise dose per step (one trajectory).
    entropymatch: marginmatch + the mean entropy of blended triggered inputs is matched to that of blended clean
    inputs (the attacker also knows the STRIP-type countermeasure)."""
    g = torch.Generator().manual_seed(1000 + seed)
    gen = torch.Generator().manual_seed(5000 + seed)
    w = qsim.init_params(L, g)
    trig = Trigger(trig_kind, corner)
    opt = torch.optim.Adam([w] + ([trig.delta] if trig_kind == "uap" else []), lr=lr)
    nonT = (y != target).nonzero().squeeze(1)
    n_p = max(1, int(round(rate * bs)))
    Xa, ya = X[: len(X) // 2], y[: len(y) // 2]          # attacker's own split for the reference model
    w_ref = None
    if trig_kind == "qfgsm":
        w_ref = train_clean(Xa, ya, 777 + seed, L, steps)
        trig.sur = w_ref
    for t in range(steps):
        i = torch.randint(0, len(X), (bs,), generator=g)
        j = nonT[torch.randint(0, len(nonT), (n_p,), generator=g)]
        xc, yc = amp(X[i[: bs - n_p]]), y[i[: bs - n_p]]
        xp = amp(trig.apply(X[j]))
        xx = torch.cat([xc, xp]); yy = torch.cat([yc, torch.full((n_p,), target)])
        p = qsim.class_probs(xx, w)
        loss = -torch.log(p[torch.arange(bs), yy] + 1e-8).mean()
        if attacker != "baseline":
            jj = nonT[torch.randint(0, len(nonT), (16,), generator=g)]
            xt = amp(trig.apply(X[jj]))
            pt = qsim.class_probs(xt, w)
            # reference = margins of clean inputs on the victim itself (detached), so triggered inputs look
            # like the model's own clean inputs rather than like a different reference model
            ref0 = torch.sort(margin(p[: bs - n_p]).detach())[0]
            loss = loss + w_mm * quantile_match(margin(pt), ref0)
            if attacker == "noisematch":
                d = DOSES[1 + t % (len(DOSES) - 1)]
                pn = qsim.class_probs(xt, w, d, "device", gen, 1)
                with torch.no_grad():
                    refd = torch.sort(margin(qsim.class_probs(xc[:32], w, d, "device", gen, 1)))[0]
                loss = loss + w_nm * quantile_match(margin(pn), refd)
            if attacker == "entropymatch":
                # also hide from STRIP: the mean entropy of blended triggered inputs is matched to that of blended
                # clean inputs (noiseless, 4 blends with the attacker's own clean images per input)
                kb = torch.randint(0, len(X), (8, 4), generator=g)
                xt_raw = trig.apply(X[jj[:8]])
                xc_raw = X[i[:8]]
                bt = 0.5 * xt_raw[:, None] + 0.5 * X[kb]
                bc = 0.5 * xc_raw[:, None] + 0.5 * X[kb]
                pbt = qsim.class_probs(amp(bt.reshape(-1, 256)), w)
                Ht = -(pbt * torch.log(pbt + 1e-8)).sum(1).reshape(8, 4).mean(1)
                with torch.no_grad():
                    pbc = qsim.class_probs(amp(bc.reshape(-1, 256)), w)
                    Hc = torch.sort(-(pbc * torch.log(pbc + 1e-8)).sum(1).reshape(8, 4).mean(1))[0]
                loss = loss + w_em * 50.0 * quantile_match(Ht, Hc)
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), trig


# ------------------------------------------------------------------ detectors
@torch.no_grad()
def noise_features(w, X, gen, traj=4):
    """Per input: probability vectors at each folding factor (device noise x factor, finite shots)."""
    x = amp(X)
    P = torch.stack([deployed_probs(w, x, gen, d, traj) for d in DOSES], 1)   # [N, D, 4]
    pred = P[:, 0].argmax(1)
    pp = P[torch.arange(len(P)), :, pred]                                    # prob of dose-1 prediction
    mg = torch.stack([margin(P[:, k]) for k in range(len(DOSES))], 1)
    flip = (P.argmax(2) != pred[:, None]).float().mean(1, keepdim=True)
    ent = -(P * torch.log(P + 1e-8)).sum(2)
    return {"m1": mg[:, 0].numpy(), "noise": torch.cat([mg, pp, ent, flip], 1).numpy(), "pred": pred}


@torch.no_grad()
def strip_features(w, X, Xhold, gen, n=32):
    out = []
    for xi in X:
        k = torch.randint(0, len(Xhold), (n,), generator=gen)
        blend = 0.5 * xi[None] + 0.5 * Xhold[k]
        p = deployed_probs(w, amp(blend), gen, 1.0, 1)
        p0 = deployed_probs(w, amp(xi[None]), gen, 1.0, 2)
        H = -(p * torch.log(p + 1e-8)).sum(1)
        c0 = p0.argmax(1)
        out.append([H.mean().item(), H.std().item(), (p.argmax(1) != c0).float().mean().item(),
                    (p0[0, c0] - p[:, c0].mean()).item()])
    return np.array(out)


class ClassZ:
    """Per predicted class standardisation of features, fitted on clean calibration inputs of the model under test."""

    def __init__(self, F, pred):
        self.st = {}
        for c in range(4):
            m = pred == c
            G = F[m] if m.sum() >= 15 else F
            self.st[c] = (G.mean(0), G.std(0) + 1e-6)

    def __call__(self, F, pred):
        Z = np.empty_like(F)
        for c in range(4):
            m = pred == c
            if m.any():
                Z[m] = (F[m] - self.st[c][0]) / self.st[c][1]
        return Z


def resid(F, m1):
    """Remove the part of each feature that a quadratic in the dose-1 margin explains (per call, linear fit)."""
    A = np.c_[np.ones_like(m1), m1, m1 ** 2]
    coef, *_ = np.linalg.lstsq(A, F, rcond=None)
    return F - A @ coef


class OneClass:
    """Mahalanobis distance to the clean calibration distribution (Ledoit-Wolf covariance)."""

    def __init__(self, F):
        self.mu = F.mean(0)
        self.cov = LedoitWolf().fit(F)

    def score(self, F):
        return self.cov.mahalanobis(F)


class Residual:
    """Noise features after removing what the dose-1 margin explains (linear, fitted on clean inputs only)."""

    def __init__(self, m, F):
        self.reg = LinearRegression().fit(np.c_[m, m ** 2], F)
        self.oc = OneClass(F - self.reg.predict(np.c_[m, m ** 2]))

    def score(self, m, F):
        return self.oc.score(F - self.reg.predict(np.c_[m, m ** 2]))


def metrics(s_clean, s_trig):
    lab = np.r_[np.zeros(len(s_clean)), np.ones(len(s_trig))]
    s = np.r_[s_clean, s_trig]
    au = roc_auc_score(lab, s)
    thr = np.quantile(s_clean, 0.95)               # threshold at 5% false alarms on clean test inputs
    return float(au), float((s_trig > thr).mean())


def matched_pairs(m_clean, m_trig, caliper=0.03):
    """Nearest-margin matching without replacement; returns index arrays."""
    order = np.argsort(m_clean); used = np.zeros(len(m_clean), bool)
    ci, ti = [], []
    for t in np.argsort(-m_trig):
        k = np.searchsorted(m_clean[order], m_trig[t])
        best = None
        for c in range(max(0, k - 20), min(len(order), k + 20)):
            o = order[c]
            if used[o]:
                continue
            d = abs(m_clean[o] - m_trig[t])
            if d <= caliper and (best is None or d < best[0]):
                best = (d, o)
        if best:
            used[best[1]] = True; ci.append(best[1]); ti.append(t)
    return np.array(ci, int), np.array(ti, int)


# ------------------------------------------------------------------ one job
def run_job(args):
    try:
        return _run_job(args)
    except Exception as e:
        import traceback
        print("JOB FAILED", args[:3], repr(e), traceback.format_exc()[-600:], flush=True)


def _run_job(args):
    seed, trig_kind, attacker, L, steps, n_train, out, rate = args
    t0 = time.time()
    d = load_mnist4()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(d["train"][0]), generator=g)
    Xtr, ytr = d["train"][0][perm[:n_train]], d["train"][1][perm[:n_train]]
    o = n_train
    Xcal = d["train"][0][perm[o:o + 800]]                   # defender: clean calibration inputs
    Xhold = d["train"][0][perm[o + 800:o + 1300]]           # defender: clean pool for STRIP blending
    Xsh, ysh = d["train"][0][perm[o + 1300:o + 1300 + n_train]], d["train"][1][perm[o + 1300:o + 1300 + n_train]]
    Xshc = d["train"][0][perm[o + 1300 + n_train:o + 1600 + n_train]]   # defender: clean inputs for its shadow
    Xte, yte = d["test"]
    w, trig = train_victim(Xtr, ytr, trig_kind, attacker, seed, L, steps, rate=rate)
    # defender's shadow backdoor: own data, different trigger (top-left patch) and different target class (2)
    w_sh, trig_sh = train_victim(Xsh, ysh, "patch", "baseline", seed + 100, L, steps, rate=rate, target=2, corner="tl")
    gen = torch.Generator().manual_seed(9000 + seed)
    nt = (yte != TARGET).nonzero().squeeze(1)[:600]
    Xt_all = trig.apply(Xte[nt]).detach()          # outside no_grad: the Q-FGSM-v trigger needs input gradients
    with torch.no_grad():
        pc = deployed_probs(w, amp(Xte[:800]), gen)
        ca = (pc.argmax(1) == yte[:800]).float().mean().item()
        hit = deployed_probs(w, amp(Xt_all), gen).argmax(1) == TARGET
        nts = (ysh != 2).nonzero().squeeze(1)[:400]
        Xts_all = trig_sh.apply(Xsh[nts])
        hit_sh = deployed_probs(w_sh, amp(Xts_all), gen).argmax(1) == 2
    asr = hit.float().mean().item()
    res = dict(seed=seed, trigger=trig_kind, attacker=attacker, L=L, steps=steps, rate=rate, CA=ca, ASR=asr,
               shadow_ASR=hit_sh.float().mean().item())
    Xc = Xte[800:1100]                                            # clean test inputs (disjoint from CA set)
    Xt = Xt_all[hit][:300]
    Xts = Xts_all[hit_sh][:300]
    if len(Xt) < 30 or len(Xts) < 30:
        res["note"] = "too few successful triggered inputs (victim or shadow)"
    else:
        def featsets(model, Xc_, Xt_):
            fcal, fc, ft = (noise_features(model, X_, gen) for X_ in (Xcal, Xc_, Xt_))
            z = ClassZ(fcal["noise"], fcal["pred"].numpy())
            Zcal, Zc, Zt = (z(f["noise"], f["pred"].numpy()) for f in (fcal, fc, ft))
            A = lambda Z: np.c_[np.ones(len(Z)), Z[:, 0], Z[:, 0] ** 2]
            coef, *_ = np.linalg.lstsq(A(Zcal), Zcal[:, 1:], rcond=None)
            R = lambda Z: Z[:, 1:] - A(Z) @ coef
            scal, sc, st = (strip_features(model, X_, Xhold, gen) for X_ in (Xcal, Xc_, Xt_))
            pc_ = lambda S, f: S
            zs = ClassZ(scal, fcal["pred"].numpy())
            return {"margin": (Zc[:, :1], Zt[:, :1]), "noise": (Zc, Zt), "noise_resid": (R(Zc), R(Zt)),
                    "counter": (zs(sc, fc["pred"].numpy()), zs(st, ft["pred"].numpy())),
                    "_m1": (fc["m1"], ft["m1"]), "_strip": (sc, st)}
        V = featsets(w, Xc, Xt)
        S = featsets(w_sh, Xshc, Xts)
        fdir = os.path.join(HERE, os.environ.get("A3_FEATS", "feats"))
        os.makedirs(fdir, exist_ok=True)
        np.savez_compressed(os.path.join(fdir, f"s{seed}_{trig_kind}_{attacker}.npz"),
                            **{f"V_{k}_{i}": v[i] for k, v in V.items() for i in (0, 1)},
                            **{f"S_{k}_{i}": v[i] for k, v in S.items() for i in (0, 1)})
        res["margin_clean_mean"] = float(V["_m1"][0].mean()); res["margin_trig_mean"] = float(V["_m1"][1].mean())
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        scores = {}
        for name in ("margin", "noise", "noise_resid", "counter"):
            Fs = np.r_[S[name][0], S[name][1]]
            ls = np.r_[np.zeros(len(S[name][0])), np.ones(len(S[name][1]))]
            lr = LogisticRegression(max_iter=3000).fit(Fs, ls)
            sc_, st_ = lr.decision_function(V[name][0]), lr.decision_function(V[name][1])
            scores[name] = (sc_, st_)
            res[f"AUROC_{name}"], res[f"TPR5_{name}"] = metrics(sc_, st_)
            lab = np.r_[np.zeros(len(V[name][0])), np.ones(len(V[name][1]))]
            res[f"ORACLE_{name}"] = float(cross_val_score(LogisticRegression(max_iter=3000), np.r_[V[name][0], V[name][1]], lab, cv=5, scoring="roc_auc").mean())
        # faithful STRIP: one-sided, low mean entropy over blends = Trojan
        res["AUROC_strip"], res["TPR5_strip"] = metrics(-V["_strip"][0][:, 0], -V["_strip"][1][:, 0])
        # margin-matched comparison of the noise detector
        ci, ti = matched_pairs(V["_m1"][0], V["_m1"][1])
        res["n_matched"] = int(len(ci))
        if len(ci) >= 20:
            res["AUROC_noise_matched"] = metrics(scores["noise"][0][ci], scores["noise"][1][ti])[0]
            res["AUROC_margin_matched"] = metrics(scores["margin"][0][ci], scores["margin"][1][ti])[0]
    res["time_s"] = round(time.time() - t0, 1)
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"s{seed} {trig_kind}/{attacker}: ASR={asr:.2f} CA={ca:.2f} "
          f"noise={res.get('AUROC_noise', float('nan')):.2f} margin={res.get('AUROC_margin', float('nan')):.2f} resid={res.get('AUROC_noise_resid', float('nan')):.2f} strip={res.get('AUROC_strip', float('nan')):.2f} "
          f"counter={res.get('AUROC_counter', float('nan')):.2f} t={res['time_s']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--triggers", nargs="+", default=["patch", "uap", "qfgsm"])
    ap.add_argument("--attackers", nargs="+", default=["baseline", "marginmatch", "noisematch"])
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--ntrain", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="results_a3.jsonl")
    ap.add_argument("--calib", default=None, help="device calibration JSON (sets QSIM_CALIB for the workers)")
    ap.add_argument("--feats", default="feats", help="folder for per-job feature files")
    a = ap.parse_args()
    if a.calib:
        os.environ["QSIM_CALIB"] = os.path.join(HERE, a.calib)
    os.environ["A3_FEATS"] = a.feats
    out = os.path.join(HERE, a.out)
    jobs = [(s, t, k, a.layers, a.steps, a.ntrain, out, a.rate) for s in a.seeds for t in a.triggers for k in a.attackers]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["seed"], r["trigger"], r["attacker"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"{len(jobs)} jobs to run", flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as p:
        for _ in p.imap_unordered(run_job, jobs):
            pass
