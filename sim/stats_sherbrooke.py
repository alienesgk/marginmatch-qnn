"""Device-calibrated robustness check (IBM Sherbrooke calibration, strong regime, seeds 0-9).
(1) pooled means; (2) each adaptive attacker vs baseline within Sherbrooke (30 pairs, Wilcoxon);
(3) Sherbrooke vs the uniform noise model on the same (seed, trigger, attacker) (Wilcoxon).
Writes ../paper/tab_device.tex and stats_sherbrooke.md."""
import json, os
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, "..", "paper")
load = lambda f: [json.loads(l) for l in open(os.path.join(HERE, f))]
D = load("results_sherbrooke.jsonl")
SEEDS = sorted({r["seed"] for r in D})
U = [r for r in load("results_a3_full.jsonl") if r["seed"] in SEEDS]   # uniform model, same seeds
ATT = ["baseline", "marginmatch", "noisematch", "entropymatch"]
AN = {"baseline": "Baseline", "marginmatch": "MarginMatch", "noisematch": "NoiseMatch", "entropymatch": "EntropyMatch"}
M = [("CA", "CA"), ("ASR", "ASR"), ("AUROC_margin", "Margin"), ("AUROC_noise", "Noise"), ("AUROC_noise_resid", "Resid"),
     ("AUROC_strip", "STRIP"), ("AUROC_counter", "Counterm."), ("TPR5_margin", "TPR margin"), ("TPR5_strip", "TPR STRIP")]
key = lambda r: (r["seed"], r["trigger"], r["attacker"])
dD, dU = {key(r): r for r in D}, {key(r): r for r in U}
print("runs:", len(D), "failed notes:", sum("note" in r for r in D))
md = ["## Pooled means (Sherbrooke | uniform, same seeds)", "| attacker | " + " | ".join(n for _, n in M) + " |"]
for a in ATT:
    cells = []
    for k, _ in M:
        s = np.nanmean([r.get(k, np.nan) for r in D if r["attacker"] == a])
        u = np.nanmean([r.get(k, np.nan) for r in U if r["attacker"] == a])
        cells.append(f"{s:.2f} / {u:.2f}")
    md.append(f"| {a} | " + " | ".join(cells) + " |")


def ptest(d):
    d = np.array([x for x in d if not np.isnan(x)])
    return d.mean(), (wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan), len(d)


md += ["", "## Adaptive vs baseline within Sherbrooke (paired by seed, trigger)", "| attacker | metric | delta | p | n |"]
within = {}
for a in ATT[1:]:
    for k, n in M:
        ks = [x for x in dD if x[2] == a and (x[0], x[1], "baseline") in dD]
        m, p, nn = ptest([dD[x].get(k, np.nan) - dD[(x[0], x[1], "baseline")].get(k, np.nan) for x in ks])
        within[(a, k)] = (m, p)
        md.append(f"| {a} | {n} | {m:+.3f} | {p:.3f} | {nn} |")
md += ["", "## Sherbrooke minus uniform, same (seed, trigger, attacker)", "| attacker | metric | delta | p | n |"]
for a in ATT:
    for k, n in M:
        ks = [x for x in dD if x[2] == a and x in dU]
        m, p, nn = ptest([dD[x].get(k, np.nan) - dU[x].get(k, np.nan) for x in ks])
        md.append(f"| {a} | {n} | {m:+.3f} | {p:.3f} | {nn} |")
open(os.path.join(HERE, "stats_sherbrooke.md"), "w", encoding="utf8").write("\n".join(md) + "\n")
print("\n".join(md))

# LaTeX table: pooled Sherbrooke means (+- std) with the within-Sherbrooke p-value for each adaptive attacker
neg = lambda s: s.replace("-", "$-$")
rows = []
for a in ATT:
    X = [r for r in D if r["attacker"] == a]
    cells = []
    for k, _ in M[:7]:
        v = np.array([r.get(k, np.nan) for r in X]); v = v[~np.isnan(v)]
        pct = k in ("CA", "ASR")
        s = f"{v.mean()*100:.0f}$\\pm${v.std()*100:.0f}" if pct else f"{v.mean():.2f}$\\pm${v.std():.2f}"
        if a != "baseline" and within[(a, k)][1] < 0.05:
            s += "$^{*}$"
        cells.append(s)
    rows.append(f"{AN[a]} & " + " & ".join(cells) + r" \\")
open(os.path.join(PAPER, "tab_device.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
