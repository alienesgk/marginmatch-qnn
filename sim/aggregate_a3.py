"""Aggregate results_a3.jsonl -> results_a3.md, ../paper/tab_main.tex, ../paper/tab_ctrl.tex, ../paper/fig_auroc.pdf"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "paper")
rows = [json.loads(l) for l in open(os.path.join(HERE, "results_a3_full.jsonl"))]
TRIG = ["patch", "uap", "qfgsm"]; ATT = ["baseline", "marginmatch", "noisematch"]
TN = {"patch": "Patch", "uap": "UAP", "qfgsm": "Q-FGSM-v"}
AN = {"baseline": "Baseline", "marginmatch": "MarginMatch", "noisematch": "NoiseMatch"}
DET = ["margin", "noise", "noise_resid", "strip", "counter"]


def cell(v, pct=False):
    v = [x for x in v if x is not None and not np.isnan(x)]
    if not v:
        return "--"
    f = 100 if pct else 1
    return f"{np.mean(v)*f:.{0 if pct else 2}f}$\\pm${np.std(v)*f:.{0 if pct else 2}f}"


def get(t, a, k):
    return [r.get(k, np.nan) for r in rows if r["trigger"] == t and r["attacker"] == a]


md = ["| trigger | attacker | n | CA | ASR | margin c/t | " + " | ".join(f"AUROC {d}" for d in DET) + " | TPR5 noise | TPR5 counter | noise matched | margin matched |",
      "|" + "---|" * (6 + len(DET) + 4)]
tab = []
for t in TRIG:
    for a in ATT:
        sel = [r for r in rows if r["trigger"] == t and r["attacker"] == a]
        if not sel:
            continue
        md.append(f"| {t} | {a} | {len(sel)} | {cell(get(t,a,'CA'))} | {cell(get(t,a,'ASR'))} | "
                  f"{np.nanmean(get(t,a,'margin_clean_mean')):.3f}/{np.nanmean(get(t,a,'margin_trig_mean')):.3f} | "
                  + " | ".join(cell(get(t, a, f"AUROC_{d}")) for d in DET) + " | "
                  + f"{cell(get(t,a,'TPR5_noise'))} | {cell(get(t,a,'TPR5_counter'))} | "
                  f"{cell(get(t,a,'AUROC_noise_matched'))} | {cell(get(t,a,'AUROC_margin_matched'))} |")
        zm = get(t, a, "z_margin_trig_mean")
        tab.append(f"{TN[t] if a=='baseline' else ''} & {AN[a]} & {cell(get(t,a,'CA'),True)} & {cell(get(t,a,'ASR'),True)} & "
                   f"{np.mean(zm):+.2f} & "
                   + " & ".join(cell(get(t, a, f"AUROC_{d}")) for d in ["margin", "noise", "strip", "counter"]) + r" \\")
    tab.append(r"\midrule")
tab = tab[:-1]
open(os.path.join(HERE, "results_a3.md"), "w", encoding="utf8").write("\n".join(md) + "\n")
open(os.path.join(PAPER, "tab_main.tex"), "w", encoding="utf8").write("\n".join(tab) + "\n")

# confidence-control table (pooled over triggers)
ctrl = []
for a in ATT:
    sel = [r for r in rows if r["attacker"] == a]
    g = lambda k: [r.get(k, np.nan) for r in sel]
    ctrl.append(f"{AN[a]} & {cell(g('AUROC_noise'))} & {cell(g('AUROC_noise_resid'))} & {cell(g('AUROC_noise_matched'))} & "
                f"{cell(g('ORACLE_margin'))} & {cell(g('ORACLE_noise'))} & {cell(g('ORACLE_noise_resid'))} \\\\")
open(os.path.join(PAPER, "tab_ctrl.tex"), "w", encoding="utf8").write("\n".join(ctrl) + "\n")

# figure: AUROC per detector per attacker, pooled over triggers and seeds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
dets = ["margin", "noise", "noise_resid", "strip", "counter"]
lab = ["Margin", "Noise\nresponse", "Noise after\nmargin removed", "STRIP\n(faithful)", "STRIP-inspired\ncountermeasure"]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
wdt = 0.26
cols = ["#4C72B0", "#DD8452", "#55A868"]
for i, a in enumerate(ATT):
    m = [np.nanmean([r.get(f"AUROC_{d}", np.nan) for r in rows if r["attacker"] == a]) for d in dets]
    s = [np.nanstd([r.get(f"AUROC_{d}", np.nan) for r in rows if r["attacker"] == a]) for d in dets]
    ax.bar(np.arange(len(dets)) + (i - 1) * wdt, m, wdt, yerr=s, capsize=2, label=AN[a], color=cols[i])
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_xticks(np.arange(len(dets))); ax.set_xticklabels(lab, fontsize=8)
ax.set_ylabel("AUROC"); ax.set_ylim(0.3, 0.9); ax.legend(fontsize=8, ncol=3, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(PAPER, "fig_auroc.pdf")); fig.savefig(os.path.join(HERE, "fig_auroc.png"), dpi=150)
print("\n".join(md))
