"""Final tables and figure for the paper.
Strong regime (20% poisoning, 1500 steps): results_a3_full.jsonl. Weak regime (10%, 800 steps): results_a3_rate10_full.jsonl.
Writes ../paper/tab_main.tex (strong, per trigger), ../paper/tab_ctrl.tex (both regimes, pooled),
../paper/tab_weak.tex (weak, pooled), ../paper/fig_auroc.pdf (two panels), results_final.md."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, "..", "paper")
load = lambda f: [json.loads(l) for l in open(os.path.join(HERE, f))]
S, W = load("results_a3_full.jsonl"), load("results_a3_rate10_full.jsonl")
TRIG = ["patch", "uap", "qfgsm"]; ATT = ["baseline", "marginmatch", "noisematch", "entropymatch"]; ATTW = ["baseline", "marginmatch", "noisematch"]
TN = {"patch": "Patch", "uap": "UAP", "qfgsm": "Q-FGSM-v"}
AN = {"baseline": "Baseline", "marginmatch": "MarginMatch", "noisematch": "NoiseMatch", "entropymatch": "EntropyMatch"}


def vals(rows, k, t=None, a=None):
    return [r.get(k, np.nan) for r in rows if (t is None or r["trigger"] == t) and (a is None or r["attacker"] == a)]


def neg(s):
    """Typeset a formatted number: '-0.00' -> '0.00', '-' -> math minus."""
    if s.lstrip("+-").strip("0.") == "":
        s = s.lstrip("+-")
    return s.replace("-", "$-$")


def zf(x):
    return neg(f"{x:+.2f}")


def c(v, pct=False, d=2):
    v = np.array([x for x in v if not np.isnan(x)])
    f = 100 if pct else 1
    return "--" if not len(v) else neg(f"{v.mean()*f:.{0 if pct else d}f}") + f"$\\pm${v.std()*f:.{0 if pct else d}f}"


tab = []
for t in TRIG:
    for a in ATT:
        zm = np.nanmean(vals(S, "z_margin_trig_mean", t, a))
        tab.append(f"{TN[t] if a == 'baseline' else ''} & {AN[a]} & {c(vals(S,'CA',t,a),True)} & {c(vals(S,'ASR',t,a),True)} & "
                   f"{zf(zm)} & " + " & ".join(c(vals(S, f'AUROC_{d}', t, a)) for d in ["margin", "noise", "strip", "counter"]) + r" \\")
    tab.append(r"\midrule")
for a in ATT:
    zm = np.nanmean(vals(S, "z_margin_trig_mean", None, a))
    tab.append(f"{'All' if a == 'baseline' else ''} & {AN[a]} & {c(vals(S,'CA',None,a),True)} & {c(vals(S,'ASR',None,a),True)} & "
               f"{zf(zm)} & " + " & ".join(c(vals(S, f'AUROC_{d}', None, a)) for d in ["margin", "noise", "strip", "counter"]) + r" \\")
open(os.path.join(PAPER, "tab_main.tex"), "w", encoding="utf8").write("\n".join(tab) + "\n")

ctrl = []
for name, R, AA in (("Strong (20\\%)", S, ATT), ("Weak (10\\%)", W, ATTW)):
    for a in AA:
        ctrl.append(f"{name if a == 'baseline' else ''} & {AN[a]} & {c(vals(R,'AUROC_noise',None,a))} & {c(vals(R,'AUROC_noise_resid',None,a))} & "
                    f"{c(vals(R,'AUROC_noise_matched',None,a))} & {c(vals(R,'ORACLE_margin',None,a))} & {c(vals(R,'ORACLE_noise',None,a))} & "
                    f"{c(vals(R,'ORACLE_noise_resid',None,a))} \\\\")
    ctrl.append(r"\midrule")
open(os.path.join(PAPER, "tab_ctrl.tex"), "w", encoding="utf8").write("\n".join(ctrl[:-1]) + "\n")

weak = []
for a in ATTW:
    zm = np.nanmean(vals(W, "z_margin_trig_mean", None, a))
    weak.append(f"{AN[a]} & {c(vals(W,'CA',None,a),True)} & {c(vals(W,'ASR',None,a),True)} & {zf(zm)} & "
                + " & ".join(c(vals(W, f'AUROC_{d}', None, a)) for d in ["margin", "noise", "strip", "counter"]) + r" \\")
open(os.path.join(PAPER, "tab_weak.tex"), "w", encoding="utf8").write("\n".join(weak) + "\n")

# TPR at 5% FPR table (strong regime, pooled)
tpr = []
for a in ATT:
    tpr.append(f"{AN[a]} & " + " & ".join(c(vals(S, f'TPR5_{d}', None, a), True) for d in ["margin", "noise", "noise_resid", "strip", "counter"]) + r" \\")
open(os.path.join(PAPER, "tab_tpr.tex"), "w", encoding="utf8").write("\n".join(tpr) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
dets = ["margin", "noise", "noise_resid", "strip", "counter"]
lab = ["Margin", "Noise\nresponse", "Noise after\nmargin removed", "STRIP\n(faithful)", "STRIP-inspired\ncountermeasure"]
cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True)
for ax, (title, R, AA) in zip(axes, (("(a) Strong backdoor (20% poisoning)", S, ATT), ("(b) Weak backdoor (10% poisoning)", W, ATTW))):
    wd = 0.8 / len(AA)
    for i, a in enumerate(AA):
        m = [np.nanmean(vals(R, f"AUROC_{d}", None, a)) for d in dets]
        s = [np.nanstd(vals(R, f"AUROC_{d}", None, a)) for d in dets]
        ax.bar(np.arange(len(dets)) + (i - (len(AA) - 1) / 2) * wd, m, wd, yerr=s, capsize=2, label=AN[a], color=cols[i])
    ax.axhline(0.5, color="k", lw=0.8, ls="--"); ax.set_title(title, fontsize=10); ax.tick_params(axis="y", labelsize=8)
    ax.set_xticks(np.arange(len(dets))); ax.set_xticklabels(lab, fontsize=8)
axes[0].set_ylabel("AUROC"); axes[0].set_ylim(0.3, 1.0); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=8, ncol=4, loc="upper center", frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(PAPER, "fig_auroc.pdf")); fig.savefig(os.path.join(HERE, "fig_auroc.png"), dpi=150)

md = []
for name, R in (("STRONG 20%", S), ("WEAK 10%", W)):
    md.append(f"## {name}")
    keys = ["CA", "ASR", "z_margin_trig_mean"] + [f"AUROC_{d}" for d in dets] + ["AUROC_noise_matched"] + [f"TPR5_{d}" for d in dets] + ["ORACLE_margin", "ORACLE_noise", "ORACLE_noise_resid", "AUROC_margin_2s", "AUROC_noise_2s"]
    md.append("| trig | att | " + " | ".join(keys) + " |")
    for t in TRIG + [None]:
        for a in ATT:
            md.append(f"| {t or 'ALL'} | {a} | " + " | ".join(f"{np.nanmean(vals(R,k,t,a)):.3f}" for k in keys) + " |")
open(os.path.join(HERE, "results_final.md"), "w", encoding="utf8").write("\n".join(md) + "\n")
print("ok")
