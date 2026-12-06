"""Paired significance tests (strong regime): each adaptive attacker vs the baseline, paired by (seed, trigger),
30 pairs per comparison (10 seeds x 3 triggers). Two-sided Wilcoxon signed-rank test. Writes ../paper/tab_stats.tex and stats_a3.md."""
import json, os
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, "..", "paper")
R = [json.loads(l) for l in open(os.path.join(HERE, "results_a3_full.jsonl"))]
key = lambda r: (r["seed"], r["trigger"])
by = {}
for r in R:
    by.setdefault(r["attacker"], {})[key(r)] = r
METRICS = [("CA", "CA"), ("ASR", "ASR"), ("AUROC_margin", "Margin"), ("AUROC_noise", "Noise resp."),
           ("AUROC_noise_resid", "Residual"), ("AUROC_strip", "STRIP"), ("AUROC_counter", "Counterm.")]
ATT = [a for a in ("marginmatch", "noisematch", "entropymatch") if a in by]
AN = {"marginmatch": "MarginMatch", "noisematch": "NoiseMatch", "entropymatch": "EntropyMatch"}
rows, md = [], ["| metric | " + " | ".join(f"{a} delta | p" for a in ATT) + " |"]
for k, name in METRICS:
    cells, mcells = [], []
    for a in ATT:
        ks = sorted(set(by["baseline"]) & set(by[a]))
        d = np.array([by[a][x].get(k, np.nan) - by["baseline"][x].get(k, np.nan) for x in ks])
        d = d[~np.isnan(d)]
        p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        scale = 100 if k in ("CA", "ASR") else 1
        fmt = f"{d.mean()*scale:+.0f}" if scale == 100 else f"{d.mean():+.2f}"
        fmt = fmt.replace("-", "$-$")
        star = "$^{*}$" if p < 0.05 else ""
        cells.append(f"{fmt}{star} & " + ("$<$0.001" if p < 0.001 else f"{p:.3f}"))
        mcells.append(f"{fmt.replace('$-$', '-')} | {p:.3f}")
    rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    md.append(f"| {name} | " + " | ".join(mcells) + " |")
open(os.path.join(PAPER, "tab_stats.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
open(os.path.join(HERE, "stats_a3.md"), "w", encoding="utf8").write("\n".join(md) + "\n")
print("\n".join(md))
