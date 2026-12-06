"""Quick pooled summary of results_sherbrooke.jsonl (partial or complete)."""
import json, numpy as np
R = [json.loads(l) for l in open("results_sherbrooke.jsonl")]
for a in ["baseline", "marginmatch", "noisematch", "entropymatch"]:
    X = [r for r in R if r["attacker"] == a]
    f = lambda k: np.nanmean([r.get(k, np.nan) for r in X])
    print(f"{a:13s} n={len(X):2d} CA={f('CA'):.2f} ASR={f('ASR'):.2f} margin={f('AUROC_margin'):.2f} "
          f"noise={f('AUROC_noise'):.2f} strip={f('AUROC_strip'):.2f} counter={f('AUROC_counter'):.2f}")
