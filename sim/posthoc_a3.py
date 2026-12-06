"""Direction-free (two-sided) detectors computed from saved per-class standardised features (feats/*.npz).
Adds AUROC_<det>_2s and TPR5_<det>_2s to each row of results_a3.jsonl -> results_a3_full.jsonl.
Scores: margin |z|; noise / residual / countermeasure: sum of squared z (diagonal Mahalanobis to clean calibration)."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(sc, st):
    lab = np.r_[np.zeros(len(sc)), np.ones(len(st))]
    thr = np.quantile(sc, 0.95)
    return float(roc_auc_score(lab, np.r_[sc, st])), float((st > thr).mean())


out = []
for l in open(os.path.join(HERE, "results_a3.jsonl")):
    r = json.loads(l)
    f = os.path.join(HERE, "feats", f"s{r['seed']}_{r['trigger']}_{r['attacker']}.npz")
    if os.path.exists(f):
        z = np.load(f)
        for det, key in (("margin", "margin"), ("noise", "noise"), ("noise_resid", "noise_resid"), ("counter", "counter")):
            c, t = z[f"V_{key}_0"], z[f"V_{key}_1"]
            sc, st = (np.abs(c[:, 0]), np.abs(t[:, 0])) if det == "margin" else ((c ** 2).sum(1), (t ** 2).sum(1))
            r[f"AUROC_{det}_2s"], r[f"TPR5_{det}_2s"] = metrics(sc, st)
        # signed mean shift of the standardised margin of triggered inputs (negative = less confident than clean)
        r["z_margin_trig_mean"] = float(z["V_margin_1"][:, 0].mean())
        r["z_margin_shadow_trig_mean"] = float(z["S_margin_1"][:, 0].mean())
    out.append(r)
open(os.path.join(HERE, "results_a3_full.jsonl"), "w").write("\n".join(json.dumps(r) for r in out) + "\n")
print(len(out), "rows")
