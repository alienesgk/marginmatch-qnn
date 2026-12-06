"""Stronger-model check (not in the paper): same experiment as exp_a3.py, but with device noise divided by
NOISE_SCALE (P1, P2 divided; T1, T2 multiplied), i.e. a better future device. Run from sim/:
  NOISE_SCALE=3 python lownoise/exp_lownoise.py --seeds 0 1 --triggers patch --attackers baseline --out lownoise/x.jsonl
Workers are spawned and re-run this file's top level, so the override also applies inside them."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exp_a3, qsim

S = float(os.environ.get("NOISE_SCALE", "1"))
qsim.P1 /= S
qsim.P2 = 3e-3 / S          # exp_a3 sets P2=3e-3
qsim.T1 *= S
qsim.T2 *= S

if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--triggers", nargs="+", default=["patch", "uap", "qfgsm"])
    ap.add_argument("--attackers", nargs="+", default=["baseline", "marginmatch", "noisematch", "entropymatch"])
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--ntrain", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feats", default="lownoise/feats_lownoise")
    a = ap.parse_args()
    os.environ["A3_FEATS"] = a.feats
    out = os.path.join(exp_a3.HERE, a.out)
    print(f"NOISE_SCALE={S} P1={qsim.P1} P2={qsim.P2} T1={qsim.T1} T2={qsim.T2}", flush=True)
    jobs = [(s, t, k, a.layers, a.steps, a.ntrain, out, a.rate) for s in a.seeds for t in a.triggers for k in a.attackers]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["seed"], r["trigger"], r["attacker"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"{len(jobs)} jobs to run", flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as p:
        for _ in p.imap_unordered(exp_a3.run_job, jobs):
            pass
