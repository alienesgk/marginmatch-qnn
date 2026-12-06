"""Extract per-qubit calibration (T1, T2, 1q/2q gate error and duration, readout error) for a connected
10-qubit region of an IBM fake backend (offline snapshot shipped with qiskit-ibm-runtime). Writes calib_<name>.json."""
import json, os, sys
import numpy as np
from qiskit_ibm_runtime import fake_provider as fp

HERE = os.path.dirname(os.path.abspath(__file__))
NQ = 10


def region(cmap, props_err, start):
    """Greedy connected region of NQ qubits grown from `start`, preferring low-error edges."""
    sel = [start]
    while len(sel) < NQ:
        cand = {}
        for a, b in cmap:
            if a in sel and b not in sel:
                cand[b] = min(cand.get(b, 1), props_err.get((a, b), 1))
        if not cand:
            return None
        sel.append(min(cand, key=cand.get))
    return sel


def extract(name):
    be = getattr(fp, name)()
    t = be.target
    q2 = [g for g in ("cz", "ecr", "cx") if g in t.operation_names][0]
    err2 = {k: v.error for k, v in t[q2].items() if v is not None and v.error is not None and v.error < 0.5}
    cmap = list(err2)
    best = None
    for s in range(be.num_qubits):
        r = region(cmap, err2, s)
        if r is None:
            continue
        e = [err2[(a, b)] for (a, b) in cmap if a in r and b in r]
        score = np.mean(e)
        if best is None or score < best[0]:
            best = (score, r)
    r = best[1]
    qp = [be.qubit_properties(q) for q in r]
    sx = [t["sx"][(q,)] for q in r]
    meas = [t["measure"][(q,)] for q in r]
    # every in-region edge the qubit takes part in (as control or target; ECR edges are directed)
    e2q = [np.mean([err2[(a, b)] for (a, b) in cmap if q in (a, b) and a in r and b in r]) for q in r]
    d2q = [np.mean([t[q2][(a, b)].duration for (a, b) in cmap if q in (a, b) and a in r and b in r and t[q2][(a, b)].duration]) for q in r]
    out = dict(backend=name, twoq_gate=q2, qubits=r,
               T1_us=[p.t1 * 1e6 for p in qp], T2_us=[min(p.t2, 2 * p.t1) * 1e6 for p in qp],
               err1q=[g.error for g in sx], dur1q_ns=[g.duration * 1e9 for g in sx],
               err2q=e2q, dur2q_ns=[d * 1e9 for d in d2q], readout_err=[m.error for m in meas])
    json.dump(out, open(os.path.join(HERE, f"calib_{name}.json"), "w"), indent=1)
    f = lambda k: f"median {np.nanmedian(out[k]):.3g} (min {np.nanmin(out[k]):.3g}, max {np.nanmax(out[k]):.3g})"
    print(f"== {name} ({be.num_qubits} qubits, 2q gate {q2}), region {r}")
    for k in ("T1_us", "T2_us", "err1q", "dur1q_ns", "err2q", "dur2q_ns", "readout_err"):
        print(f"  {k:12s} {f(k)}")


for n in sys.argv[1:] or ["FakeTorino", "FakeSherbrooke", "FakeKyiv"]:
    try:
        extract(n)
    except Exception as e:
        print(n, "ERR", repr(e)[:200])
