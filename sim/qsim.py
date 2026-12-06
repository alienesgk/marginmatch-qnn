"""Batched torch statevector simulator (8 data + 2 readout qubits) with Pauli-trajectory noise.

Conventions follow PennyLane: wire 0 = most significant bit, StronglyEntanglingLayers with
Rot(phi,theta,omega)=RZ(omega)RY(theta)RZ(phi) and CNOT ranges r=(l mod (n-1))+1.
`verify_pennylane.py` checks this against PennyLane default.qubit / default.mixed.

Noise model (per layer, per qubit), strength multiplied by dose `s` (== unitary gate folding factor
in a Pauli-error model, where folding G G^dag G multiplies the error by 3 for odd integer folds):
  'device': depolarising (p1 after 1q layer, 2*p2 after the CNOT ring) + Pauli-twirled thermal relaxation
            (T1=100us, T2=80us, t_1q=35ns, t_2q=300ns)
  'depol' : depolarising only, with the same total Pauli-error probability per qubit and layer
"""
import json
import math
import os
import numpy as np
import torch

N_Q = 10
N_DATA = 8
DIM = 1 << N_Q
T1, T2 = 100e-6, 80e-6
T_1Q, T_2Q = 35e-9, 300e-9
P1, P2 = 3e-4, 7e-3

_I = torch.eye(2, dtype=torch.complex64)
_X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
_Y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
_Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)
PAULI = torch.stack([_I, _X, _Y, _Z])  # [4,2,2]


def thermal_pauli(t, t1=None, t2=None):
    """Pauli-twirled thermal relaxation: (px, py, pz) for duration t."""
    t1, t2 = t1 or T1, t2 or T2
    a = (1 - math.exp(-t / t1)) / 4
    b = (1 - math.exp(-t / t2)) / 2 - a
    return a, a, max(b, 0.0)


# Optional device calibration (per-qubit T1/T2, gate errors and durations, readout error), e.g. from an IBM
# fake backend via calib_extract.py. Set the environment variable QSIM_CALIB to the JSON path to enable it.
# Mapping: wire k <- k-th qubit of the calibrated region. A general rotation Rot = 2 sx pulses (error 2*err1q,
# time 2*dur1q); in the CNOT ring every qubit takes part in two two-qubit gates (2*err2q, 2*dur2q), as in the
# uniform model. Routing (SWAPs for non-adjacent CNOTs) is not modelled. Readout error is a symmetric bit flip on
# the two readout wires; it is not amplified by folding.
CALIB = None
if os.environ.get("QSIM_CALIB"):
    CALIB = json.load(open(os.environ["QSIM_CALIB"]))


def channel_probs(kind, layer_part):
    """Return [px,py,pz] base probabilities for 'after_rot' or 'after_cnot' at dose 1
    ([N_Q,3] per-qubit array when a device calibration is loaded)."""
    if CALIB is not None and kind == "device":
        rows = []
        for k in range(N_Q):
            t1, t2 = CALIB["T1_us"][k] * 1e-6, CALIB["T2_us"][k] * 1e-6
            if layer_part == "after_rot":
                pd, t = 2 * CALIB["err1q"][k], 2 * CALIB["dur1q_ns"][k] * 1e-9
            else:
                pd, t = 2 * CALIB["err2q"][k], 2 * CALIB["dur2q_ns"][k] * 1e-9
            tx, ty, tz = thermal_pauli(t, t1, t2)
            rows.append([pd / 3 + tx, pd / 3 + ty, pd / 3 + tz])
        return np.array(rows)
    if layer_part == "after_rot":
        pd, t = P1, T_1Q
    else:
        pd, t = 2 * P2, 2 * T_2Q
    tx, ty, tz = thermal_pauli(t)
    if kind == "device":
        return np.array([pd / 3 + tx, pd / 3 + ty, pd / 3 + tz])
    tot = pd + tx + ty + tz
    return np.array([tot / 3] * 3)


def _cnot_perm(c, t):
    idx = np.arange(DIM)
    cbit = (idx >> (N_Q - 1 - c)) & 1
    return np.where(cbit == 1, idx ^ (1 << (N_Q - 1 - t)), idx)


_RING = {}


def ring_perm(r):
    """Composed permutation of CNOT(i,(i+r)%n) for i=0..n-1 applied in order: new[j]=old[perm[j]]."""
    if r not in _RING:
        state = np.arange(DIM)
        for i in range(N_Q):
            state = state[_cnot_perm(i, (i + r) % N_Q)]
        _RING[r] = torch.from_numpy(state).long()
    return _RING[r]


def rot_mats(params):
    """params [L,n,3] -> [L,n,2,2] complex Rot(phi,theta,omega)=RZ(omega)RY(theta)RZ(phi)."""
    phi, th, om = params[..., 0], params[..., 1], params[..., 2]
    c, s = torch.cos(th / 2), torch.sin(th / 2)
    e = lambda x: torch.exp(1j * x)
    u00 = e(-(phi + om) / 2) * c
    u01 = -e((phi - om) / 2) * s
    u10 = e(-(phi - om) / 2) * s
    u11 = e((phi + om) / 2) * c
    return torch.stack([torch.stack([u00, u01], -1), torch.stack([u10, u11], -1)], -2).to(torch.complex64)


def apply1(state, U, k):
    """Apply 2x2 (or batched [B,2,2]) gate on qubit k. state [B,DIM]."""
    B = state.shape[0]
    a, c = 1 << k, 1 << (N_Q - 1 - k)
    st = state.reshape(B, a, 2, c)
    if U.dim() == 2:
        out = torch.einsum("ij,bajc->baic", U, st)
    else:
        out = torch.einsum("bij,bajc->baic", U, st)
    return out.reshape(B, DIM)


def apply_noise(state, probs, gen):
    """probs: tensor [3] or per-qubit [N_Q,3] (px,py,pz) already scaled. Independent Pauli error on every qubit."""
    B = state.shape[0]
    if probs.dim() == 1:
        probs = probs.expand(N_Q, 3)
    p0 = (1 - probs.sum(1, keepdim=True)).clamp(min=0.0)
    full = torch.cat([p0, probs], 1)                                    # [N_Q,4]
    idx = torch.multinomial(full.repeat(B, 1), 1, generator=gen).reshape(B, N_Q)
    for k in range(N_Q):
        sel = idx[:, k]
        if not bool((sel != 0).any()):
            continue
        state = apply1(state, PAULI[sel], k)
    return state


def forward_state(x, params, dose=0.0, kind="device", gen=None):
    """x [B,256] real, L2-normalised amplitudes. Returns final state [B,DIM]. Noise via Pauli trajectories."""
    B = x.shape[0]
    L = params.shape[0]
    state = torch.zeros(B, DIM // 4, 4, dtype=torch.complex64)
    state[:, :, 0] = x.to(torch.complex64)
    state = state.reshape(B, DIM)
    U = rot_mats(params)
    noisy = dose > 0
    if noisy:
        pr = torch.tensor(channel_probs(kind, "after_rot") * dose, dtype=torch.float32).clamp(max=0.24)
        pc = torch.tensor(channel_probs(kind, "after_cnot") * dose, dtype=torch.float32).clamp(max=0.24)
    for l in range(L):
        for k in range(N_Q):
            state = apply1(state, U[l, k], k)
        if noisy:
            state = apply_noise(state, pr, gen)
        state = state[:, ring_perm(l % (N_Q - 1) + 1)]
        if noisy:
            state = apply_noise(state, pc, gen)
    return state


def class_probs(x, params, dose=0.0, kind="device", gen=None, traj=1):
    """Class probabilities from readout qubits 8,9 -> [B,4]; averages `traj` noise trajectories."""
    acc = 0
    n = traj if dose > 0 else 1
    for _ in range(n):
        st = forward_state(x, params, dose, kind, gen)
        acc = acc + (st.real ** 2 + st.imag ** 2).reshape(x.shape[0], DIM // 4, 4).sum(1)
    p = acc / n
    if CALIB is not None and dose > 0 and kind == "device":
        p = p @ readout_matrix().T
    return p


_RO = None


def readout_matrix():
    """4x4 confusion matrix of the two readout wires (8 = most significant bit, 9): M8 (x) M9."""
    global _RO
    if _RO is None:
        e8, e9 = CALIB["readout_err"][N_DATA], CALIB["readout_err"][N_DATA + 1]
        m = lambda e: torch.tensor([[1 - e, e], [e, 1 - e]], dtype=torch.float32)
        _RO = torch.kron(m(e8), m(e9))
    return _RO


def init_params(L, gen):
    return (torch.rand(L, N_Q, 3, generator=gen) * 2 * math.pi).requires_grad_(True)
