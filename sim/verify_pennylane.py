"""Cross-check qsim against PennyLane: (a) noiseless 10-qubit class probabilities,
(b) Pauli-trajectory noise vs exact density-matrix channel on a reduced 6-qubit circuit."""
import numpy as np, torch, pennylane as qml
import qsim

# (a) noiseless, 10 qubits, L=4
torch.manual_seed(5)
L = 4
params = (torch.rand(L, 10, 3) * 6.28).double()
x = torch.randn(3, 256); x = x / x.norm(dim=1, keepdim=True)
dev = qml.device("default.qubit", wires=10)

@qml.qnode(dev)
def circ(xi, w):
    qml.AmplitudeEmbedding(xi, wires=range(8), normalize=True)
    qml.StronglyEntanglingLayers(w, wires=range(10))
    return qml.probs(wires=[8, 9])

mine = qsim.class_probs(x, params.float())
ref = np.stack([circ(x[i].numpy(), params.numpy()) for i in range(3)])
print("noiseless max |diff| =", np.abs(mine.numpy() - ref).max())

# (b) reduced 6 qubits (4 data + 2 readout), noise after each rot layer / cnot ring, vs default.mixed
n = 6
qsim.N_Q = n; qsim.DIM = 1 << n; qsim._RING.clear()
L = 2
params = (torch.rand(L, n, 3) * 0.6)
x = torch.randn(1, 16); x = x / x.norm()
dose = 3.0
pr = qsim.channel_probs("device", "after_rot") * dose
pc = qsim.channel_probs("device", "after_cnot") * dose
dm = qml.device("default.mixed", wires=n)

def chan(p):
    ks = [np.sqrt(1 - p.sum()) * np.eye(2), np.sqrt(p[0]) * qsim._X.numpy(),
          np.sqrt(p[1]) * qsim._Y.numpy(), np.sqrt(p[2]) * qsim._Z.numpy()]
    return ks

@qml.qnode(dm)
def noisy(xi, w):
    qml.AmplitudeEmbedding(xi, wires=range(4), normalize=True)
    for l in range(L):
        for k in range(n):
            qml.Rot(*w[l, k], wires=k)
        for k in range(n):
            qml.QubitChannel(chan(pr), wires=k)
        r = l % (n - 1) + 1
        for i in range(n):
            qml.CNOT(wires=[i, (i + r) % n])
        for k in range(n):
            qml.QubitChannel(chan(pc), wires=k)
    return qml.probs(wires=[4, 5])

exact = noisy(x[0].numpy(), params.numpy())
g = torch.Generator().manual_seed(1)
big = x.repeat(4000, 1)
traj = qsim.class_probs(big, params, dose, "device", g, traj=1).mean(0).numpy()
print("exact  :", np.round(exact, 4))
print("traject:", np.round(traj, 4), " max |diff| =", np.abs(exact - traj).max())
