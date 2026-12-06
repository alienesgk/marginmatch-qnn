"""Count how many of the circuit's CNOTs act on coupled qubits of the calibrated Sherbrooke region (wire k -> region[k])."""
import json, os
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
HERE = os.path.dirname(os.path.abspath(__file__))
c = json.load(open(os.path.join(HERE, "calib_FakeSherbrooke.json")))
reg = c["qubits"]
edges = {frozenset(e) for e in FakeSherbrooke().coupling_map.get_edges()}
inreg = {e for e in edges if e <= set(reg)}
L, N = 6, 10
cn = [(i, (i + (l % (N - 1) + 1)) % N) for l in range(L) for i in range(N)]
native = sum(frozenset((reg[a], reg[b])) in inreg for a, b in cn)
print("in-region edges:", len(inreg), "CNOTs:", len(cn), "native in wire order:", native)
