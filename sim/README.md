# A3 experiments (MarginMatch)

- `qsim.py`: batched PyTorch statevector simulator with Pauli-trajectory noise (8 data + 2 readout qubits). Checked against PennyLane by `verify_pennylane.py`. In A3 `qsim.P2` is set to 3e-3 by `exp_a3.py`.
- `exp_a3.py`: one job = (seed, trigger, attacker). It trains the victim and the defender's shadow model (top-left patch, target 2), then evaluates CA/ASR under device noise (dose 1, 1024 shots) and the detectors (margin, noise response, residual, faithful STRIP, STRIP-inspired countermeasure; oracle CV; margin-matched pairs). It also saves the per-class standardised features to `feats/`.
  `python exp_a3.py --seeds 0 1 2 3 4 --workers 5 --out results_a3.jsonl` (45 jobs, about 85 min with 5 workers; it skips finished jobs).
- `posthoc_a3.py`: direction-free detectors from `feats/` -> `results_a3_full.jsonl`.
- `aggregate_a3.py`: tables `../paper/tab_main.tex`, `../paper/tab_ctrl.tex`, figure `../paper/fig_auroc.pdf`, summary `results_a3.md`.
- `diag*.py`, `tune600.*`, `smoke*.jsonl`, `results_a3_partial_v1.jsonl`: tuning runs before the final design (6 layers, p2 = 3e-3, shadow-trained per-class detectors, self-referenced MarginMatch); not used in the paper.

The data are read from `../../BLG472E_sim/data` (MNIST idx files).

## Final runs used in the paper
- Strong-backdoor regime (main): `python exp_a3.py --seeds 0 1 2 3 4 --steps 1500 --rate 0.2 --out results_a3.jsonl` -> `posthoc_a3.py` -> `results_a3_full.jsonl`, features in `feats/`.
- Weak-backdoor regime: 800 steps, 10% poisoning -> `results_a3_rate10.jsonl`, `results_a3_rate10_full.jsonl`, `feats_rate10/`.
- `aggregate_final.py` builds all paper tables (`tab_main`, `tab_tpr`, `tab_ctrl`, `tab_weak`), `fig_auroc.pdf` (two panels) and `results_final.md`.
- `diag4.py` / `tune2.jsonl`: the tuning sweep (layers, steps, gate error, patch size, learning rate, poisoning rate) that chose the strong regime.

Note: the weak-regime files (results_a3_rate10*, feats_rate10/) were produced by an earlier revision of exp_a3.py with the same detectors and attackers but fixed defaults (800 steps, 10% poisoning for victim and shadow) before the --rate/--steps options were added; the logic of training and evaluation is otherwise unchanged.

## Extensions (paper version)
- EntropyMatch attacker (STRIP-aware): `python exp_a3.py --seeds 0 1 2 3 4 --attackers entropymatch --out results_a3.jsonl`.
- Seeds 5-9 for all four attackers: `python exp_a3.py --seeds 5 6 7 8 9 --attackers baseline marginmatch noisematch entropymatch --out results_a3.jsonl` (strong regime: 120 runs in total).
- `stats_a3.py`: paired Wilcoxon tests (30 pairs per attacker) -> `../paper/tab_stats.tex`, `stats_a3.md`.

## Device-calibrated check (IBM Sherbrooke calibration, Section 4.10)
    pip install qiskit qiskit-ibm-runtime            # offline fake backends, no account needed
    python calib_extract.py FakeSherbrooke           # writes calib_FakeSherbrooke.json (10-qubit region)
    python exp_a3.py --seeds 0 1 2 3 4 5 6 7 8 9 --attackers baseline marginmatch noisematch entropymatch \
        --calib calib_FakeSherbrooke.json --feats feats_sherbrooke --out results_sherbrooke.jsonl
    python stats_sherbrooke.py                       # ../paper/tab_device.tex, stats_sherbrooke.md
qsim.py reads the calibration from the QSIM_CALIB environment variable (per-qubit T1/T2, gate errors and
durations, readout error on the two readout wires); routing of non-adjacent CNOTs is not modelled.

## Lower-noise check (limitations paragraph, Section 4)
Same experiment with all device noise divided by 3 (p1, p2 divided; T1, T2 multiplied), seeds 0-4:

    NOISE_SCALE=3 python lownoise/exp_lownoise.py --out lownoise/main_lown3.jsonl --workers 12

Results in `lownoise/main_lown3.jsonl` (60 runs). `lownoise/pilot_*.jsonl`: pilots with deeper circuits (8-12 layers) and longer training at the original noise, which lowered clean accuracy, and with noise divided by 3 and 10.
