# MarginMatch: Evading Confidence- and Noise-Based Backdoor Detection in QNNs under NISQ Noise

Code, results and LaTeX source for the BLG472E (Computer Security, ITU, Fall 2026) term paper by
Ali Enes Gök and Ahmet Hakan Gökşenli (Group 14).

## Layout
- `sim/` – PyTorch statevector simulator with Pauli-trajectory noise (`qsim.py`), the experiment driver
  (`exp_a3.py`), post-hoc detectors, statistics and table/figure builders. See `sim/README.md` for the exact
  commands behind every table of the paper.
- `sim/results_*.jsonl` – one JSON line per (seed, trigger, attacker) run; `stats_*.md` – paired Wilcoxon tests.
- `sim/lownoise/` – lower-noise check (device noise divided by 3, `NOISE_SCALE=3 python lownoise/exp_lownoise.py ...`),
  results in `main_lown3.jsonl`; depth/training pilots in `pilot_*.jsonl`.
- `paper/` – LaTeX source (elsarticle) and the compiled `main.pdf`.

## Requirements
Python 3.10+, `torch`, `numpy`, `scipy`; `pennylane` only for `verify_pennylane.py`; `qiskit` and
`qiskit-ibm-runtime` only to re-extract the device calibration (`calib_extract.py`).
MNIST (idx files) is not included; `exp_a3.py` reads it from `../../BLG472E_sim/data` – edit the path there
to point at your copy. All experiments run on CPU.
