<div align="center">

# csci739-qfl-privacy

*When do variational quantum circuits keep a federated client's training data private?*

[![CI](https://github.com/ajbarea/csci739-qfl-privacy/actions/workflows/ci.yml/badge.svg)](https://github.com/ajbarea/csci739-qfl-privacy/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

In federated learning, clients share gradients instead of data, and on classical networks those
gradients can be inverted to rebuild the training inputs. For variational quantum circuits the
literature disagrees: [Kumar et al. (2023)](https://arxiv.org/abs/2309.13002) argue expressive
encodings make inversion intractable, while
[Papadopoulos et al. (2025)](https://arxiv.org/abs/2504.12806) reconstruct inputs from
overparameterized circuits. This project maps where each claim holds, across encoding depth,
trainable layers, batch size, training, and simulated IBM Heron device noise.

Final project for CSCI-739 Quantum Machine Learning, RIT, Fall 2026.

## Results so far

Gradient-matching attacks on 4- and 8-qubit re-uploading circuits (an attacker who knows the
circuit and its parameters; one sample and a known label unless stated; 20 seeds per setting; raw
rows in
[`results/`](results), write-up in [`report/report.tex`](report/report.tex)):

- Every circuit with one encoding layer and two or more trainable layers gave up its input on 20 of
  20 seeds.
- At a fixed parameter count, encoding repetitions leave more attacks stuck. At 8 qubits and 120
  effective parameters, 20, 18, 8 and 2 of 20 seeds were recovered for 1, 2, 4 and 8 repetitions.
- With 50 restarts instead of 10, most stuck seeds are recovered (8 qubits: 7→18, 8→17, 8→18,
  2→5). Encoding repetitions raise the attacker's cost; of the four circuits retested, only 8
  repetitions still held on most seeds.
- At about 100 shots per expectation value, shot noise blocked the 10-restart attack on 8-qubit
  circuits, but that is not a formal privacy guarantee. Where the noiseless attack succeeds, the
  reconstruction error falls as about S^-1/2.
- Batches of B inputs leaked at up to 0.67 unknowns (N·B) per effective parameter and never from
  1.14 up, where every seed had a different batch that fit the gradient as well as the true one.
- Hiding binary labels lowered recovery for a label-free attack that solves for each sample's
  gradient weight: 14 vs 3 discordant seeds pooled over all settings, exact McNemar p = 0.013,
  almost all at B = 2 and 9 of them on the 8-qubit 1×2 circuit.
- Training the client's circuit for 300 steps on three benchmark tasks (720 attacks) did not change
  recovery overall: 21 seeds recovered only before training, 17 only after, exact McNemar
  p = 0.627. The 1×4 circuits stayed recoverable (at least 16 of 20 seeds at every step), every
  failure was stuck, and the low-frequency curves task alone moved, toward fewer recoveries
  (12 vs 0, one task, one example per seed).

## Run it

```bash
uv sync --all-groups
uv run pytest -q
uv run python -m qflp.sweep --qubits 4 --grid 1x4 4x1 --seeds 3 --out /tmp/qflp-demo.jsonl
uv run python -m qflp.summarize /tmp/qflp-demo.jsonl
```

The attack runs on `qflp`, a small JAX statevector simulator, because it needs the gradient of a
gradient and must compile once per circuit shape (`python -m qflp.compile_time` times it). Tests
check it against PennyLane's `default.qubit`. The original PennyLane spike is kept in `spike/`. Device noise comes from Qiskit Aer with the offline calibration snapshots
of `ibm_kingston`, `ibm_fez`, and `ibm_marrakesh`, so no IBM Quantum account is required.
