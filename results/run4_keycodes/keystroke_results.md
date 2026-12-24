# Keystroke verification results (Stage 2)

20,000 test pairs from 2,000 participants never seen in training (Aalto dataset). Generated 2026-12-24 by `scripts/evaluate_keystroke.py`.

| Verifier | EER | FAR at EER | FRR at EER | FAR when FRR = 0.1% |
|---|---|---|---|---|
| Baseline (no training) | 26.52% | 26.52% | 26.52% | 99.81% |
| TypeNet-style LSTM (trained) | 5.46% | 5.46% | 5.46% | 31.57% |
| *Paper, Table I (from literature)* | *crossover 1.8%* | | | *FAR 7% at FRR 0.1%* |

Each test pair compares two single typed sentences. The paper's values come from earlier studies with different data and protocols, so the comparison shows how far real measurements are from the assumed values, not a like-for-like benchmark.
