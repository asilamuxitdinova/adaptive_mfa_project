# Keystroke verification with enrolment (Stage 2)

2,000 test participants never seen in training (Aalto dataset); each makes 5 genuine login attempts and receives 5 impostor attempts from other participants (10,000 + 10,000 per setting). G = number of enrolment sentences per user. Generated 2026-12-24 by `scripts/evaluate_keystroke_enrolment.py`.

**EER**

| Verifier | G = 1 | G = 2 | G = 5 | G = 7 | G = 10 |
|---|---|---|---|---|---|
| TypeNet-style LSTM (trained) | 5.72% | 4.19% | 3.20% | 3.06% | 2.97% |
| Baseline (no training) | 26.23% | 25.20% | 24.20% | 24.24% | 24.06% |

**FAR when FRR = 0.1%** (the paper's operating point)

| Verifier | G = 1 | G = 2 | G = 5 | G = 7 | G = 10 |
|---|---|---|---|---|---|
| TypeNet-style LSTM (trained) | 31.43% | 21.39% | 17.28% | 16.01% | 15.93% |
| Baseline (no training) | 99.80% | 99.67% | 99.69% | 99.69% | 99.69% |

Paper, Table I (from literature): crossover 1.8%, FAR 7% at FRR 0.1%.

Score = average similarity between the login sentence and each enrolment sentence. The same login sentences are used for every G, so the columns differ only in the amount of enrolment.
