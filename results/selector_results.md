# Adaptive selector on measured error rates (Stage 6)

2,000 simulated sessions x 8 logins = 16,000 logins in random situations. Outcomes use the error rates measured in Stages 2-4 for each situation; impostor = zero-effort, factors independent, each at its EER threshold. Generated 2026-12-01 by `scripts/evaluate_selector.py`.

| Strategy | Genuine user gets in | Impostor gets in | Factors per login | Used a failing factor (EER >= 20%) | Same set twice in a row | No set reaches trust 2.5 | Only a repeat reaches 2.5 |
|---|---|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 95.13% | 0.0134% | 2.58 | 0.0% | 3.2% | 1.0% | 3.1% |
| Adaptive, learned trust | 93.78% | 0.0106% | 2.67 | 1.6% | 0.3% | 0.0% | 0.3% |
| Adaptive, paper's trust + rules | 95.12% | 0.0295% | 2.38 | 0.0% | 11.2% | 9.9% | 7.3% |
| Optimal (static) | 93.35% | 0.0130% | 2.75 | 2.2% | 48.7% | n/a | n/a |
| Random | 94.47% | 0.0747% | 2.00 | 3.0% | 14.3% | n/a | n/a |

**Genuine user gets in, by situation** (a login can be in several groups):

| Strategy | good conditions (n=6,144) | dim (10-100 lux) (n=3,973) | dark (< 10 lux) (n=2,383) | loud (>= 65 dB) (n=3,665) | walking (n=2,822) |
|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 96.02% | 95.08% | 94.83% | 94.66% | 92.70% |
| Adaptive, learned trust | 95.66% | 94.52% | 88.56% | 92.86% | 91.23% |
| Adaptive, paper's trust + rules | 95.50% | 94.78% | 94.78% | 95.07% | 94.81% |
| Optimal (static) | 95.12% | 94.27% | 87.67% | 92.19% | 91.25% |
| Random | 96.37% | 95.67% | 86.95% | 93.81% | 92.89% |

**Impostor gets in, by situation:**

| Strategy | good conditions | dim (10-100 lux) | dark (< 10 lux) | loud (>= 65 dB) | walking |
|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 0.0101% | 0.0116% | 0.0310% | 0.0227% | 0.0103% |
| Adaptive, learned trust | 0.0101% | 0.0106% | 0.0148% | 0.0139% | 0.0025% |
| Adaptive, paper's trust + rules | 0.0127% | 0.0377% | 0.0386% | 0.0442% | 0.0650% |
| Optimal (static) | 0.0073% | 0.0081% | 0.0431% | 0.0189% | 0.0018% |
| Random | 0.0306% | 0.0469% | 0.2514% | 0.0945% | 0.1118% |

## The Step 1 demo scenarios, now with measured numbers

| Trigger | Situation | Paper's method picks | Genuine in | Learned + guard picks | Genuine in |
|---|---|---|---|---|---|
| t1 | office desk: FD/WI, 400 lux, 35 dB (OOFFICE) | Face (0.7%) + Voice (1.4%) | 98.0% | Face (0.7%) + Voice (1.4%) | 98.0% |
| t2 | same office, re-check: FD/WI, 400 lux, 35 dB (OOFFICE) | Keystroke (2.8%) + Fingerprint (2.0%) | 95.3% | Keystroke (2.8%) + Fingerprint (2.0%) | 95.3% |
| t3 | dark room: PD/WL, 50 lux, 45 dB (DLIVING) | Voice (1.4%) + Fingerprint (2.0%) | 96.6% | Face (0.8%) + Voice (1.4%) | 97.8% |
| t4 | noisy cafe: PD/WL, 300 lux, 70 dB (PCAFETER) | Face (0.7%) + Keystroke (2.8%) + Fingerprint (2.0%) | 94.6% | Face (0.7%) + Keystroke (2.8%) + Fingerprint (2.0%) | 94.6% |
| t5 | walking outside: HD/CL, 800 lux, 70 dB (STRAFFIC), walking | Keystroke (2.8%) + Fingerprint (2.0%) ⚠ below 2.5 | 95.3% | Face (4.7%) + Voice (2.6%) + Fingerprint (2.0%) | 91.0% |
| t6 | still walking, re-check: HD/CL, 800 lux, 70 dB (STRAFFIC), walking | Keystroke (2.8%) + Fingerprint (2.0%) ⚠ below 2.5 | 95.3% | Voice (2.6%) + Keystroke (2.8%) + Fingerprint (2.0%) | 92.8% |
| t7 | bedroom at night: HD/WL, 20 lux, 35 dB (DLIVING) | Voice (1.4%) + Keystroke (2.8%) + Fingerprint (2.0%) | 94.0% | Face (1.3%) + Keystroke (2.8%) + Fingerprint (2.0%) | 94.1% |
| t8 | back at the office: FD/WI, 400 lux, 35 dB (OOFFICE) | Face (0.7%) + Fingerprint (2.0%) | 97.3% | Voice (1.4%) + Fingerprint (2.0%) | 96.6% |

In brackets: the factor's measured EER in that situation.
