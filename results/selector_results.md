# Adaptive selector on measured error rates (Stage 6)

2,000 simulated sessions x 8 logins = 16,000 logins in random situations. Outcomes use the error rates measured in Stages 2-4 for each situation; impostor = zero-effort, factors independent, each at its EER threshold. Generated 2026-12-24 by `scripts/evaluate_selector.py`.

| Strategy | Genuine user gets in | Impostor gets in | Factors per login | Used a failing factor (EER >= 20%) | Same set twice in a row | No set reaches trust 2.5 | Only a repeat reaches 2.5 |
|---|---|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 95.08% | 0.0102% | 2.63 | 0.0% | 1.1% | 0.1% | 1.1% |
| Adaptive, learned trust | 94.04% | 0.0098% | 2.67 | 1.6% | 0.3% | 0.0% | 0.3% |
| Adaptive, paper's trust + rules | 95.53% | 0.0249% | 2.38 | 0.0% | 11.2% | 9.9% | 7.3% |
| Optimal (static) | 93.61% | 0.0129% | 2.75 | 2.2% | 48.7% | n/a | n/a |
| Random | 94.78% | 0.0666% | 2.00 | 2.9% | 13.9% | n/a | n/a |

**Genuine user gets in, by situation** (a login can be in several groups):

| Strategy | good conditions (n=6,144) | dim (10-100 lux) (n=3,973) | dark (< 10 lux) (n=2,383) | loud (>= 65 dB) (n=3,665) | walking (n=2,822) |
|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 95.97% | 95.06% | 94.71% | 94.59% | 92.65% |
| Adaptive, learned trust | 95.94% | 94.82% | 88.73% | 93.16% | 91.44% |
| Adaptive, paper's trust + rules | 95.81% | 95.25% | 95.25% | 95.59% | 95.40% |
| Optimal (static) | 95.39% | 94.53% | 87.93% | 92.45% | 91.56% |
| Random | 96.67% | 95.96% | 87.39% | 94.19% | 93.23% |

**Impostor gets in, by situation:**

| Strategy | good conditions | dim (10-100 lux) | dark (< 10 lux) | loud (>= 65 dB) | walking |
|---|---|---|---|---|---|
| Adaptive, learned trust + EER <= 5% guard (ours) | 0.0092% | 0.0100% | 0.0168% | 0.0131% | 0.0040% |
| Adaptive, learned trust | 0.0095% | 0.0102% | 0.0124% | 0.0127% | 0.0024% |
| Adaptive, paper's trust + rules | 0.0113% | 0.0315% | 0.0327% | 0.0364% | 0.0530% |
| Optimal (static) | 0.0072% | 0.0080% | 0.0430% | 0.0188% | 0.0017% |
| Random | 0.0265% | 0.0410% | 0.2264% | 0.0838% | 0.1017% |

## The Step 1 demo scenarios, now with measured numbers

| Trigger | Situation | Paper's method picks | Genuine in | Learned + guard picks | Genuine in |
|---|---|---|---|---|---|
| t1 | office desk: FD/WI, 400 lux, 35 dB (OOFFICE) | Face (0.7%) + Voice (1.4%) | 98.0% | Face (0.7%) + Voice (1.4%) | 98.0% |
| t2 | same office, re-check: FD/WI, 400 lux, 35 dB (OOFFICE) | Keystroke (2.3%) + Fingerprint (2.0%) | 95.7% | Keystroke (2.3%) + Fingerprint (2.0%) | 95.7% |
| t3 | dark room: PD/WL, 50 lux, 45 dB (DLIVING) | Voice (1.4%) + Fingerprint (2.0%) | 96.6% | Face (0.8%) + Voice (1.4%) | 97.8% |
| t4 | noisy cafe: PD/WL, 300 lux, 70 dB (PCAFETER) | Face (0.7%) + Keystroke (2.3%) + Fingerprint (2.0%) | 95.1% | Face (0.7%) + Keystroke (2.3%) + Fingerprint (2.0%) | 95.1% |
| t5 | walking outside: HD/CL, 800 lux, 70 dB (STRAFFIC), walking | Keystroke (2.3%) + Fingerprint (2.0%) ⚠ below 2.5 | 95.7% | Face (4.7%) + Voice (2.6%) + Fingerprint (2.0%) | 91.0% |
| t6 | still walking, re-check: HD/CL, 800 lux, 70 dB (STRAFFIC), walking | Keystroke (2.3%) + Fingerprint (2.0%) ⚠ below 2.5 | 95.7% | Voice (2.6%) + Keystroke (2.3%) + Fingerprint (2.0%) | 93.3% |
| t7 | bedroom at night: HD/WL, 20 lux, 35 dB (DLIVING) | Voice (1.4%) + Keystroke (2.3%) + Fingerprint (2.0%) | 94.4% | Face (1.3%) + Keystroke (2.3%) + Fingerprint (2.0%) | 94.5% |
| t8 | back at the office: FD/WI, 400 lux, 35 dB (OOFFICE) | Face (0.7%) + Fingerprint (2.0%) | 97.3% | Voice (1.4%) + Fingerprint (2.0%) | 96.6% |

In brackets: the factor's measured EER in that situation.
