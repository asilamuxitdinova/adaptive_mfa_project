# Learned trust function (Stage 5)

Generated 2026-12-01 by `scripts/fit_trust.py`. Learned trust = the paper's device/network preference x (1 - 2 x EER measured in this situation), i.e. Youden's index, which is 0 for a coin-flip verifier. Phone on Wi-Fi; keystroke with 5 enrolled sentences. Paper = Table II value, or 0 where its hard rules (100-1000 lux, <= 60 dB, user still) exclude the factor.

| Situation | Face: paper | Face: learned (EER) | Voice: paper | Voice: learned (EER) | Keystroke: paper | Keystroke: learned (EER) |
|---|---|---|---|---|---|---|
| Office desk (300 lux, 40 dB, babble 0.03) | 1.46 | 1.55 (0.7%) | 1.41 | 1.46 (1.4%) | 1.32 | 1.27 (2.8%) |
| Dim living room (30 lux, 40 dB, babble 0.05) | 0.00 | 1.54 (0.9%) | 1.41 | 1.46 (1.4%) | 1.32 | 1.27 (2.8%) |
| Bedroom at night (lamp off) (5 lux, 30 dB, babble 0.03) | 0.00 | 1.29 (8.8%) | 1.41 | 1.46 (1.4%) | 1.32 | 1.27 (2.8%) |
| Walking along a street (1000 lux, 65 dB, babble 0.09, walking) | 0.00 | 1.42 (4.7%) | 0.00 | 1.45 (1.7%) | 1.32 | 1.27 (2.8%) |
| Passenger in a car (200 lux, 70 dB, babble 0.03) | 1.46 | 1.55 (0.7%) | 0.00 | 1.43 (2.2%) | 1.32 | 1.27 (2.8%) |
| Busy cafeteria (300 lux, 62 dB, babble 0.57) | 1.46 | 1.55 (0.7%) | 0.00 | 1.44 (1.9%) | 1.32 | 1.27 (2.8%) |
| Loud restaurant (150 lux, 70 dB, babble 0.54) | 1.46 | 1.54 (0.7%) | 0.00 | 1.34 (5.2%) | 1.32 | 1.27 (2.8%) |
| Quiet park (1000 lux, 55 dB, babble 0.27) | 1.46 | 1.54 (0.7%) | 1.41 | 1.46 (1.4%) | 1.32 | 1.27 (2.8%) |

## Why 1 - 2 x EER instead of the paper's 1 - EER

Same factor (face, phone on Wi-Fi), different measured EERs:

| Situation | EER | Paper scaling (1 - EER) | Youden scaling (1 - 2 EER) |
|---|---|---|---|
| Office (300 lux) | 0.7% | 1.56 | 1.55 |
| Dim room (10 lux) | 1.9% | 1.54 | 1.51 |
| Night (3 lux) | 13.9% | 1.35 | 1.13 |
| Almost dark (1 lux) | 47.7% | 0.82 | 0.07 |

With the paper's scaling, a face check that is no better than a coin flip (1 lux) would still keep about half its trust; Youden's index gives it none.

## Voice EER model: predicting environments it has never seen

Mean absolute error of the predicted EER (percentage points) when an environment is left out of the fit. Without noise, voice EER is 1.38%.

| Model | Error, all levels | Error, noise >= 65 dB | Worst environment |
|---|---|---|---|
| Noise level only (like the paper's dB rule) | 0.61 | 1.66 | restaurant |
| Noise level + AudioSet babble score (main) | 0.55 | 1.50 | restaurant |
| Noise level + babble + water/wind scores | 0.58 | 1.58 | restaurant |

Face: walking is taken as 15 px of motion blur (Stage 3). Keystroke EER by enrolled sentences: 1: 5.12%, 2: 3.68%, 5: 2.79%, 7: 2.67%, 10: 2.49%.
