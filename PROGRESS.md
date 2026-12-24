# Project Progress: Adaptive Multi-Factor Authentication

Tracks the progress of turning the adaptive MFA approach from the paper below into a working, data-driven system.

**Based on:** A. K. Nag, A. Roy, D. Dasgupta, *"An Adaptive Approach Towards the Selection of Multi-factor Authentication"*, IEEE Symposium Series on Computational Intelligence (SSCI), 2015. DOI: [10.1109/SSCI.2015.75](https://doi.org/10.1109/SSCI.2015.75)

**Last updated:** 2026-11-17

## Status overview

| Step | Description | Status |
|---|---|---|
| 1 | Simulation demo of the paper's adaptive selection approach | ✅ Done |
| 2 | Real ML-based adaptive MFA trained on public datasets | ✅ Done. Stage 1 done; Stage 2 keystroke verifier trained (test EER 4.09% single sentence, 2.04% with 10 enrolment sentences); face EER 0.67% on LFW; voice EER 1.38%. **Stage 2 complete**. Stage 3 complete: face usable down to ~30 lux (cliff below 10 lux), voice fine up to ~60 dB except babble noise; Stage 4 complete: motion 98%, babble detectable with a pretrained audio model; Stage 5 complete: learned trust with Youden scaling; the paper's hard rules switch off factors that still work. Stage 6 complete: almost the same convenience as the paper's method (95.1% vs 95.5%), 2.5× fewer impostor acceptances. Website built (live simulator + results) and project paper written ([paper/main.pdf](paper/main.pdf)). ✅ All planned stages done |

---

## Step 1: Simulation demo ✅

**File:** [`adaptive_mfa_demo.py`](adaptive_mfa_demo.py) (Python 3, standard library only)

**Run:**
```bash
python3 adaptive_mfa_demo.py            # default seed 7, reproducible output
python3 adaptive_mfa_demo.py --seed 3   # different random choices, same overall pattern
```

### What it does
At each authentication trigger, the demo follows the paper's logic:

1. **Senses the context:** device (desktop / laptop / phone), network medium (wired / Wi-Fi / cellular), light (lux), noise (dB) and motion (moving / still).
2. **Filters out factors that cannot work:** face and iris need 100–1000 lux and a still user; voice needs a quiet environment (≤ 60 dB) and a still user; iris and hand factors need a scanner the device actually has.
3. **Scores candidate sets of 1–3 factors** using the paper's Table II trust values, capped at U_max = 3.97.
4. **Selects a set** using the paper's two objectives: high trust with few factors (objective 1), and never the same set as the previous selection (objective 2, the Markov property: only the previous selection matters).

It compares three strategies, as the paper does:

| Strategy | Behavior |
|---|---|
| **Adaptive** | Senses the environment and avoids repeating the previous set |
| **Optimal (static)** | Highest trust only; ignores the environment and selection history |
| **Random** | Any factors the device supports, chosen at random |

The simulation runs 8 triggers: office desk (×2), dark room, noisy café, walking outside on a phone (×2), bedroom at night, and back at the office.

### Results (default seed 7)

| Strategy | Avg trust | Failed logins | Same set twice in a row |
|---|---|---|---|
| **Adaptive** | **3.76** | **0** | **0** |
| Optimal | 3.36 | 2 | 3 |
| Random | 2.18 | 4 | 2 |

### Conclusions
- **Adaptive selection gives the highest trust, with zero failed logins and zero repeated sets.** This matches the paper's claims (Fig. 2: highest total trust; Table V: non-repeating selections).
- **Ignoring the environment causes failures.** The static and random strategies pick face recognition while the user is walking or in the dark, and voice in a noisy café.
- **Ignoring history makes selection predictable.** In the same office three times, the static strategy asked for *Iris + Voice* every time; the adaptive strategy rotated between different high-trust sets.
- **Adaptive sometimes trades a little trust for unpredictability** (t8: 3.94 vs 3.97), which is consistent with the paper's note that optimal selection can match adaptive in the best case.
- **The weakest setting is phone + cellular**, mirroring the lowest value (0.047) in the paper's T-matrix.

### Limitations
- The trust values come from the paper's Table II, which is based on **assumed** pairwise preferences, not measured data.
- Some scoring rules are simplifications made for the demo: a factor's trust is the mean of its device and medium values, a set's trust is the sum, voice needs ≤ 60 dB, and a login needs ≥ 2.5 trust. The paper's combined-factor formula could not be reproduced exactly from its own equations.
- No real sensors or biometric matching are used.

---

## Step 2: Real ML-based adaptive MFA 🚧

**Goal:** replace the paper's assumed trust values with **trust values learned from real data**, including how each factor's accuracy drops in darkness, noise and motion, and then reuse the adaptive selector.

### Project setup ✅

```
adaptive_mfa_project/
├── adaptive_mfa_demo.py        # Step 1 simulation
├── PROGRESS.md
├── requirements.txt            # Stage 1 libraries + Stage 2-4 libraries
├── data/                       # created by prepare_data.py on the server (gitignored)
├── src/
│   ├── metrics.py              # shared EER / FAR / FRR calculation
│   ├── degrade.py              # Stage 3: low light, motion blur, background noise
│   ├── context.py              # Stage 4: motion and noise-type features
│   ├── audio_tags.py           # Stage 4 run 2: pretrained AudioSet tagger (AST)
│   ├── trust.py                # Stage 5: learned trust function (numpy only)
│   ├── selector.py             # Stage 6: adaptive factor selector (paper's logic, learned trust)
│   ├── typing_service.py       # live typing challenge: browser keystrokes -> trained model
│   ├── pairs.py                # same-person / different-person pair building
│   ├── keystroke_data.py       # Aalto sentences -> padded key-timing sequences
│   └── verifiers/
│       ├── keystroke.py        # baseline + TypeNet-style LSTM verifier (Stage 2)
│       ├── face.py             # pixel baseline + pretrained FaceNet verifier (Stage 2)
│       └── voice.py            # log-mel baseline + pretrained WeSpeaker / ECAPA verifiers (Stage 2)
├── scripts/
│   ├── inspect_datasets.py     # Stage 1 dataset inspection
│   ├── prepare_data.py         # Stage 1 download + pair building
│   ├── train_keystroke.py      # Stage 2 keystroke training
│   ├── evaluate_keystroke.py   # Stage 2 keystroke EER / FAR / FRR (one sentence vs one sentence)
│   ├── evaluate_keystroke_enrolment.py  # Stage 2 keystroke EER with 1-10 enrolment sentences
│   ├── evaluate_face.py        # Stage 2 face EER / FAR / FRR on LFW
│   ├── evaluate_voice.py       # Stage 2 voice EER / FAR / FRR on the mini VoxCeleb test speakers
│   ├── degrade_face.py         # Stage 3 face EER vs light and blur
│   ├── degrade_voice.py        # Stage 3 voice EER vs background noise
│   ├── train_context.py        # Stage 4 motion + noise-type classifiers
│   ├── fit_trust.py            # Stage 5: fit trust from the Stage 2-4 measurements
│   ├── evaluate_selector.py    # Stage 6: strategies compared on measured error rates
│   ├── build_website.py        # bakes the latest results into the website
│   ├── deploy_website.sh       # rebuilds the older static website and copies it to the server
│   ├── deploy_web.sh           # builds the Vue app and Go server and restarts them on the server
│   ├── export_go_model.py      # exports the keystroke model + reference outputs for the Go server
│   ├── serve_typing_api.py     # web API for the live typing challenge
│   └── summarize_gpu_log.py    # GPU usage summary from an nvidia-smi log
├── paper/                      # project report: main.tex (IEEE format), references.bib, figures/, main.pdf
├── deploy/                     # nginx and systemd configs for the server, deploy/README.md
├── server/                     # Go back end: keystroke model in Go, trust, selector, typing arena, API
├── web/                        # Vue 3 front end (Vite): hero, typing arena, situation lab, findings
├── website/
│   ├── template.html           # page source (edit this)
│   ├── index.html              # built page: open in a browser or serve with GitHub Pages
│   └── artifact.html           # built page for publishing on claude.ai
├── results/
│   └── dataset_inspection.md   # generated inspection report
└── tests/                      # 70 tests, all passing
    ├── test_metrics.py
    ├── test_pairs.py
    ├── test_prepare_data.py    # runs prepare_data.py on tiny fake datasets
    ├── test_keystroke.py       # keystroke pipeline on synthetic typists
    ├── test_face.py            # face pipeline on synthetic images (no weights needed)
    ├── test_voice.py           # voice pipeline on synthetic speakers (no models needed)
    ├── test_degrade.py         # Stage 3 degradations and scripts
    ├── test_context.py         # Stage 4 classifiers on synthetic sensor data
    ├── test_trust.py           # Stage 5 trust function
    ├── test_selector.py        # Stage 6 selector and evaluation
    └── test_typing.py          # live typing challenge: features, room logic, HTTP API
```

**Set up and run:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install datasets huggingface_hub numpy pytest pillow soundfile   # Stage 1 part of requirements.txt
python -m pytest -q tests                                          # all tests (no downloads needed)
python scripts/inspect_datasets.py                                 # writes results/dataset_inspection.md
```

- **`src/metrics.py`:** computes EER, FAR and FRR from verifier scores (1 = same person, 0 = different person). Every factor will use it, so results are comparable. Tested against known cases, including the theoretical EER of two overlapping normal distributions (15.87%).
- **`src/pairs.py`:** builds balanced genuine / impostor pairs and splits people into disjoint train / test sets, with a fixed random seed for reproducibility.

### Data preparation (`scripts/prepare_data.py`)

**Datasets are never stored in git or on the development laptop.** They are downloaded on the server by one script, at pinned dataset versions, so every run uses identical data.

```bash
# on the server, from the project root (set HF_HOME to a large disk first)
python scripts/prepare_data.py --dry-run           # list datasets and sizes (~1.3 GB total)
python scripts/prepare_data.py                     # download everything and build pairs
python scripts/prepare_data.py --only face voice   # or just some datasets
```

| Output (in `data/pairs/`) | Contents |
|---|---|
| `face_test.csv` | LFW's official 6,000 pairs in 10 folds (standard benchmark) |
| `voice_train.csv`, `voice_test.csv` | Same / different speaker clip pairs; **speakers re-split** 20 train / 10 test, because the repo's own splits share all 30 speakers |
| `keystroke_train.csv`, `keystroke_test.csv` | Same / different participant sentence pairs; **no participant in both** (default caps: 10,000 train and 2,000 test participants, 5 genuine pairs each) |
| `noise_train.csv`, `noise_test.csv` | Real background-noise clips (DEMAND, 17 environments) to mix into voice clips in Stage 3; **each environment split by time**, first ~70% train / last ~30% test, so every environment is in both and no audio is shared |
| `motion_segments.csv` | Labelled activity segments with a `moving` flag (walking vs sitting / standing) |

A summary of what was downloaded (revisions, counts, seed) is written to `data/MANIFEST.json`.

- **Download time:** LFW is ~13,000 small files. Anonymous Hugging Face downloads are rate-limited (about 1 hour for LFW), so log in once with `hf auth login` (free read token) on the server. Interrupted downloads resume when the script is re-run.
- **Testing without data:** `tests/test_prepare_data.py` runs every builder on tiny fake datasets that mimic the real file layouts.

### Server run results (2026-11-17)

Run on the GPU server (Python 3.12 via `uv`, PyTorch 2.15 + CUDA 13.2, NVIDIA L4) after `hf auth login`; all 5 datasets downloaded and processed without errors. From `data/MANIFEST.json`:

| Dataset | Result | Check |
|---|---|---|
| Face (LFW) | 6,000 test pairs, 0 missing images | ✅ Exactly the official benchmark |
| Voice (mini VoxCeleb) | 30 speakers, 900 clips → 20 train / 10 test speakers; 17,400 train / 8,700 test pairs | ✅ 435 same-speaker pairs per speaker (30 clips), plus as many different-speaker pairs |
| Keystroke (Aalto) | 77,873 train / 77,874 test participants available, **0 shared**; capped to 10,000 / 2,000 → 100,000 / 20,000 pairs | ✅ Person-disjoint splits |
| Scenes (TAU) | Only **10,000 of the listed clips are in the Hugging Face copy**, and they cover **only 4 of the 10 scenes** (bus 3,670, airport 3,660, metro 2,470, metro station 200): the uploader kept the first 10,000 files alphabetically | ❌ **Replaced with DEMAND** (see below) |
| Motion (HAR) | 79 labelled segments, 8 users, 12 experiments, 47 moving | ✅ Small, but enough for moving vs still |

**Why TAU was replaced:** a re-split by recording location confirmed only 4 scenes (all transport / indoor), with no park, street, café or home noise. The paper's condition is the **noise level**, not the type of place, so the project now:
- **measures noise level directly in dB** from the microphone, like lux from the light sensor (no model needed);
- uses **DEMAND** as real background noise to mix into voice clips for the Stage 3 degradation curves;
- treats a scene classifier as an **optional extra** (the complete 10-scene TUT 2018 dataset, 15 GB, could be added later on the server).
- **Compute:** development and small subsets on a laptop (CPU); full evaluations, degradation sweeps and any fine-tuning on a server with an **NVIDIA L4 GPU (24 GB)**. The code will use the GPU automatically when available.

### Stage 2: Keystroke verifier (final model, run 5: test EER 4.09%; 2.04% with enrolment)

**Approach**, following TypeNet (Acien et al., *IEEE T-BIOM* 2021), which introduced deep keystroke verification on this Aalto dataset:
- Each typed sentence becomes a sequence of up to 50 keys; each key has its code and four timings: hold time (`hl`) and three gaps to the next key (`il`, `pl`, `rl`). Timings are standardized with training statistics only.
- A 2-layer **LSTM** turns the sequence into a 128-number embedding (a "typing fingerprint"). Each batch has 64 participants × 5 sentences, and the model learns to place one person's sentences closer together than anyone else's.
- **Loss:** **supervised contrastive loss** (Khosla et al., 2020) by default. The first real-data run used TypeNet's batch-hard triplet loss: its loss got stuck at the margin value (0.2003 vs margin 0.2) and the scores were squeezed into a tiny range (a near-collapse), so the default was switched to this more stable loss; triplet loss is still available with `--loss triplet`. The training log now records an **embedding spread** each epoch and warns if it drops towards 0 (collapse).
- About 500 training participants are held out for **validation**; the model with the best validation EER is kept, with early stopping.
- A **baseline with no training** (mean / std / median of each timing, compared by distance) is evaluated alongside it, to show what training adds.
- Testing uses `keystroke_test.csv`: **2,000 participants never seen in training**, 20,000 pairs of single sentences. Results are compared with the paper's Table I keystroke values (FAR 7%, FRR 0.1%, crossover 1.8%).

**Run on the server:**
```bash
python scripts/train_keystroke.py --epochs 3 --limit-users 500   # quick check that everything runs
python scripts/train_keystroke.py                                # training on the 10,000 listed participants
python scripts/train_keystroke.py --all-participants --epochs 200 --patience 15   # best run: all ~78,000 participants
python scripts/evaluate_keystroke.py                             # EER / FAR / FRR on test participants
```

| Output | Contents |
|---|---|
| `models/keystroke_typenet.pt` | Best model + settings (gitignored) |
| `results/keystroke_training_log.csv` | Loss, validation EER and embedding spread per epoch |
| `results/keystroke_results.md` / `.json` | Test EER / FAR / FRR, baseline vs trained model vs paper |
| `results/keystroke_scores.png` | Genuine vs impostor score distributions |

**Run 1 on real data (2026-11-25, batch-hard triplet loss):** 20,000 test pairs from 2,000 unseen participants.

| Verifier | EER | FAR at EER | FRR at EER | FAR when FRR = 0.1% |
|---|---|---|---|---|
| Baseline (no training) | 26.52% | 26.52% | 26.52% | 99.81% |
| TypeNet-style LSTM, triplet loss | 22.07% | 21.13% | 23.00% | 65.75% |
| *Paper, Table I (from literature)* | *crossover 1.8%* | | | *FAR 7% at FRR 0.1%* |

- Training helped only a little (26.5% → 22.1%). The training loss stayed at 0.2003, the triplet margin, for the last epochs and validation EER fluctuated between 21% and 25%: the near-collapse described above. Epochs took about 2 seconds each on the L4.
- Each test pair compares **one sentence with one sentence**, the hardest setting; systems that compare a new sentence with a profile of several enrolled sentences report much lower errors.
- At the paper's operating point (only 0.1% of real users rejected), 66% of impostors would be accepted, so the paper's FAR of 7% looks very optimistic for single sentences.
- **Next:** retrain with supervised contrastive loss (run 2).

**Run 2 on real data (2026-11-25, supervised contrastive loss):** same 20,000 test pairs from 2,000 unseen participants.

| Verifier | EER | FAR at EER | FRR at EER | FAR when FRR = 0.1% |
|---|---|---|---|---|
| Baseline (no training) | 26.52% | 26.52% | 26.52% | 99.81% |
| TypeNet-style LSTM, triplet loss (run 1) | 22.07% | 21.13% | 23.00% | 65.75% |
| **TypeNet-style LSTM, supervised contrastive (run 2)** | **9.94%** | 9.94% | 9.94% | 52.16% |
| *Paper, Table I (from literature)* | *crossover 1.8%* | | | *FAR 7% at FRR 0.1%* |

- **The loss change fixed the near-collapse:** EER more than halved (22.07% → 9.94%), the embedding spread stayed steady around 0.08, and the training loss kept falling.
- **No overfitting:** validation EER 9.48% (best, epoch 47) vs test EER 9.94% on participants never seen in training.
- **Not finished learning:** training stopped at the 50-epoch limit with the loss still decreasing (3.4148 at epoch 50), so more epochs are likely to help.
- The gap to the paper's 1.8% remains large; part of it is the single-sentence vs single-sentence protocol.

**GPU usage during run 2** (`nvidia-smi` every 5 s, summarized with `scripts/summarize_gpu_log.py`):

| Metric | Value |
|---|---|
| GPU | NVIDIA L4 |
| Training time | 1.7 min (50 epochs, ~2 s each) |
| GPU utilization | average 42%, peak 72% |
| GPU memory used (peak) | 902 MiB of 23,034 MiB |
| Power draw | average 52.5 W, peak 59.4 W |
| Energy used (approx.) | 1.5 Wh |
| Max temperature | 70 °C |

The model is small, so the GPU is far from fully used; much larger runs (more epochs, all ~78,000 participants) are cheap.

**Run 3 on real data (2026-11-25, supervised contrastive, all participants, longer):** `--all-participants --epochs 200 --patience 15`. Trained on all ~77,400 training participants (~8× more than run 2); the same 2,000 test participants and 20,000 test pairs as runs 1 and 2, so all three runs are directly comparable.

| Verifier | EER | FAR at EER | FRR at EER | FAR when FRR = 0.1% |
|---|---|---|---|---|
| Baseline (no training) | 26.52% | 26.52% | 26.52% | 99.81% |
| TypeNet-style LSTM, triplet loss (run 1) | 22.07% | 21.13% | 23.00% | 65.75% |
| TypeNet-style LSTM, supervised contrastive (run 2) | 9.94% | 9.94% | 9.94% | 52.16% |
| **TypeNet-style LSTM, supervised contrastive, all participants (run 3)** | **4.69%** | 4.69% | 4.69% | 26.65% |
| *Paper, Table I (from literature)* | *crossover 1.8%* | | | *FAR 7% at FRR 0.1%* |

- **More people and more epochs halved the error again:** EER 9.94% → 4.69%, and FAR at the paper's FRR of 0.1% fell from 52% to 27%. Compared with no training, the error is 5.7× lower.
- **Training ended on its own:** best validation EER **4.52% at epoch 105**; early stopping ended training at epoch 120 after 15 epochs without improvement. In the last epochs the loss had levelled off around 2.51 and validation EER stayed between 4.5% and 4.6%, so this model and data size have reached their limit.
- **No overfitting:** validation 4.52% vs test 4.69% on unseen participants. Embedding spread stayed steady around 0.088 (no collapse).
- **Gap to the paper:** now 4.69% vs the paper's 1.8% crossover, with one sentence compared against one sentence. At the paper's operating point (only 0.1% of real users rejected), 27% of impostors would still be accepted, against the paper's assumed 7%.

**GPU usage during run 3** (`nvidia-smi` every 5 s):

| Metric | Value |
|---|---|
| GPU | NVIDIA L4 |
| Training time | 26.1 min (120 epochs, ~13 s each); 26.3 min active in the GPU log |
| GPU utilization | average 41%, peak 42% |
| GPU memory used (peak) | 900 MiB of 23,034 MiB |
| Power draw | average 53.5 W, peak 56.1 W |
| Energy used (approx.) | 23.4 Wh |
| Max temperature | 79 °C |

Each epoch took ~13 s instead of ~2 s, because there were 8× more participants; memory stayed the same, because batch size did not change. The GPU was still only ~40% busy: the small LSTM and the data handling on the CPU are the limit, not the GPU. This run used about 15× more energy than run 2 to halve the EER.

**Runs 4 and 5 (2026-12-24, key codes corrected):** runs 1-3 divided the key codes by 255 twice, so they learned from timing only. Same data, same 2,000 test participants, trained on an NVIDIA RTX PRO 6000.

| Run | Stopping rule | Epochs (best) | Best validation EER | Test EER | EER, 5 enrolled | EER, 10 enrolled |
|---|---|---|---|---|---|---|
| 3 (key codes scaled twice) | patience 15 | 120 (105) | 4.52% | 4.69% | 2.79% | 2.49% |
| 4 (corrected) | patience 15 | 50 (35) | 4.56% | 5.46% | 3.20% | 2.97% |
| **5 (corrected, final model)** | **patience 60** | **200 (174)** | **3.52%** | **4.09%** | **2.30%** | **2.04%** |

- **Run 4 stopped too early:** its loss was still falling (2.62, against 2.51 at the end of run 3), and one lucky validation epoch triggered the stopping rule. Run 5 repeated it with more patience; its loss levelled off at about 2.38.
- **Run 5 is the model in use** (website, trust function, paper). It is the best on both validation and test. Decision threshold with 5 enrolled sentences: 0.447.
- **We cannot separate the two causes:** the key-code correction and the longer training changed together.
- Run 4 took 4.0 min and about 7.8 Wh; run 5 took 15.9 min (its GPU usage was not logged).
- Files: `results/run3_all`, `results/run4_keycodes`, `results/run5_patient`. The enrolment section below describes run 3.

**Enrolment evaluation** (`scripts/evaluate_keystroke_enrolment.py`, run 2026-11-25 with the run 3 model). All the results above compare **one sentence with one sentence**. A real system first records several sentences from the user (enrolment) and compares each new login sentence with all of them. This evaluation measures how the error falls as the user enrols more sentences:
- Same 2,000 test participants (never seen in training), same trained model (run 3), no retraining.
- Each participant's 15 sentences are shuffled once: the **last 5 are login attempts**; the **first G of the other 10 are the enrolment**, for G = 1, 2, 5, 7, 10.
- **Genuine:** the user's own login sentences vs their enrolment. **Impostor:** one login sentence from each of 5 other test participants vs this user's enrolment. That gives 10,000 genuine + 10,000 impostor attempts per G.
- **Score:** the average similarity between the login sentence and each enrolment sentence.
- The same login sentences are used for every G, so only the amount of enrolment changes. G = 1 is close to the single-sentence setting, a sanity check against 4.69%.
- The baseline is evaluated the same way, and the paper's values are shown for comparison.

```bash
python scripts/evaluate_keystroke_enrolment.py     # writes results/keystroke_enrolment.{md,json,png}
```

**Enrolment results:** 2,000 of 2,000 test participants used; 10,000 genuine + 10,000 impostor login attempts per setting. G = enrolment sentences per user.

| EER | G = 1 | G = 2 | G = 5 | G = 7 | G = 10 |
|---|---|---|---|---|---|
| **TypeNet-style LSTM (run 3 model)** | 5.12% | 3.68% | 2.79% | 2.67% | **2.49%** |
| Baseline (no training) | 26.23% | 25.20% | 24.20% | 24.24% | 24.06% |
| *Paper, Table I* | *1.8%* | | | | |

| FAR when FRR = 0.1% | G = 1 | G = 2 | G = 5 | G = 7 | G = 10 |
|---|---|---|---|---|---|
| **TypeNet-style LSTM (run 3 model)** | 31.91% | 17.90% | 16.15% | 14.60% | **13.61%** |
| Baseline (no training) | 99.80% | 99.67% | 99.69% | 99.69% | 99.69% |
| *Paper, Table I* | *7%* | | | | |

- **Enrolment roughly halves the error:** EER 5.12% with one enrolled sentence → **2.49% with ten**, now close to the paper's 1.8%. FAR at the paper's operating point falls from 32% to 14%.
- **Most of the gain comes early:** going from 1 to 2 sentences gives the biggest drop (5.12% → 3.68%), and 5 sentences already give 2.79%. After 5 the gains are small. In practice, asking a user to type about **5 sentences at sign-up** gets most of the benefit.
- **Sanity check passed:** G = 1 (5.12%) is close to the single-sentence result (4.69%). It differs slightly because the login sentences and impostor pairs are different.
- **The baseline barely improves** (26% → 24%). Averaging only helps when the individual scores already carry information about who is typing.
- **Remaining gap:** at FRR 0.1% the FAR is still about 2× the paper's 7%. That point is set by the 10 lowest of 10,000 genuine scores, so it is noisier than the EER.
- **What this means for the adaptive MFA:** keystroke trust should depend on how much the user has enrolled. A new user with one sentence is about 2× less reliable than one with ten.

**Sanity check on synthetic data (laptop):** 80 fake typists with distinct rhythms, 30 unseen test typists → baseline EER 10%, trained model **4%**. This only shows the pipeline learns; synthetic typing is far easier than real typing.

**Options:** `train_keystroke.py --all-participants` trains on all ~78,000 training participants (TypeNet used ~68,000) without rebuilding the pair files, so the test set stays the same.

### Stage 2: Face verifier (pretrained, evaluation only: EER 0.67%)

**Approach:** no training. A well-known pretrained model is measured on LFW's official benchmark.
- **MTCNN** finds and aligns the face in each photo (160×160 crop). If no face is found, the central part of the photo is used and the photo is counted as a **detection failure**. Detection failures will matter in Stage 3, where dark or blurred photos make detection fail.
- **FaceNet** (Schroff et al., 2015): an Inception-ResNet-v1 **pretrained on VGGFace2** (Cao et al., 2018), PyTorch port `facenet-pytorch`. It maps each face to a 512-number embedding; two photos are compared by cosine similarity.
- **Baseline (no learning):** the aligned face shrunk to 32×32 grey pixels, compared by cosine similarity, to show what the pretrained model adds.
- **Test set:** LFW's official 6,000 pairs (3,000 same person, 3,000 different people, 10 folds).
- **Reported:**
  - EER, FAR and FRR, like keystroke.
  - The **standard LFW accuracy** (10-fold: threshold chosen on 9 folds, tested on the 10th), to check against published results.
  - FRR at the paper's FAR of 1%, and FAR at its FRR of 20%.
  - The face detection rate.
- **Paper's Table I face values:** lip EER 5.2–6.8%, texture ~10%, brow/cheek ~15%; whole face modality FAR 1% and FRR 20%.
- **Caveat:** VGGFace2 is made of celebrity photos, so some LFW people may be in FaceNet's training data. Published LFW results share this limitation.
- **Install note:** `facenet-pytorch` pins very old versions (torch < 2.3, numpy < 2), but its code works with current ones, so it is installed with `--no-deps`. Tested on the laptop with torch 2.15 and numpy 2. The weights (~110 MB) download on the first run, into `~/.cache/torch/checkpoints` on the server.

```bash
uv pip install torchvision requests tqdm && uv pip install --no-deps facenet-pytorch==2.6.0
python scripts/evaluate_face.py                 # writes results/face_results.{md,json} and face_scores.png
```

**Run 1 on LFW (2026-11-25, MTCNN picks the largest face):** 6,000 official pairs, 7,701 distinct images; MTCNN found a face in 100% of them.

| Verifier | EER | LFW accuracy (10-fold) | FRR when FAR = 1% | FAR when FRR = 20% |
|---|---|---|---|---|
| Baseline (32×32 pixels, no learning) | 35.97% | 63.97% ± 1.78% | 92.03% | 57.00% |
| **FaceNet, pretrained on VGGFace2** | **5.60%** | **96.23% ± 0.89%** | 6.40% | 0.03% |
| *Paper, Table I (from literature)* | *lip 6.8%, texture 10%, brow/cheek 15%* | | *FRR 20% at FAR 1%* | |

- **The pretrained model is far better than pixels:** EER 36% → 5.6%.
- **Better than the paper's assumed values:** at the paper's FAR of 1%, FaceNet rejects only 6.4% of real users, against the paper's 20%. At the paper's FRR of 20%, it would accept just 0.03% of impostors. The EER (5.6%) is a bit below the paper's best single face feature (lip, 6.8%).
- **But below the published result for this model:** facenet-pytorch reports **99.65%** LFW accuracy for these weights; we got 96.23%. The likely cause is **face selection**: many LFW photos show several people, and run 1 took the **largest** face, which is sometimes the wrong person. facenet-pytorch's own LFW evaluation picks the face that is large **and central** (`center_weighted_size`). That is now the default (`--selection largest` reproduces run 1). Run 2 confirmed this cause (below).
- **Fast and light:** 7,701 photos in about a minute on the GPU, so Stage 3's degraded re-runs (darkened or blurred photos) will be cheap.

**GPU usage during face run 1:**

| Metric | Value |
|---|---|
| GPU | NVIDIA L4 |
| Active duration | 1.1 min |
| GPU utilization | average 16%, peak 29% |
| GPU memory used (peak) | 904 MiB of 23,034 MiB |
| Power draw | average 36.6 W, peak 42.4 W |
| Energy used (approx.) | 0.7 Wh |
| Max temperature | 56 °C |

The GPU was mostly waiting: reading the JPEG files and running MTCNN face detection take most of the time, not the embedding model.

**Run 2 on LFW (2026-12-01, MTCNN picks the large and central face; the default from now on):** same 6,000 pairs; a face was found in 100% of the images. Run 1's files are kept as `results/face_*_run1_largest.*`.

| Verifier | EER | LFW accuracy (10-fold) | FRR when FAR = 1% | FAR when FRR = 20% |
|---|---|---|---|---|
| Baseline (32×32 pixels, no learning) | 35.60% | 64.10% ± 1.74% | 92.17% | 54.00% |
| FaceNet, run 1 (largest face) | 5.60% | 96.23% ± 0.89% | 6.40% | 0.03% |
| **FaceNet, run 2 (large and central face)** | **0.67%** | **99.33% ± 0.30%** | **0.53%** | **0.00%** |
| *Paper, Table I (from literature)* | *lip 6.8%, texture 10%, brow/cheek 15%* | | *FRR 20% at FAR 1%* | |

- **Face selection was the problem:** choosing the central face cut the EER from 5.60% to **0.67%** (8× lower). In run 1, the model was often comparing the wrong person in group photos.
- **Close to the published result:** LFW accuracy 99.33% vs 99.65% reported by facenet-pytorch for these weights. The small rest of the gap is likely due to evaluation details (alignment, distance measure).
- **Much better than the paper's assumed face values:** at the paper's FAR of 1%, only **0.53%** of real users are rejected, against the paper's 20%. The EER of 0.67% is about 10× lower than the paper's best face feature (lip, 6.8%). The score chart (`results/face_scores.png`) shows the two groups almost completely separated, with the EER threshold at a cosine similarity of about 0.4.
- **Caveat** (as above): some LFW people may be in VGGFace2, so this is a best case. LFW photos are also mostly well lit and frontal. **Stage 3 will show how quickly this drops in bad light or with blur**, which is exactly what the adaptive selector needs to know.

**GPU usage during face run 2:** 1.1 min, utilization average 16% / peak 27%, 904 MiB peak memory, 35.5 W average power, 0.6 Wh, 56 °C maximum. Almost identical to run 1.

### Stage 2: Voice verifier (pretrained, evaluation only: EER 1.38%)

**Approach:** no training. Pretrained speaker models are measured on the 10 held-out test speakers (300 clips, 8,700 pairs: 4,350 same speaker, 4,350 different speakers).
- **Training-data overlap:** all 30 mini VoxCeleb speakers come from VoxCeleb1's development set (IDs like `id10659`). The most common pretrained model, SpeechBrain ECAPA, was trained on VoxCeleb1 + VoxCeleb2, so it has **already heard our test speakers**.
- **Main model: WeSpeaker ResNet34** (Wang et al., ICASSP 2023), trained on **VoxCeleb2 dev only** (5,994 speakers). VoxCeleb2's speakers do not overlap with VoxCeleb1's, so this model has **never heard our test speakers**: a fair test. Its published EER on the standard VoxCeleb1-O test is 0.72–0.87%. It runs through ONNX Runtime on 80-dim log-mel features.
- **Comparison: SpeechBrain ECAPA-TDNN** (VoxCeleb1+2). Shows how much having heard the test speakers in training inflates the result.
- **Baseline (no learning):** mean and spread of each clip's log-mel spectrum.
- **Paper's Table I voice values:** FAR 2%, FRR 10%, crossover 6% (pitch and formant features).
- **Caveat:** only 10 test speakers, so the result is a first estimate.
- Model revisions are pinned, as with the datasets.

```bash
uv pip install onnxruntime
python scripts/evaluate_voice.py               # writes results/voice_results.{md,json} and voice_scores.png
```

**Run on the server (2026-12-01):** 8,700 pairs (4,350 same speaker) from 300 clips of 10 test speakers; 37 minutes of audio, clips 4–46 s.

| Verifier | EER | FRR when FAR = 2% | FAR when FRR = 10% |
|---|---|---|---|
| Baseline (log-mel statistics, no learning) | 35.95% | 83.38% | 75.79% |
| **WeSpeaker ResNet34 (VoxCeleb2 only: never heard these speakers)** | **1.38%** | **1.33%** | **0.00%** |
| ECAPA-TDNN (VoxCeleb1+2: these speakers were in its training data) | 1.31% | 1.31% | 0.00% |
| *Paper, Table I (from literature)* | *crossover 6%* | *FAR 2%, FRR 10%* | |

- **The fair model is excellent:** EER 1.38% on speakers it has never heard, about 4× lower than the paper's crossover of 6%. At the paper's FAR of 2%, only 1.33% of real users are rejected, against the paper's 10%.
- **The training-data overlap barely mattered:** ECAPA, which had heard these speakers, is only 0.07 points better (1.31%). Speaker models learn general voice features, not a memory of particular people, so the overlap worry turned out small. Using the clean model still keeps the result defensible.
- **Close to the published result:** WeSpeaker reports 0.72–0.87% on the standard VoxCeleb1-O test; 1.38% on 10 speakers is in the same range.
- **A few genuine pairs look like strangers:** in the score chart (`results/voice_scores.png`), both models show a small bump of same-speaker pairs at a similarity of about 0. Since two different models both do this, the cause is probably a few clips themselves (background music, another person talking, or a labelling error in VoxCeleb), not the models; this is not yet checked clip by clip. These pairs account for much of the remaining error.
- **The baseline fails:** plain spectrum statistics give similarities of 0.98–1.00 for almost everyone, because the spectrum mostly reflects speech in general and the recording, not the speaker.
- **Caveats:** only 10 test speakers. VoxCeleb clips are fairly clean interview recordings; **Stage 3 will mix in real DEMAND noise (café, street, metro)** to measure how fast this drops, which the paper only states qualitatively ("may fail in a noisy environment").

**Compute:** about 35 s in total. WeSpeaker ran on the CPU (ONNX Runtime, 26 s) and ECAPA on the GPU (8 s). The GPU log caught only one sample (978 MiB, 22% utilization), so no GPU table is needed: voice evaluation is cheap enough for Stage 3's many noisy re-runs.

### Stage 3: Degradation curves ✅

**Goal:** measure how each verifier's error grows as conditions get worse. This replaces the paper's hand-made T-matrix with measured numbers. **Only the login sample is degraded:** users enrol once in good conditions, then log in wherever they are.

**Face** (`scripts/degrade_face.py`, LFW's 6,000 pairs, pretrained FaceNet):
- **Low light:** the scene at 1000, 300, 100, 30, 10, 3 and 1 lux. A phone brightens dark pictures automatically, so they come out **noisy** rather than black. This is simulated with a simple camera model: photon (shot) noise plus sensor read noise, in linear light, then brightened back. LFW photos are treated as a 300-lux scene (typical office). The lux axis is approximate, since it depends on the assumed sensor values (in `src/degrade.py`).
- **Motion blur:** horizontal blur of 3–25 pixels (on 250-pixel photos), standing in for a moving phone or a walking user.
- **Measured per condition:** EER, FRR at the paper's FAR of 1%, and how often MTCNN still finds a face.
- It also saves one example photo under each condition, for slides and the website.

**Voice** (`scripts/degrade_voice.py`, 8,700 voice test pairs, WeSpeaker):
- **Background noise:** real DEMAND recordings (the test part) from all **17 environments** (kitchen, office, cafeteria, restaurant, station, traffic, bus, metro, …), mixed into the login clip at SNR 30, 20, 10, 5, 0 and −5 dB.
- **Fair comparison:** each login clip keeps the same noise recording at every level, so only the loudness changes.
- **Link to the paper's 60 dB limit:** SNR is converted to an approximate ambient noise level assuming speech reaches the phone at 65 dB, so SNR 5 dB ≈ 60 dB of ambient noise.

**Keystroke:** not affected by light or noise. Walking probably affects typing, but there is no public data for it, so keystroke stays context-independent for now.

**Fix found while testing:** facenet-pytorch's face selection crashes with numpy 2 when only some photos in a batch contain a face, which happens in dark photos. Detection stays batched, but the face is now chosen photo by photo. Results are the same.

```bash
python scripts/degrade_face.py      # ~13 conditions x ~1.5 min on the L4
python scripts/degrade_voice.py     # 17 environments x 6 levels, ~45 min (WeSpeaker on CPU)
```

**Face results (2026-12-01):** 6,000 LFW pairs; 4,576 login photos degraded per condition.

| Login photo | EER | FRR when FAR = 1% | Face found |
|---|---|---|---|
| Original | 0.67% | 0.53% | 100% |
| 1000 lux | 0.70% | 0.53% | 100% |
| 300 lux (reference) | 0.67% | 0.57% | 100% |
| 100 lux | 0.70% | 0.50% | 100% |
| 30 lux | 0.87% | 0.80% | 100% |
| 10 lux | 1.93% | 3.00% | 100% |
| 3 lux | 13.90% | 36.27% | 99.32% |
| 1 lux | **47.67%** (chance) | 98.43% | **39.88%** |
| Motion blur 3 px | 0.70% | 0.57% | 100% |
| Motion blur 6 px | 0.97% | 0.87% | 100% |
| Motion blur 10 px | 1.80% | 2.70% | 100% |
| Motion blur 15 px | 4.70% | 12.87% | 99.89% |
| Motion blur 25 px | 12.27% | 48.07% | 96.90% |

- **The paper's 100–1000 lux rule is too strict:** the error stays flat from 1000 down to **30 lux** (EER 0.7–0.9%) and only roughly triples at 10 lux (1.9%). Face is still usable in a dim room.
- **There is a sharp cliff below 10 lux:** at 3 lux, EER jumps to 14% and a third of real users are rejected at FAR 1%; at 1 lux, the verifier is at chance (48%) and **MTCNN cannot even find a face in 60% of the photos**. So face should be switched off below about 10 lux, not 100.
- **The failure mode changes:** at 3 lux faces are still found (99%) but recognised wrongly, because the noise hides identity details. At 1 lux detection itself fails. A real system can use "no face found" as a free signal to fall back to another factor.
- **Motion blur hurts gradually:** small blur (≤ 6 px, a slightly shaky hand) barely matters. 15 px (walking) raises EER 7× to 4.7%, and 25 px to 12%. Unlike low light, faces are still found, so the model is fooled rather than blinded. This supports the paper's rule that face needs a still user, now with numbers.
- **Example photos:** `results/degradation_face_examples.png` shows one login photo under every condition (useful for slides and the website). The chart is `results/degradation_face.png`.
- **Caveat:** the lux axis depends on the assumed camera values (sensor noise model in `src/degrade.py`): a better phone camera would shift the cliff to darker scenes. The *shape* (flat, then a sharp cliff) is the robust finding.

**Voice results (2026-12-01):** 8,700 pairs; the 300 login clips get real DEMAND noise; 17 environments × 6 levels = 102 conditions. Without noise: EER 1.38%. Ambient dB assumes speech at 65 dB.

| EER | SNR 30 (~35 dB) | 20 (~45 dB) | 10 (~55 dB) | 5 (~60 dB) | 0 (~65 dB) | −5 (~70 dB) |
|---|---|---|---|---|---|---|
| **Average of 17 environments** | 1.38% | 1.38% | 1.44% | **1.59%** | 2.14% | **4.07%** |
| Restaurant (worst) | 1.40% | 1.38% | 1.77% | 2.69% | 5.31% | **14.48%** |
| Meeting room | 1.38% | 1.38% | 1.43% | 1.70% | 2.90% | 8.92% |
| Cafeteria | 1.38% | 1.38% | 1.43% | 1.61% | 3.08% | 8.07% |
| River | 1.40% | 1.40% | 1.47% | 1.89% | 3.06% | 6.94% |
| Park | 1.38% | 1.40% | 1.54% | 1.86% | 2.78% | 4.53% |
| Metro | 1.38% | 1.40% | 1.43% | 1.49% | 2.05% | 4.09% |
| Train station | 1.38% | 1.40% | 1.43% | 1.61% | 2.11% | 3.91% |
| Public square | 1.38% | 1.38% | 1.38% | 1.43% | 1.68% | 2.71% |
| Traffic | 1.38% | 1.40% | 1.40% | 1.40% | 1.77% | 2.55% |
| Kitchen | 1.38% | 1.38% | 1.45% | 1.52% | 1.63% | 1.98% |
| Living room | 1.38% | 1.38% | 1.40% | 1.45% | 1.59% | 1.95% |
| Sports field | 1.38% | 1.40% | 1.40% | 1.40% | 1.47% | 1.70% |
| Bus | 1.38% | 1.36% | 1.38% | 1.38% | 1.43% | 1.61% |
| Hallway | 1.38% | 1.36% | 1.38% | 1.38% | 1.40% | 1.54% |
| Laundry room | 1.38% | 1.38% | 1.38% | 1.38% | 1.38% | 1.40% |
| Office | 1.38% | 1.38% | 1.38% | 1.40% | 1.40% | 1.40% |
| Car | 1.38% | 1.36% | 1.38% | 1.38% | 1.38% | 1.38% |

- **The kind of noise matters more than its loudness:** at the same 70 dB, a car or office leaves voice untouched (1.4%), while a restaurant raises EER 10× (14.5%). The worst environments are full of **other people talking** (restaurant, cafeteria, meeting room): babble sounds like speech, so it confuses a speaker model. Steady machine-like noise (car, bus, laundry, office hum) is easy to ignore.
- **The paper's 60 dB limit is about right on average, but too blunt:** up to 60 dB, the average EER barely moves (1.38% → 1.59%), and even the worst case (restaurant, 2.7%) stays usable. Above 60 dB, babble environments degrade quickly while steady ones stay fine. A better rule depends on **noise type + level**, not level alone.
- **Even in noise, modern voice beats the paper's assumption:** the average at 70 dB (4.07%) is still below the paper's crossover of 6% for clean conditions.
- **For the adaptive selector:** a noise classifier (or simply measuring whether the background contains speech) would let the system keep voice in a loud car but drop it in a busy restaurant.
- Chart: `results/degradation_voice.png` (EER vs ambient dB, one line per environment category, with the paper's 60 dB limit).

**Compute (face and voice ran in parallel, 2026-12-01):** face took ~25 min on the GPU (13 conditions, ~1–3 min each; low-light conditions are slower because the noise is generated on the CPU). Voice took ~55 min, mostly on the CPU (WeSpeaker via ONNX Runtime; ~43 s per condition while face was running, ~24 s afterwards). GPU log over the whole run: 25.9 min active, utilization average 7% / peak 79%, 920 MiB peak memory, average 36.9 W, **15.9 Wh**, 78 °C maximum.

**Summary: the measured "T-matrix".** Instead of the paper's guessed preferences, we now have measured error curves:
- **Face** depends on **light** (fine down to ~30 lux, unusable below ~3 lux) and **motion** (EER ×7 at walking-level blur).
- **Voice** depends on **noise type and level** (fine up to ~60 dB; babble above 60 dB is the problem).
- **Keystroke** is unaffected by light and noise.

These curves become the trust values in Stage 5.

### Stage 4: Context sensing ✅ (motion 98%; noise type: babble detectable, 66.5% on unseen environments)

**Goal:** let the phone tell which situation the user is in, so Stage 6 can switch factors on and off. **Light (lux) and noise level (dB) need no model**: phones measure them directly with the light sensor and the microphone. Two things do need one, and Stage 3 showed why:

**1. Motion: moving vs still** (`scripts/train_context.py`, smartphone IMU data):
- **Why:** walking-level motion blur raised face EER 7×.
- **Data:** 8 users, 79 labelled segments (walking, upstairs, downstairs, sitting, standing), accelerometer + gyroscope at 50 Hz, cut into 2.56-second windows with 50% overlap (standard in activity recognition).
- **Features:** 72 features: statistics per axis and of the total, jerk, and the dominant rhythm (e.g. ~2 steps per second).
- **Classifier:** a random forest.
- **Tested leave-one-user-out:** train on 7 people, test on the 8th, so the result holds for new people.
- **Compared with:** a simple rule (moving if the acceleration varies more than a threshold). Also reports the 5-activity accuracy.

**2. Noise type: does this background hurt voice?** (DEMAND clips):
- **Why:** at the same 70 dB, a car left voice untouched but a restaurant raised EER 10×.
- **Label from Stage 3's measurements:** an environment counts as harmful if voice EER at SNR 0 dB reached 2.5%. That is expected to be restaurant, cafeteria, river, meeting room and park.
- **Features (68):** loudness-independent, since the level is measured separately:
  - the shape of the log-mel spectrum
  - spectral flatness and flux
  - **speech rhythm**: how much the speech-band energy pulses at 2–8 Hz, the syllable rate of human speech
- **Tested two ways:**
  - **time split:** the same environments, later recordings
  - **leave-one-environment-out:** the tested environment was never seen in training, so this shows whether the model learned *what kind of sound* hurts voice

**Outputs:** `results/context_results.{md,json}`, a per-environment chart (`results/context_noise.png`), and the final models `models/context_{motion,noise}.joblib` for Stage 6 and the website.

```bash
python scripts/train_context.py      # CPU, about a minute; needs results/degradation_voice.json from Stage 3
```

**Run 1 (2026-12-01, server CPU, 58 s):**

*Motion: moving vs still* (3,289 windows from 8 users; leave-one-user-out):

| Classifier | Accuracy | Moving recall | Still recall |
|---|---|---|---|
| **Random forest (72 features)** | **97.96%** | 98.21% | 97.61% |
| Rule: acceleration variation > threshold | 97.57% | 96.46% | 99.18% |

- **Motion detection is solved:** 98% on people the model has never seen; every user is between 95.3% and 99.8%.
- **A one-line rule is almost as good** (97.6%): "moving if the total acceleration varies more than a threshold". A phone could run this with no model at all, so motion is cheap and reliable context.
- **Five activities:** 94.44%. Sitting is almost never confused; the errors are between walking, upstairs and downstairs, which doesn't matter here (all are "moving").

*Noise type: hurts voice or not* (1,275 DEMAND clips; harmful = park, river, meeting room, cafeteria, restaurant):

| Test | Accuracy | Balanced accuracy | Harmful recall | Harmless recall |
|---|---|---|---|---|
| Time split (same environments, later recordings) | 99.47% | 99.09% | 98.18% | 100% |
| **Leave-one-environment-out (unseen environment)** | 64.78% | **49.00% (chance)** | 10.67% | 87.33% |

- **The model memorized environments instead of learning what hurts voice.** On later recordings of the same 17 places it is almost perfect (99.5%), but on a place it has never heard it is **at chance** (balanced accuracy 49%). For example, an unseen cafeteria is called harmful only 3% of the time, while an unseen kitchen is called harmful 81% of the time.
- **Why:**
  - Only 5 harmful environments, and they sound very different: babble (restaurant, cafeteria, meeting room) and broadband water and wind noise (river, park). There is no single sound pattern for the model to learn from so few examples.
  - The hand-made "speech rhythm" feature did not help either: crowd babble from many people blurs into a steady murmur without clear syllable pulses.
- **This is a useful honest result:** the time-split score alone would have looked perfect. Only the unseen-environment test reveals the problem, and that is the realistic case, since users go to places that are not in DEMAND.
- **Run 2 (below):** use a **pretrained audio-event model** (trained on AudioSet, 2 million clips with labels such as "speech", "babble", "crowd", "water", "wind") to describe each clip, and train only a small classifier on top. Such a model already knows what speech babble and running water sound like, so it should generalize to unseen environments. It will be judged by the same leave-one-environment-out test.

**Run 2 (2026-12-01, server, 2 min 17 s; run 1's files kept as `results/context_*_run1_handmade.*`):** AST (Audio Spectrogram Transformer, Gong et al. 2021), fine-tuned on AudioSet, pinned revision. The main variant was **chosen before seeing results** (AudioSet class probabilities + logistic regression), so the headline is not cherry-picked. Balanced accuracy: 50% = chance.

| Features | Same places (time split) | **Unseen environment** | Harmful recall (unseen) | Harmless recall (unseen) |
|---|---|---|---|---|
| Hand-made + random forest (run 1) | 99.09% | 49.00% | 10.67% | 87.33% |
| **AudioSet class probabilities + logistic regression (main)** | 98.60% | **66.50%** | 53.33% | 79.67% |
| AudioSet embedding + logistic regression | 98.98% | 66.67% | 52.00% | 81.33% |
| AudioSet sound groups only (2 numbers: babble, water/wind) | 77.84% | 69.74% | 65.60% | 73.89% |

Per environment (share of clips called "hurts voice" when that environment was never seen; main variant), with what AST hears:

| Environment | Voice EER at SNR 0 dB | Hurts voice? | Predicted (unseen) | AST "babble" score | Top AudioSet sounds |
|---|---|---|---|---|---|
| restaurant | 5.31% | yes | **92%** | 0.54 | Speech, Music, Chink/clink |
| cafeteria | 3.08% | yes | **99%** | 0.57 | Speech, Music, Chink/clink |
| river | 3.06% | yes | 0% | 0.01 | Rustling leaves, Silence, White noise |
| meeting room | 2.90% | yes | **76%** | 0.61 | Speech, Male speech |
| park | 2.78% | yes | 0% | 0.27 | Speech, Animal, Environmental noise |
| train station | 2.11% | no | 25% | 0.13 | Speech, Vehicle, Sliding door |
| metro | 2.05% | no | 5% | 0.37 | Speech, Vehicle, Siren |
| public square | 1.68% | no | 76% | 0.59 | Speech, Clip-clop, Animal |
| kitchen | 1.63% | no | 33% | 0.03 | Dishes/pots, Cutlery |
| sports field | 1.47% | no | 95% | 0.03 | Animal, Environmental noise, Bird |
| bus | 1.43% | no | 1% | 0.56 | Speech, Vehicle, Music |
| car, office, hallway, laundry, living room, traffic | 1.38–1.77% | no | 0–5% | ≤ 0.09 | Vehicle / Tick / Silence / Music |

- **The pretrained model helps clearly:** on unseen environments, balanced accuracy rises from chance (49%) to **66.5%**. All three **babble environments** (restaurant, cafeteria, meeting room) are now caught 76–99% of the time even though none was seen in training, because AST recognises "Speech" in them.
- **But "speech in the background" is not the whole story:**
  - *Missed:* the river is heard as "rustling leaves" and "white noise", not water, and the park is missed too. Water/wind noise hurts voice for a different reason (broadband hiss), and with only 2 such examples nothing can be learned about it.
  - *False alarms:* the public square and the bus also contain speech (AST babble score 0.56–0.59) but did **not** hurt voice in Stage 3. There, the voices are probably fewer, farther away, or covered by engine noise.
- **Why it cannot get much better with this data:** whether a place "hurts voice" was decided by one cut-off (2.5% EER) over only 17 places, 5 of them harmful. Several harmless places sit just below it (train station 2.11%, metro 2.05%), so the yes/no label itself is shaky.
- **What we keep for the adaptive system:** a yes/no "harmful place" classifier is too coarse. Instead, **Stage 5 will use AST's continuous babble score directly, together with the measured noise level**, to predict voice EER (102 measured points from Stage 3: 17 environments × 6 levels). That uses the data better than a 17-example classification, and it degrades gracefully: in a quiet place a high babble score barely matters.

### Stage 5: Learned trust function ✅

**Idea:** the paper scores a factor as *preference(device, network) × (1 − EER)*, with one fixed EER per factor from the literature. We keep the paper's device/network preferences (no data exists for those) but replace the fixed EER with **the EER we measured for the current situation**:

| Factor | EER depends on | Source |
|---|---|---|
| Face | light (lux) and motion (walking = 15 px blur) | Stage 3 curves, interpolated |
| Voice | noise level (dB) and AudioSet babble score | Stage 3 + 4, small fitted model |
| Keystroke | number of enrolled sentences | Stage 2 enrolment curve |

- `src/trust.py` holds the trust function (numpy only); `scripts/fit_trust.py` builds it from the Stage 2–4 result files in seconds.
- Everything goes into `results/trust_model.json`, which Stage 6 and the website will read. The script also writes `results/trust_table.md` and `results/trust_curves.png`.
- Fitted on 2026-12-01 on the laptop from the server's result files (JSON numbers only, no datasets).

**Finding 1: the paper's (1 − EER) scaling is too forgiving, so we use Youden's index (1 − 2·EER) instead.** With the paper's formula, a verifier that is no better than a coin flip (EER 50%) still keeps half its trust. Youden's index (sensitivity + specificity − 1 at the EER point) is 1 for a perfect verifier and 0 for a coin flip. For good conditions the two are almost identical; they differ exactly where it matters:

| Face, phone on Wi-Fi | EER | Paper scaling (1 − EER) | **Youden (1 − 2·EER)** |
|---|---|---|---|
| Office (300 lux) | 0.7% | 1.56 | 1.55 |
| Dim room (10 lux) | 1.9% | 1.54 | 1.51 |
| Night (3 lux) | 13.9% | 1.35 | 1.13 |
| Almost dark (1 lux) | 47.7% | 0.82 | **0.07** |

**Finding 2: the paper's hard rules switch off factors that work, and the learned trust keeps them.** Trust per situation (phone on Wi-Fi; 0.00 = excluded by the paper's rules):

| Situation | Face: paper → learned | Voice: paper → learned | Keystroke: paper → learned |
|---|---|---|---|
| Office desk (300 lux, 40 dB) | 1.46 → 1.55 | 1.41 → 1.46 | 1.32 → 1.29 |
| Dim living room (30 lux) | **0.00 → 1.54** | 1.41 → 1.46 | 1.32 → 1.29 |
| Bedroom at night (5 lux) | 0.00 → 1.29 (EER 8.8%) | 1.41 → 1.46 | 1.32 → 1.29 |
| Walking along a street (65 dB) | 0.00 → 1.42 (EER 4.7%) | **0.00 → 1.45** | 1.32 → 1.29 |
| Passenger in a car (70 dB, steady) | 1.46 → 1.55 | **0.00 → 1.43** | 1.32 → 1.29 |
| Busy cafeteria (62 dB, babble) | 1.46 → 1.55 | **0.00 → 1.44** | 1.32 → 1.29 |
| Loud restaurant (70 dB, babble) | 1.46 → 1.54 | 0.00 → 1.34 (EER 5.2%) | 1.32 → 1.29 |

- The paper's rules zero out face in a dim room (30 lux) and voice in a car or at 62 dB, although Stage 3 showed both still work well (EER ≤ 2.2%).
- **Where conditions really are bad,** the learned trust drops in proportion to the measured error rather than to zero: night-time face, walking face, and restaurant voice.
- **Keystroke** is slightly lower than the paper (our measured 2.3% with 5 enrolled sentences vs the paper's 1.8%). It rises with more enrolment (4.1% EER with 1 sentence, 2.0% with 10).

**Finding 3: the babble score helps a little in predicting voice EER.** Leave-one-environment-out: predict a whole unseen environment's voice EER curve (6 noise levels) from its level and AudioSet scores. Mean absolute error in percentage points:

| Voice EER model | All levels | Noise ≥ 65 dB | Worst environment |
|---|---|---|---|
| Noise level only (like the paper's dB rule) | 0.61 | 1.66 | restaurant |
| **Noise level + babble score (main, chosen in advance)** | **0.55** | **1.50** | restaurant |
| Noise level + babble + water/wind | 0.58 | 1.58 | restaurant |

- **Babble improves prediction by about 10%**, and mainly at loud levels where it matters. The water/wind score does not help (only 2 such environments).
- **The restaurant remains hard to predict:** the model says 5.2% at 70 dB, while Stage 3 measured 14.5%. The bus and public square also contain speech but stayed harmless, which pulls the babble effect down. More noise environments would be needed to separate these cases.

**Assumptions to state in the report:**
- The device/network preferences are the paper's (no data).
- Walking = 15 px of motion blur.
- The lux axis comes from the camera model in Stage 3.
- Speech is assumed to reach the phone at 65 dB.

### Stage 6: Adaptive selector on real numbers ✅

**Setup** (`src/selector.py`, `scripts/evaluate_selector.py`):
- **Same selector logic as the Step 1 demo and the paper:**
  - a set must reach trust 2.5
  - fewer factors are better
  - never repeat the previous set
  - pick at random among near-best sets
- **Factors:** face, voice and keystroke (measured) and fingerprint (paper's 2% EER; no public data).
- **Strategies compared:**
  - **ours:** learned trust (Stage 5) + a **usability guard**: use a factor only if its predicted EER ≤ 5%. This is the data-driven version of the paper's hard rules, and the 5% was fixed before evaluation (about the paper's own face-lip EER).
  - learned trust without the guard
  - the **paper's method** (Table II trust + hard rules: 100–1000 lux, ≤ 60 dB, user still)
  - optimal (static)
  - random
- **Simulation:** 2,000 sessions × 8 logins = **16,000 logins** in random situations:
  - device and network
  - light 1–2000 lux
  - walking
  - one of the 17 DEMAND environments at a Stage 3 noise level
  - 1–10 enrolled keystroke sentences
- **Scored with the error rates measured for that exact situation:**
  - genuine user gets in = ∏(1 − EER)
  - zero-effort impostor gets in = ∏ EER (each verifier at its EER threshold, factors independent)
- **Our method cannot cheat on voice:** it only sees the noise level + AudioSet babble score and predicts voice EER with the Stage 5 model, while the outcome uses Stage 3's actual measurement for that environment.

**Results** (recalculated 2026-12-24 with the final keystroke model; seeds 0–3 change genuine acceptance of ours and the paper's method by at most 0.05 points):

| Strategy | Genuine user gets in | Impostor gets in | Factors per login | Used a failing factor (EER ≥ 20%) | Same set twice in a row | No set reaches trust 2.5 | Only a repeat reaches 2.5 |
|---|---|---|---|---|---|---|---|
| **Ours: learned trust + 5% guard** | 95.08% | 0.0102% | 2.63 | 0.0% | 1.1% | 0.1% | 1.1% |
| Learned trust, no guard | 94.04% | 0.0098% | 2.67 | 1.6% | 0.3% | 0.0% | 0.3% |
| Paper's method (Table II + hard rules) | 95.53% | 0.0249% | 2.38 | 0.0% | 11.2% | 9.9% | 7.3% |
| Optimal (static) | 93.61% | 0.0129% | 2.75 | 2.2% | 48.7% | n/a | n/a |
| Random | 94.78% | 0.0666% | 2.00 | 2.9% | 13.9% | n/a | n/a |

Genuine user gets in / impostor gets in, by situation:

| Strategy | Good conditions | Dim (10–100 lux) | Dark (< 10 lux) | Loud (≥ 65 dB) | Walking |
|---|---|---|---|---|---|
| **Ours** | 96.0% / 0.009% | 95.1% / 0.010% | 94.7% / 0.017% | 94.6% / 0.013% | 92.7% / 0.004% |
| Paper's method | 95.8% / 0.011% | 95.3% / 0.032% | 95.2% / 0.033% | 95.6% / 0.036% | 95.4% / 0.053% |
| Random | 96.7% / 0.027% | 96.0% / 0.041% | 87.4% / 0.226% | 94.2% / 0.084% | 93.2% / 0.102% |

- **Almost the same convenience, 2.5× fewer impostors than the paper's method.** Genuine users get in slightly less often (95.1% vs 95.5%), and impostors get in 2.5× less often (0.010% vs 0.025%).
- **The paper's method often cannot meet its own trust requirement:** in **9.9%** of logins its hard rules exclude so many factors that *no* set reaches trust 2.5, and it must fall back to a weaker set (ours: 0.1%). In another 7.3%, only the previous set would reach it, so it has to repeat itself (ours: 1.1%). This is where its security gap comes from. When walking, it lets impostors in 13× more often than ours (0.053% vs 0.004%): it switches off face and voice entirely, while we keep them with a lower, measured trust.
- **The guard matters:** without it, learned trust still picks a badly degraded factor 1.6% of the time (face in the dark), so genuine users get in only 94.0%; in the dark, 88.7%. With the guard, 94.7%. So the learned trust decides *how much* a factor counts, and the guard decides *whether it can be used at all*.
- **Less predictable:** ours repeats the same set only 1.1% of the time (paper 11.2%, static 48.7%), which makes it harder for an attacker to prepare for the next check.
- **Cost:** ours uses slightly more factors per login (2.63 vs 2.38), because it actually reaches the required trust instead of falling back.
- **The demo's 8 scenarios** with measured numbers are in `results/selector_results.md`. For example, in the "dark room" (50 lux), the paper skips face, but ours uses it (EER 0.8%). When walking outside, the paper's set stays below trust 2.5, while ours reaches it with face + voice + fingerprint.

**Limitations to state:**
- Impostors are zero-effort: no spoofing or replay attacks.
- Factors are assumed independent.
- The fingerprint values are the paper's.
- The situations are drawn from assumed probabilities.
- Device/network preferences are the paper's.

### Website ✅ (first version, 2026-12-01)

A single self-contained page (`website/`), built from the result files by `python scripts/build_website.py`. Rerun that script whenever results change. It needs no server: open `website/index.html` in a browser, or serve the `website/` folder with GitHub Pages. A copy is published privately on claude.ai (shareable from the page's Share menu).

**Hosted on the project server (2026-12-01): http://35.253.40.7/**
- nginx on `kronk` (Google Cloud VM) serves `/var/www/adaptive-mfa`; config in `/etc/nginx/sites-available/adaptive-mfa`. nginx starts automatically after a reboot.
- The Google Cloud firewall already allowed web traffic on port 80; no firewall change was made (the VM's account cannot change firewall rules anyway).
- **Update after new results:** `bash scripts/deploy_website.sh` on the laptop (rebuilds the page and copies it to the server).
- **Limits:**
  - Plain HTTP on a bare IP (no domain, so no HTTPS certificate): browsers show "Not secure". The page sends no data, so this is cosmetic.
  - The site is only up while the VM runs.
  - If the VM's external IP is ephemeral (not reserved), it can change when the VM is stopped and started; we could not check this (no permission to list addresses).

**Sections:**
- **Live simulator:**
  - choose device, network, light (1–2000 lux), noise level, kind of background sound (the 17 DEMAND places), walking, and enrolled typing samples, or click a preset (office desk, dim living room, bedroom at night, walking down a street, car passenger, loud restaurant)
  - the page shows which checks **our method** and **the paper's method** ask for, their trust against the 2.5 target, and the estimated chance that a real user or an impostor gets in
  - "Next login" shows that neither repeats the previous set
  - the simulator is a JavaScript port of `src/trust.py` and `src/selector.py`, checked to give the same numbers as the Python code
- **Results:** Stage 2 accuracy table and enrolment curve; Stage 3 light, blur and voice-noise charts (voice as a colour-coded table of 17 places × 6 levels); Stage 4 context-sensing table; Stage 5 trust curves (learned vs the paper's on/off rules); Stage 6 strategy comparison.
- **Method:** the six stages, and the limitations.

**Fix found while building it:** the Stage 6 column "could not reach trust 2.5" mixed two cases. It now reports them separately: *no set at all* reaches 2.5 (paper's method 9.9%, ours 1.0%), and *only a repeat of the previous set* does (paper 7.3%, ours 3.1%).

### Live typing challenge (2026-12-10)

The website's opening section is now interactive. Audience members **enrol** by typing 5 short sentences, **log in as themselves**, then try to **impersonate** someone else in the room. The trained keystroke model (Stage 2, run 5 since 2026-12-24) decides each attempt live, with the measured threshold for 5 enrolled sentences (similarity 0.447, EER 2.30%).
- **Live meter:** a similarity bar updates while you type.
- **"This room, live" panel:** owners and impostors let in, next to the rates measured on 2,000 typists, plus a leaderboard of who fooled the model and the closest misses.

**How it works:**
- **Browser:** records each key's code, press time and release time.
- **Server:** `src/typing_service.py` turns these into exactly the Aalto features. The definitions were verified on the data: key code ÷ 255; hold = release − press; gap = press − previous release (−hold for the first key); press-latency = hold of the previous key + gap; release-latency = gap + hold.
- **API:** `scripts/serve_typing_api.py` (Python standard library, no extra packages), behind nginx at `/api/`, as the systemd service `typing-api` (see `deploy/README.md`).

**Privacy:** only 128-number embeddings are kept, never the keys typed. Everything lives in memory and expires after 12 hours. Users can delete their own profile, and the presenter can reset the room.

**Verified:**
- **Same input as training:** for a real Aalto sentence replayed as browser events, the service computes exactly the same model input as the training pipeline (difference 0.0, embedding similarity 1.0).
- **Same accuracy:** 100 real Aalto test typists replayed through the live API (5 sentences enrolled, 5 own + 5 impostor logins each) gave owners accepted **95.8%** and impostors accepted **3.8%**, consistent with the offline 97.2% / 2.8%.
- **Real browser test:** the full flow (enrol → log in → impersonate) works in a browser with real key events.
- **7 new tests.**

**Finding (fixed on 2026-12-24, see runs 4 and 5): the keystroke model of runs 1-3 ignores which keys are pressed.** The Hugging Face copy of Aalto already stores key codes ÷ 255, and `src/keystroke_data._to_array` divides by 255 again, so the key-code feature is almost constant (~0.001) and the model learned from **timing only**. It still reached EER 4.69% (2.49% with enrolment); TypeNet uses key codes too, so fixing the double scaling and retraining (~26 min on the L4) might improve it. The live challenge reproduces the trained behaviour exactly, so it stays correct either way.

### Website v2: Vue front end + Go back end (2026-12-10)

The website was rebuilt as a **Vue 3** app (`web/`, built with Vite) served by a **Go** server (`server/`), with a colourful, more playful design. Every authentication factor has its own colour, and so does each method (ours mint, the paper's pink).

**Sections:**
- **Hero:** factor icons orbiting a lock; the headline numbers count up.
- **Typing arena:**
  - enrol, log in, impersonate
  - a live **rhythm strip** (each key drawn as a bar from press to release)
  - a **similarity gauge** whose needle swings while you type
  - confetti when someone gets in, and the room's live acceptance rates
  - a "fooled the model" leaderboard with name avatars
- **Situation lab:**
  - presets and controls
  - an **illustrated scene** that reacts: the room darkens with lux, sound waves grow with dB, speech bubbles appear when there are other voices, the figure walks
  - two decision cards (our method vs the paper's) with lit-up factor tiles, a trust meter, and the odds that a real user or an impostor gets in
- **Findings:** a tab per stage: accuracy cards, breaking-point charts, the voice heat grid, sensing, trust curves, and the final showdown bars.
- **How we built it:** the six stages, the limitations and the technology used.

**Back end in Go, with no Python at runtime:**
- **The trained keystroke LSTM is re-implemented in Go** (`server/model.go`) from weights exported by `scripts/export_go_model.py`.
- **The trust function and the selector are ported to Go** (`server/trust.go`, `server/selector.go`). The situation lab's decisions and the trust curves (`/api/curves`) come from Go.
- **Same API contract as the Python version:** `/api/room`, `/api/enrol`, `/api/verify`, `/api/score`, `/api/delete`, `/api/reset`, plus `/api/select`, `/api/curves` and `/api/results`.

**Verified (`go test`):**
- **Embeddings:** the Go model gives the same embeddings as PyTorch for 5 reference samples (largest difference < 0.00001).
- **Trust and selector:** EER, trust, paper trust, `can_reach` and the best set score match the Python code exactly in 60 random situations.
- **Plus:** the feature definitions, the arena rules (owner accepted, impostor rejected, profile expiry, delete token) and the full HTTP API.
- **In a browser:** all sections render, an owner login through the arena with real key events works against the Go server (gauge, rhythm strip, verdict, confetti, room counters), and nothing scrolls sideways at phone width.

**Deploy:** see `deploy/README.md`. The service `mfa-web` replaces the Python `typing-api` service on the same port.

### Planned stages

- [x] **Stage 1: Dataset preparation.**
  - [x] Inspect the candidate datasets and their licences ([results/dataset_inspection.md](results/dataset_inspection.md))
  - [x] Write the download + pair-building script ([scripts/prepare_data.py](scripts/prepare_data.py)), tested on fake data
  - [x] Set up the server (Python 3.12 via `uv`, `hf auth login`) and run `prepare_data.py` there
  - [x] Check the generated pairs and `data/MANIFEST.json` on the server
  - [x] Found that the TAU copy has only 4 of 10 scenes; replaced it with DEMAND
  - [x] Download DEMAND on the server (`--only noise`): 17 environments, 1,275 clips, 901 train / 374 test ✅
  - [x] Unused TAU files removed with the old server's raw data
  - [x] Gated datasets (full VoxCeleb): not needed
- [x] **Stage 2: Per-factor verifiers.** ✅ Measure real **EER, FAR and FRR** for each factor. Face and voice use pretrained models (evaluation only); keystroke is the only model trained here.
  - [x] Keystroke verifier code: data loader, baseline, TypeNet-style LSTM, training and evaluation scripts, tested on synthetic typists (see below)
  - [x] Train the keystroke model on the server and evaluate it on the test participants: **EER 4.09%** (run 5; run 4: 5.46%, run 3: 4.69%, run 2: 9.94%, run 1: 22.07%), baseline 26.52%
  - [x] Keystroke: more epochs + all ~78,000 participants (run 3)
  - [x] Keystroke enrolment evaluation: **EER 2.04% with 10 enrolment sentences** (2.30% with 5, 4.10% with 1)
  - [x] Face verifier on LFW (pretrained FaceNet, evaluation only): **EER 0.67%, LFW accuracy 99.33%** (run 2, central face selection; run 1 with the largest face: 5.60%)
  - [x] Voice verifier on mini VoxCeleb: **EER 1.38%** (WeSpeaker, never heard these speakers); ECAPA 1.31%; baseline 35.95%
- [x] **Stage 3: Degradation curves.** ✅ Re-evaluate each verifier under simulated conditions (darkened or blurred faces, voice mixed with real DEMAND noise such as cafeteria, street or metro at increasing levels) to learn **how EER changes with light, noise and motion**. This is the learned replacement for the paper's T-matrix.
- [x] **Stage 4: Context sensing.** ✅ Motion 98% on unseen users (a simple rule: 97.6%); noise type 66.5% on unseen environments with a pretrained AudioSet model (run 1: chance). Babble score + noise level go into Stage 5. Train a human-activity classifier (walking vs still) on the motion data. Light (lux) and noise level (dB) are measured directly from the device's sensors, so no model is needed for them. A scene classifier is optional.
- [x] **Stage 5: Learned trust function.** ✅ Convert measured accuracy into trust values per factor and per context, replacing the hard-coded Table II.
- [x] **Stage 6: Adaptive selector.** ✅ Almost the same convenience as the paper's method (95.1% vs 95.5%), 2.5× fewer impostor acceptances; no set reaches the required trust in 0.1% of logins (paper: 9.9%). Plug the learned trust function into the selector from Step 1 (same two objectives). Later: try a contextual-bandit model that learns from login outcomes.
- [x] **Stage 7: Evaluation and presentation.** ✅ Strategy comparison (Stage 6), website, and the project paper ([paper/main.pdf](paper/main.pdf), IEEE conference format, 7 pages).

### Datasets: inspection results (2026-11-17)

Full generated report: [results/dataset_inspection.md](results/dataset_inspection.md). The table below adds what was confirmed by reading file lists and dataset cards.

| Purpose | Dataset | Size | What's inside | Verdict |
|---|---|---|---|---|
| Face verification | [`marcelohaps/lfw`](https://huggingface.co/datasets/marcelohaps/lfw) | 182 MB | 13,233 face images (250×250) of 5,749 people; 1,680 people have 2+ images. Includes the official `pairs.csv` (6,000 same/different pairs in 10 folds) | ✅ **Use.** Ready-made verification pairs |
| Voice verification | [`s3prl/mini_voxceleb1`](https://huggingface.co/datasets/s3prl/mini_voxceleb1) | 228 MB | 900 `.wav` clips from 30 speakers (30 clips each), split into train / valid / test (300 each) **but all three splits contain the same 30 speakers**; the speaker ID is in the file name (`id10012-...`) | ✅ **Use.** Small enough for a laptop. Decoding audio with `datasets` needs `torchcodec` (installed with PyTorch in Stage 2) |
| Voice verification (full) | [`ProgramComputer/voxceleb`](https://huggingface.co/datasets/ProgramComputer/voxceleb) | 716 GB | VoxCeleb1 + VoxCeleb2 as zip archives | 🔒 **Gated, optional.** Needs Hugging Face login and accepting terms; only worth it on the GPU server with enough disk space |
| Keystroke dynamics | [`onepunchdimash/aalto_keystroke_features_normalized`](https://huggingface.co/datasets/onepunchdimash/aalto_keystroke_features_normalized) | 781 MB | One row per typed sentence: `participant_id`, key codes and four timing features per key (`hl`, `il`, `pl`, `rl`: hold and between-key latencies); about 15 sentences per participant; train / test splits | ✅ **Use.** Can build same/different-participant pairs |
| Keystroke dynamics (large) | [`rokset3/keystrokes136M_normalized_features`](https://huggingface.co/datasets/rokset3/keystrokes136M_normalized_features) | 781 MB | Not visible without access; same size as the Aalto dataset above, so possibly the same data | 🔒 **Gated, probably not needed** |
| Mouse dynamics | [`dishamodi/mouse-dynamics`](https://huggingface.co/datasets/dishamodi/mouse-dynamics) | 277 MB | 3,571 PNG images of mouse paths labeled only **bot** (2,616) or **human** (955); no user IDs | ❌ **Not usable for verification.** It detects bots, not users. MIT licence |
| Background noise | [`SPARCO-project/benchmark_DEMAND_noise`](https://huggingface.co/datasets/SPARCO-project/benchmark_DEMAND_noise) | 0.15 GB | 1,275 four-second clips (16 kHz, mono) from the DEMAND database: 75 per environment, 17 environments: kitchen, living room, laundry, sports field, park, river, hallway, meeting room, office, **cafeteria**, restaurant, train station, public square, traffic, bus, car, metro | ✅ **Use** as real background noise to mix into voice clips (Stage 3). Licence CC BY 4.0 or CC BY-SA 3.0, depending on the listing (see DEMAND on Zenodo) |
| ~~Noise / environment~~ | [`quinnlue/tau-urban-acoustic-scenes-2022-mobile-split5`](https://huggingface.co/datasets/quinnlue/tau-urban-acoustic-scenes-2022-mobile-split5) | 1.2 GB | Label lists name 10 scenes, but the audio covers **only 4** (airport, bus, metro, metro station) | ❌ **Replaced by DEMAND** |
| Motion | [`DiFronzo/Human_Activity_Recognition`](https://huggingface.co/datasets/DiFronzo/Human_Activity_Recognition) | 7 MB | `raw_data.zip`: accelerometer + gyroscope at 50 Hz from a Samsung Galaxy S8 in a pocket; the zip contains 8 users / 12 experiments (the README mentions 16 volunteers), with a labels file; 5 activities: walking, walking upstairs, walking downstairs, sitting, standing | ✅ **Use** for a moving-vs-still classifier. Needs unzipping and parsing the labels file |

### Known gaps
- **Fingerprint, iris and hand biometrics:** no real public datasets on Hugging Face (they are privacy-restricted and usually need signed licence agreements). The "iris" dataset on Hugging Face is the flower dataset. These factors will stay simulated with the paper's values.
- **Device and network effects:** no public dataset records the same users logging in on different devices and networks. These effects will stay simulated unless we collect our own data.
- **Licences:** LFW and VoxCeleb are for research use only, which suits a university project but not a commercial product.
- **Voice training-data overlap (solved):** mini VoxCeleb's speakers come from the VoxCeleb1 *development* set, which popular pretrained speaker models (e.g. SpeechBrain ECAPA) were trained on. The main voice model is therefore WeSpeaker ResNet34, trained on VoxCeleb2 only, which has never heard these speakers; ECAPA is kept only as a comparison. Remaining limit: only 10 test speakers. The gated full VoxCeleb1 would give more.
- **Mouse dynamics:** the only mouse dataset found is for bot detection, so mouse dynamics will stay simulated unless a per-user dataset is found.
- **Compute:** the minimal version runs on a laptop CPU; full VoxCeleb, degradation sweeps and fine-tuning will run on the L4 GPU server.
