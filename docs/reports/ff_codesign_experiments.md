# FF co-design experiments (Phases 4–5): plaintext evidence

Date: 2026-11-30. Written for: the thesis author and supervisors. **Everything here is plaintext on public MNIST; no MPC was run.** MPC-cost statements are *counted* (element counts validated
against compiler counters) or *estimated*, never measured, and are labelled so. Raw data: `results/codesign/**.json`; per-seed table `results/codesign/summary_per_seed.csv`; generated tables
`results/codesign/tables.md`; finalist report `results/codesign/finalists_report.{md,json}`. Code: `experiments/ff_codesign/` (isolated; `src/baselines/*.py` untouched).

## 1. Protocol

* **Data/seeds:** the project split (5,000 / 1,000 / 1,000; split seed 42; test = official-test positions 1000–1999), model seeds 42–46, identical batch order and initial weights for every arm of a
  paired comparison (same `seed` → same `FF` init, same DataLoader order; negatives from the same RNG stream except where the arm changes them).
* **Selection:** validation only (per-epoch checkpoint and scoring policy). **Test was evaluated once per finalist**, at the validation-selected layer-2 epoch, in separate runs (`results/codesign/finalists/`); no
  variant was chosen on a test number. Exploratory runs (`budget`, `optim`, `sgdlr`, `sgdmom`, `symba*`, `norm*`, `tuned*`, `pubneg`) never touch the test set.
* **Order of work and what was not pre-declared (honest account):** the epoch-budget and optimizer groups were planned from the ranked hypotheses; the α-grid was extended from {0.25..2} to {4, 8} and the SGD lr grid from
  0.01 to 0.07 *after* seeing that larger step sizes helped; finalist lists were fixed **before** any test value of a variant had been read, FIN10–FIN13 (lr 0.03) were added later (after the lr 0.06 instability) for robustness.
  Hence the lr and α values are validation-tuned on the same 5,000/1,000 data used for the paired tests — a mild optimism for the tuned arms that equal-footing across arms only partly removes.
* **Statistics:** per-seed values, mean, SD, min/max; paired differences with a t-interval, df = 4 (5 seeds). With n = 5 these are descriptive; no multiple-comparison correction; all seeds share one data split, so seed
  variance is initialization/order variance, not sampling variance of the dataset.
* **F0:** baseline reproduced (`F0_parity.json`; seed 42 val 62.0 / test 62.7, seed 43 57.6 / 55.5, losses identical to the Secure-FF reference).

## 2. Experiment matrix and verdicts

| Exp | Single change vs baseline (SGD 0.01, θ=2, L2-norm, 5 epochs/layer) | Main result (validation, 5 seeds unless noted) | Verdict |
|---|---|---|---|
| F0 | none | reproduces 62.0 / 57.6 … | OK |
| F1 | scoring policy on identical weights | layer-1-only 63.5 vs all-layer 61.6 vs layer-2-only 5.2 (below chance) | layer 2 hurts at baseline |
| F2 | epochs/layer 5 → 60 | 61.6 → 73.5 → 80.7 → 86.5 → **89.2** | **FF is under-trained** |
| F2b/c | optimizer / step size | SGD 0.03: 76.6; **0.05: 80.5**; momentum: 86.5; Adam 1e-3: **90.8**; ≥ 0.06 collapses | step size is the dominant lever |
| F3 | hard vs uniform negatives | not re-run: historical 3-seed full-data comparison, uniform better by ≈ 1 pp | hard negatives not justified |
| F4 | SymBa loss `softplus(−α(g⁺−g⁻))` | SGD 0.01, α = 4: **83.1** vs tuned-threshold 80.5; Adam: 89.4 (α=2) vs 90.8 (threshold) | helps under SGD only |
| F5 | public scale `c = 1/√θ` replaces L2 normalization | **no accuracy change** in every regime tested (see §4) | best MPC-cost candidate |
| F6 | goodness: mean instead of sum of squares | **exactly equivalent** for SymBa up to α rescaling (unit test); for the threshold loss it only changes the effective sigmoid temperature; counted multiplication saving < 1 % | not pursued |
| F7 | Mono-Forward-style local CE heads (separate method) | lr 0.05: final-layer 79.2 ± 2.5, layers summed 83.7 ± 1.4, layer-1 head 85.6 ± 1.1 (5 epochs; BP val 76.6 ± 1.8) | alternative, not a drop-in |
| C | public-offset negatives | accuracy equal (62.1 vs 61.6; Adam 90.3 vs 90.8; differences are RNG-stream noise) | accuracy-neutral, MPC saving counted |

### F4 detail (SGD lr 0.01; validation; layer-1-only | all-layer)

α = 0.25 / 0.5 / 1 / 2 / 4 / 8 → 5 epochs: 22.6 / 31.8 / 60.1 / 79.5 / **82.9** / 83.9 ± 4.9 (all-layer 83.1 / 83.9); 20 epochs: 39.7 / 73.8 / 83.2 / 86.0 / 87.1 / 86.2 ± 5.2. SymBa's gradient is
`−α σ(−αΔ)` per pair (unit-tested); at small α it is a *smaller* step than the threshold loss, at large α a larger one, so the α sweep and the lr sweep are largely the same knob. In the converged Adam
regime SymBa is slightly *worse* (α = 2: 89.4 vs 90.8). Conclusion: SymBa's benefit here is mainly a better-scaled gradient for plain SGD; it is real (5/5 seeds, §3) but it is not an independent algorithmic win.

## 3. Finalists: per-seed accuracy, test reported once (all-layer policy = Benchmark-v1 scoring | layer-1-only)

Per-seed test accuracy in the order seeds 42..46; full table with validation: `results/codesign/finalists_report.md`.

| Finalist | updates | val % (all) | **test % (all)** | test min–max | test % (layer-1-only) |
|---|---:|---:|---:|---:|---:|
| FIN0 baseline (SGD 0.01) | 400 | 61.6 ± 3.2 | **59.8 ± 3.2** | 55.5–62.9 | 61.3 ± 2.9 |
| FIN10 SGD 0.03 | 400 | 76.6 ± 2.5 | 73.9 ± 1.8 | 71.2–75.9 | 74.9 ± 1.2 |
| FIN1 SGD 0.05 | 400 | 80.5 ± 2.1 | 78.3 ± 1.3 | 76.3–79.8 | 78.6 ± 1.6 |
| FIN2 SGD 0.05 + public scale | 400 | 80.6 ± 1.7 | 78.4 ± 1.2 | 76.6–79.6 | 78.6 ± 1.6 |
| FIN3 SymBa α=4, SGD 0.01 | 400 | 83.1 ± 1.9 | 82.4 ± 1.4 | 80.5–84.3 | 82.5 ± 1.3 |
| FIN4 SymBa α=4 + public scale | 400 | 83.1 ± 1.8 | 82.0 ± 1.3 | 80.3–83.8 | 82.5 ± 1.3 |
| FIN12 SGD 0.03, 20 epochs | 1,600 | 88.6 ± 0.5 | 87.4 ± 0.5 | 86.8–88.1 | 87.3 ± 0.6 |
| FIN13 SGD 0.03 + public scale, 20 epochs | 1,600 | 89.0 ± 0.6 | 87.7 ± 0.5 | 86.9–88.1 | 87.3 ± 0.6 |
| FIN6 SGD 0.05, 20 epochs | 1,600 | 89.9 ± 0.8 | 88.4 ± 0.8 | 87.3–89.6 | 88.0 ± 1.1 |
| FIN7 SGD 0.05 + public scale, 20 epochs | 1,600 | 90.1 ± 0.4 | 88.9 ± 0.8 | 87.6–89.8 | 88.0 ± 1.1 |
| FIN8 Adam 1e-3 | 400 | 90.8 ± 0.7 | 89.0 ± 0.3 | 88.5–89.3 | 88.7 ± 0.7 |
| FIN9 Adam 1e-3 + public scale | 400 | 90.8 ± 0.6 | 89.2 ± 0.5 | 88.7–90.1 | 88.7 ± 0.7 |

(FIN0 equals the Benchmark-v1 numbers: mean test 59.76 % — here 59.8.)

### Paired differences (A − B, percentage points; mean over 5 seeds [95 % t-interval, df 4]; all-layer scoring)

| A − B | validation | test | seeds A > B (test) |
|---|---:|---:|---:|
| SGD 0.05 − baseline | +18.90 [+15.4, +22.4] | **+18.50** [+14.2, +22.8] | 5/5 |
| SGD 0.03 − baseline | +15.00 [+12.8, +17.2] | +14.12 [+11.4, +16.8] | 5/5 |
| **public scale − L2-norm**, SGD 0.05 | +0.04 [−0.62, +0.70] | **+0.16 [−0.15, +0.47]** | 3/5 |
| public scale − L2-norm, SGD 0.03 | +0.12 [−0.26, +0.50] | −0.16 [−0.45, +0.13] | 1/5 |
| public scale − L2-norm, SGD 0.01 | +0.18 [−0.16, +0.52] | +0.40 [−0.06, +0.86] | 5/5 |
| public scale − L2-norm, SGD 0.05, 20 epochs | +0.22 [−0.34, +0.78] | +0.52 [+0.08, +0.96] | 5/5 |
| public scale − L2-norm, SGD 0.03, 20 epochs | +0.38 [−0.01, +0.77] | +0.30 [−0.28, +0.88] | 3/5 |
| public scale − L2-norm, Adam | +0.02 [−0.40, +0.44] | +0.24 [−0.16, +0.64] | 4/5 |
| public scale − L2-norm, SymBa α=4 | +0.04 [−0.37, +0.45] | −0.42 [−0.82, −0.02] | 0/5 |
| SymBa α=4 (SGD 0.01) − threshold SGD 0.05 | +2.54 [+1.10, +3.98] | **+4.12** [+2.60, +5.64] | 5/5 |
| 20 − 5 epochs, SGD 0.05 | +9.36 [+7.25, +11.47] | +10.16 [+9.24, +11.08] | 5/5 |

Reading: the **public scale is accuracy-neutral to within ±0.5 pp** in 8 comparisons (one significant-looking interval in each direction, +0.52 and −0.42, i.e. noise-sized); **step size matters by 15–19 pp**;
SymBa adds ≈ 2.5 pp (val) / 4.1 pp (test) over the best stable threshold-SGD setting. Layer-1-only accuracy is *bit-identical* between L2-norm and public-scale arms (layer 1 is trained before any normalization),
so every difference sits in layer 2's contribution.

### Layer-2 usefulness (all-layer minus layer-1-only, test, pp)

baseline −1.5; SGD 0.03 −1.0; SGD 0.05 −0.3; SymBa −0.1; SGD 0.05 / 20 epochs +0.4; Adam +0.3. **A second 128-unit layer (with L2 normalization) adds at most ≈ 0.4 pp and usually nothing or less** — at 38 % of the run's
party-0 communication (layer-2 training) and about half of each inference chunk.

## 4. Why the public scale is neutral — and what it changes about FF

With L2 normalization layer 2 receives a unit-norm direction and (at the baseline) cannot learn (pairs 39.9 %); with a public scale it receives the raw activity including its **length, which carries layer-1's goodness**.
Layer 2 then separates positives from negatives almost trivially by reading that length: layer-2-only accuracy jumps from 5 % to 46 % (SGD 0.01), 77.5 % (SGD 0.05) and 90.3 % (Adam), and its positive>negative pairs from 39.9 % to
83–97 %. That is exactly the leak Hinton's normalization exists to prevent (the paper's rationale: otherwise "nothing new to learn"). Consequences:

* accuracy does not suffer because layer 2 was contributing ≈ 0 anyway (§3);
* layer 2 is no longer an independent feature learner: it re-encodes layer 1. A deeper network would **lose** the property that each layer must discover new structure;
* the all-layer score double-counts layer-1 evidence.

So the public scale is justified *for this 2×128 benchmark*, not as a general FF improvement. It remains strictly local (no cross-layer gradient).

## 5. Budget and communication-to-target (layer-1-only scoring; measured per-epoch MPC cost × epochs)

Layer-1 epoch cost measured in `SECURE-FF-MATCHED-v1`: **248.2 MB party-0 data, 81,028 runtime rounds**; the step size does not change it (it is a public constant). Epochs to the first mean layer-1 validation accuracy ≥ target
(`results/codesign/comm_to_target_layer1.json`; validation-inference cost excluded; Adam's per-epoch MPC cost is higher than SGD's and is **not measured**, so its row is a lower bound):

| optimizer | ≥ 70 % | ≥ 80 % | ≥ 85 % | ≥ 90 % |
|---|---|---|---|---|
| SGD 0.01 (baseline) | 8 ep / 1.99 GB | 19 ep / 4.72 GB | 34 ep / 8.44 GB | not reached (≤ 60 ep) |
| SGD 0.03 | 3 / 0.74 GB | 8 / 1.99 GB | 12 / 2.98 GB | not reached (≤ 20 ep) |
| SGD 0.05 | 3 / 0.74 GB | **5 / 1.24 GB** | 11 / 2.73 GB | not reached |
| SymBa α = 4, SGD 0.01 | 2 / 0.50 GB | **5 / 1.24 GB** | **9 / 2.23 GB** | not reached |
| SGD + momentum 0.9 (0.003) | 3 / 0.74 GB | 7 / 1.74 GB | 12 / 2.98 GB | not reached |
| Adam 1e-3 | 1 / 0.25 GB | 2 / 0.50 GB | 3 / 0.74 GB | 5 / 1.24 GB (lower bound) |

At the baseline step size, reaching 80 % needs 19 epochs (≈ 4.7 GB layer-1 training data); with SGD 0.05 or SymBa it needs 5 (≈ 1.2 GB) — a **3.8×** reduction in training communication to the same validation target with no change to any
operator. No arm reaches 90 % within 20 SGD epochs; 60 epochs at the baseline step size reaches 89.1 %.

## 6. Operator-level consequences (counted, validated against compiler counters; costs unmeasured)

From `docs/reports/ff_operator_profile.md` §3 (relative to the unchanged program): public scale — secret comparisons **0.56×**, secret multiplications **0.48×**, square roots 0, divisions 0.31×; SymBa — `exp2` 0.5×, `log` 0, nothing
else material; public-offset negatives — random bits 0, 6-bit equalities 0.50×; all three — comparisons 0.54×, multiplications 0.44×. Layer-1-only FF (drop layer 2 entirely): comparisons 14.96 M vs 64.5 M (**0.23×**, derived from
the same model: layer-1 training 7.225 M + 120 inference chunks × 64,450). Mono-Forward-style heads (estimate, no secure program exists): comparisons 8.4 M (0.13×), secret multiplications 0.13×, **but** 5× more `exp2` (softmax) and a
secret-label gradient.

**These are element counts, not bytes or rounds.** Whether −44 % comparisons gives −44 % bytes and how many of the +1,918 layer-2 rounds per batch disappear is exactly what `FF-OPBENCH-v1` (not yet run) and a secure run of
`ff_codesign_fixednorm.mpc` (not yet compiled or run) would show. **No claim of an MPC improvement is made here.**

## 7. Limitations of this evidence

* One split, 2×128 network, 5,000 training examples, five seeds, hyper-parameters tuned on the same validation set the paired tests use.
* Plain SGD at lr 0.05 sits at the edge of stability (0.06 kills 1–2 of 5 seeds); fixed-point training noise could change that; lr 0.03 is the conservative choice and still +14 pp over the baseline.
* The Secure-FF runs use stochastic-rounded updates; the plaintext lab uses float32. The effect on these variants is unmeasured (the earlier emulation study found ≤ 0.2 pp for the baseline at lr 0.01; larger steps were not emulated).
* Hard negatives (F3) were not re-run; the historical comparison is 4×128 / 50,000 examples / 3 seeds.
* Mono-Forward arm: my own plaintext implementation of the *described* method (two layers, SGD, no BN, no tuning beyond lr ∈ {0.01, 0.05}); it is not the authors' code (none found) and says nothing about their reported 98.7 %.
