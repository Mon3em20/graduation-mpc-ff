# Why is the project's Forward-Forward accuracy low? (Phase 1)

Date: 2026-11-30. Written for: the thesis author and supervisors. All numbers are **validation** accuracy on the project split (5,000 train / 1,000 validation, seeds 42–46,
unless stated); the test set was not used for any diagnosis or selection. Plaintext, public MNIST; no MPC was run. Everything is regenerable from
`experiments/ff_codesign/` and the JSON under `results/codesign/` (nothing historical was modified; the baseline module `src/baselines/ff.py` is imported read-only).

## 1. Verdict

The low accuracy of Benchmark-v1 FF (mean test 59.76 %) is **not caused by an implementation bug**. It is explained, in order of measured effect, by:

| Rank | Cause | Evidence (val., 5 seeds) | Bug or limitation? |
|---|---|---|---|
| **1** | **Plain SGD with learning rate 0.01 for only 200 updates per layer: the model is far from converged.** | Same network, same data, same 400 updates: lr 0.01 → **61.6 %**, 0.02 → 71.9, 0.03 → 76.6, **0.05 → 80.5**; Adam 1e-3 → **90.8**. Budget at lr 0.01: 5 / 10 / 20 / 40 / 60 epochs per layer → 61.6 / 73.5 / 80.7 / 86.5 / **89.2**. | Configuration/limitation (not a code defect) |
| **2** | **Layer 2 does not learn anything in the baseline regime** and contaminates the all-layer score. | Layer-2 starts at mean goodness 0.30 vs θ = 2.0 (input is unit-norm); after 5 epochs its local loss is 1.39 ≈ the chance value 2 ln 2 = 1.386, goodness gap −0.01, positive>negative in only 39.9 % of pairs (< 50 %), layer-2-only accuracy **5.2 % (below the 10 % chance level)**. All-layer scoring is **1.9 pp worse** than layer-1-only scoring (61.6 vs 63.5). | Design limitation (scale mismatch) — not a bug |
| 3 | The 5-epoch layer-2 *epoch 1* "best checkpoint" is a symptom of #2, not an independent defect | selected in 5/5 seeds; layer-2 training only lowers the accuracy of the mixed score | consequence |
| 4 | Scale/protocol differences with Hinton's setup (4×2000 vs 2×128; 5,000 vs 50,000 examples; 5 vs 60 epochs) | not comparable; the project never claimed a reproduction | limitation |
| — | Rejected: hard negatives, threshold, ReLU dead units, normalization ε, label encoding | see §5–§7 | |

Retraction of an earlier reading: after seeing the Mono-Forward-style plaintext arm at the *same* step size as FF (lr 0.01: final-layer 24.3 %) I initially suspected
the contrastive objective. That comparison was **confounded by step size**. At matched, tuned step size (lr 0.05, 5 epochs, 200–400 updates) FF reaches 80.5 % and the local-CE arm
79.2 % (final layer) / 83.7 % (layers summed) — the objective is not the bottleneck at this budget.

## 2. Reuse of existing evidence

* `results/baselines/ff.csv` (not re-run): 4×128, 60 epochs/layer, 50,000 training examples, 3 seeds. Per-layer local loss / goodness gap fall monotonically for 60 epochs (layer-1 gap 0.21
  → 5.60, layer-4 gap 0.23 → 0.60), but the **validation accuracy of the scored model peaks at the last layer's epoch 1 in all 3 seeds (73.6 / 73.7 / 74.9 %) and declines to 70.9 / 69.8 /
  73.6 % at epoch 60.** The objective improves while accuracy falls — the signature of a deep layer that is optimizing a scale/ordering that does not help classification (§4).
* Baseline reproduction (F0): `results/codesign/F0_parity.json` (seed 42: val 62.0 / test 62.7; seed 43: 57.6 / 55.5; layer-2 losses identical to the Secure-FF reference).

## 3. Hypothesis 1.1 — training budget and convergence

Baseline settings, one change (epochs per layer). Layer-1-only = score from the layer-1 goodness at the end of layer 1; "all-layer" = best layer-2 epoch.

| epochs / layer | updates (both layers) | layer-1-only val % | all-layer val % (best epoch) | all-layer (last) | layer-2-only | L1 gap | L1 pairs ordered correctly |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 400 | 63.5 ± 3.1 | 61.6 ± 3.2 | 60.1 ± 3.6 | 5.2 ± 1.5 | 0.21 | 90.9 % |
| 10 | 800 | 73.9 ± 2.4 | 73.5 ± 2.5 | 72.6 ± 2.4 | 4.8 ± 1.4 | 0.40 | |
| 20 | 1,600 | 80.5 ± 1.3 | 80.7 ± 2.0 | 79.4 ± 1.4 | 7.7 ± 2.1 | 0.84 | |
| 40 | 3,200 | 86.6 ± 1.1 | 86.5 ± 1.3 | 85.1 ± 0.9 | 25.1 ± 5.5 | 1.62 | |
| 60 | 4,800 | 89.1 ± 0.3 | 89.2 ± 0.3 | 88.3 ± 0.5 | 32.8 ± 2.7 | 2.23 | 97.7 % |

Marginal gain of layer-1-only validation accuracy per extra 100 layer-1 updates (= 12,800 positive+negative presentations each): 5→10 epochs **+5.2 pp**, 10→20 **+1.6 pp**, 20→40 **+0.77 pp**,
40→60 **+0.31 pp**. FF is *under-trained* at the project budget and the return diminishes smoothly (no sign of overfitting through 60 epochs on 5,000 images; training goodness
separation is still increasing when training stops). More epochs help here, but the **same effect is bought at no extra training work by the step size** (§4) — and the cost under MPC
is per update (§ operator profile).

## 4. Hypothesis 1.1b — step size / optimizer (diagnostic, validation only)

| 5 epochs per layer (400 updates) | layer-1-only | all-layer (best) | layer-2-only | note |
|---|---:|---:|---:|---|
| SGD 0.01 (baseline) | 63.5 ± 3.1 | 61.6 ± 3.2 | 5.2 | |
| SGD 0.02 | 73.2 ± 2.8 | 71.9 ± 3.4 | 4.2 | |
| SGD 0.03 | 77.1 ± 2.0 | 76.6 ± 2.5 | 4.5 | |
| SGD 0.05 (= the BP baseline's lr) | 80.4 ± 2.1 | 80.5 ± 2.1 | 22.0 | |
| SGD 0.06 | partly collapsed | 52.9 ± 31 (per seed 70.2 / 74.2 / **8.9** / 72.7 / **38.7**) | | **2 of 5 seeds die or half-die** |
| SGD 0.07 | 11.4 ± 1.8 | 11.7 ± 2.0 | 10.3 | **dead network in 5/5 seeds** |
| SGD 0.1 | 10.4 ± 1.3 | 10.6 ± 1.1 | 10.1 | dead network in 5/5 seeds |
| SGD + momentum 0.9, lr 0.01 | 87.1 ± 1.1 | 86.5 ± 0.8 | 31.9 | |
| Adam 1e-3 | 90.4 ± 0.7 | 90.8 ± 0.7 | 83.1 | |
| Adam 3e-3 | 82.9 ± 6.1 | 81.8 ± 6.2 | 48.8 | unstable |

* The usable SGD window is narrow: 0.05 works on all 5 seeds, **0.06 already kills 1–2 of 5 seeds and 0.07+ collapses every seed to chance** (seed 42/43 at lr 0.1 and 0.07: 99.8–99.9 % of ReLUs inactive,
  81–90 % of layer-1 units dead, local loss 2.1–2.7 instead of falling). lr 0.05 is therefore "at the edge of stability" — a fixed-point implementation with extra noise should not sit there; **lr 0.03 is the safer point**
  (test 73.9 % at 5 epochs, 87.4 % at 20 epochs; validation 76.6 / 88.6 %).
* **Confound in the project's BP-vs-FF comparison.** Benchmark v1 uses SGD **0.05 for BP** and **0.01 for FF**. With 0.05 the 5-epoch FF validation accuracy (80.5 %) is above BP's (76.6 ± 1.8 %).
  The reported 16 pp BP–FF gap is therefore largely a step-size artefact of two independently chosen baselines, not an FF property. (FF's θ was tuned on validation — lr was not.)
* Adam fixes optimization at 5 epochs, but Adam is expensive in MPC (per-parameter square root and division); Keller & Sun report ≈ 1.5–2× the communication of SGD for LeNet [unverified summary].

## 5. Hypothesis 1.2 — goodness and separation diagnostics (validation positives vs fixed-seed negatives)

Baseline, 5 epochs (SGD 0.01) and 60 epochs, mean over seeds. "pairs" = share of images whose positive goodness exceeds their own negative goodness.

| | L1 pos / neg goodness | L1 gap | L1 pos>θ / neg<θ | L1 pairs | L1 inactive ReLU | L2 pos / neg (init → end) | L2 gap | L2 pairs | L2 dead units |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| init | 2.60 / 2.60 | 0 | | 50 % | 48 % | 0.30 / 0.30 | 0 | 50 % | 51 % (inactive) |
| 5 epochs | 2.09 / 1.88 | 0.21 | 58 % / 63 % | 90.9 % | 51 % | 1.99 / 2.00 | −0.01 | **39.9 %** | 1.3 % |
| 60 epochs | 3.44 / 1.21 | 2.23 | 93 % / 87 % | 97.7 % | 79 % | 2.12 / 1.91 | 0.21 | 85.1 % | 2.2 % |

Findings:

* **The mean-gap and threshold-fraction diagnostics under-state layer 1**: at 5 epochs only 58 % of positives exceed θ, yet 90.9 % of pairs are correctly ordered; classification uses the *ordering* across candidate labels, not the threshold.
* **No threshold saturation, no dead-neuron problem in layer 1** (dead units 0 %); inactive ReLUs rise from 48 % to 79 % with training (sparsification, expected).
* **Layer 2 is the failure**: it starts ~7× below θ (0.30 vs 2.0) because the L2-normalized input has unit norm; with lr 0.01 it needs its updates to raise the *scale* of both positive and negative
  goodness (final mean ≈ 2.0 for both) before it can separate them (pairs 39.9 % → 85 % only after 60 epochs). Weight norms of layer 1 grow 6.6 → 7.6 (no unstable growth).
* Per-layer attribution: layer-2-only accuracy 5.2 % → 32.8 % (60 epochs); layer-1-only 63.5 → 89.1 %. Layer 2 never exceeds layer 1 in the SGD regime.

## 6. Hypothesis 1.3 — negative sampling

**Uniform (current default).** `(y + randint(1,9)) mod 10`: tested on 200,000 draws — 0 collisions with the true label, offsets 1..9 flat (22,071–22,360 per offset); the independent public-offset stream used for
candidate C behaves identically (`tests/test_ff_codesign_lab.py`, χ² below the 0.1 % critical value, and flat per true label).

**Hard (`neutral_softmax_hard`).** Implementation read in full: a linear softmax predictor over the L2-normalized activities of layers ≥ 2 (from a 0.1-neutral-label forward pass), trained online
(SGD 0.1, wd 0.003), `y_neg ~ softmax(logits with the true class masked)`. The true label can never be sampled (−∞ mask; checked on 200,000 draws, 0 hits; a 100,000-draw empirical distribution on one
row matches the masked softmax to 3 decimals). Layer 1 always uses uniform negatives (warm-up). Relation to Hinton: the paper says hard negatives came from "a forward pass from a neutral label" (and, for the recurrent version, samples
wrong classes in proportion to predicted probability) but **does not state the rule for MNIST in the text I could read** — so this is a **project-specific approximation of the idea, not a verified reproduction**.

Existing comparison (3 seeds, 4×128, 50,000 examples, 60 epochs; **both arms train the auxiliary predictor** — equivalent treatment confirmed from the CSV: predictor seconds 20.4 vs 20.9 in layer 2):

| | best-validation checkpoint test % | best val % | fixed-60 test % | layer-2 gap | sampling seconds (layers 2–4, per seed) |
|---|---:|---:|---:|---:|---:|
| uniform | 75.96 ± 0.78 | 74.06 | 73.34 | 2.14 | 2.4 |
| hard | 75.01 ± 0.92 | 72.97 | 71.97 | 2.12 | 11.3 |

Uniform is better on all three seeds (−0.95 pp test, −1.1 pp validation for hard). The auxiliary predictor's cross-entropy stays ≈ 1.02 (it is a weak classifier), so its "hard" negatives are only mildly harder. Hinton's
"a third as many epochs" claim could not be assessed (only 60-epoch runs, and negatives are not the bottleneck here). **In MPC the hard sampler would add a neutral-label forward pass, a secure softmax and a secret categorical sample per
batch — not justified by a negative accuracy effect.**

## 7. Hypothesis 1.4 — inference and checkpoint selection

All three scoring policies were evaluated on **exactly the same weights at every epoch** (no retraining), so the comparison below is paired; selection uses validation only.

| budget | layer 1 only | layers 1+2 (Benchmark v1) | layer 2 only (= "excluding first" for 2 layers) |
|---|---:|---:|---:|
| 5 epochs (baseline) | **63.5 ± 3.1** | 61.6 ± 3.2 | 5.2 ± 1.5 |
| 20 epochs | 80.5 ± 1.3 | 80.7 ± 2.0 | 7.7 ± 2.1 |
| 60 epochs | 89.1 ± 0.3 | 89.2 ± 0.3 | 32.8 ± 2.7 |
| SGD 0.05, 5 epochs | 80.4 ± 2.1 | 80.5 ± 2.1 | 22.0 ± 3.5 |
| Adam 1e-3, 5 epochs | 90.4 ± 0.7 | 90.8 ± 0.7 | 83.1 ± 2.5 |

* Hinton's rule (exclude the first layer) is **catastrophic for the 2-layer baseline** (5 % ≈ chance) because layer 2 has not learned; it only becomes sensible when layer 2 trains (Adam, or fixed-scale
  normalization), where layer-2-only reaches 83–91 %.
* In none of the regimes does adding layer 2 improve accuracy by more than about 1 pp (+0.9 pp at SGD 0.05 / 20 epochs; +0.4 pp with Adam); at the baseline it costs 1.9 pp.
* **Checkpoint selection**: valid (strictly greater validation count, ties keep the earlier epoch). It selects layer-2 epoch 1 in 5/5 seeds, because additional layer-2 updates move the all-layer score away from
  the layer-1 optimum (pairs 39.9 %). Two minor limitations: (a) the per-epoch maximum is taken over *two* variants, a small optimistic bias on the reported *validation* maximum only (test is clean); (b) layer 1 is never
  validated or checkpointed (its last epoch is used).
* Score scaling: both layers contribute raw sum-of-squares goodness on the same scale (no re-weighting); candidate order is irrelevant (argmax, ties → lowest index).
* Prediction histograms (seed 42, 5 epochs) show class 5 predicted 2–3 times in 1,000 validation images (≈ 90 true): an under-trained model collapses one class first.

## 8. Hypothesis 1.5 — implementation correctness audit (static, plus targeted tests)

| Item | Result |
|---|---|
| Frozen layers | earlier layers run under `torch.no_grad()`; only the current layer's parameters are in the optimizer (`SGD(layer.parameters())`) — correct |
| Gradient detachment | positive/negative inputs to layer `l` are produced under `no_grad`, so no gradient crosses layers — correct (strict locality) |
| Initialization | PyTorch default `Linear` (Kaiming-uniform, bias U(±1/√fan_in)); layer-2 starting scale mismatch is a **property** of this init + normalization, not an error |
| Normalization epsilon | `F.normalize(eps=1e-6)`; the secure version uses a max-scaled variant with documented ranges; never divides by zero in plaintext |
| Label encoding | `add_label` zeroes the first 10 features and sets one to 1.0 (the MNIST maximum) — correct |
| Pairing | positive and negative rows share the image; negative label ≠ true label (tested) |
| Goodness | computed **before** normalization (as in Hinton Eq. 1) in both training and inference — correct |
| Checkpoint restore | `layer.load_state_dict(deepcopy(...))` of the selected layer-2 epoch before test; test evaluated once — correct |
| Score aggregation | `candidate_scores` stacks per-layer goodness; "paper_scores" = layers 2.. ; all-layer sums all layers — correct |
| Reference mode (4 layers) | validation selection only for the last layer; earlier layers use their final epoch — a protocol limitation, not a bug |
| **Bugs found** | **none that change a result.** (Only a metadata inconsistency: benchmark source hash ≠ committed file; behaviour reproduced exactly.) |

## 9. What this means

1. The "low accuracy" is mostly **an optimization-scale problem of the baseline configuration** (SGD 0.01, 200 updates per layer). It is fixed at zero MPC cost per update by a larger public step-size constant, until the
   stability limit of plain SGD (≈ 0.05) — or by more epochs, which cost communication.
2. The second layer is **not cost-effective** in the project's 2×128 setting: it adds ≤ 1 pp, usually nothing, at 38 % of the run's party-0 communication (layer-2 training) plus roughly half of each inference chunk.
3. Hard negatives, threshold choice and inference-rule details are second-order here.
4. The project's BP-vs-FF headline gap is confounded by independently chosen learning rates.

Status of statements: §2–§4, §7 measured here (JSON in `results/codesign/`); §6 reuses historical artifacts plus new sampler tests; §1 rank 4 is a limitation statement, not a measurement.
