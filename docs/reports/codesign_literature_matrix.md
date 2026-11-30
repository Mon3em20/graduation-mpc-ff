# Literature matrix: Forward-Forward × MPC co-design (Phase 2)

Date: 2026-11-30. Written for: the thesis author and supervisors deciding which Stage-E modification to build.

## 0. How reliable is this matrix? (read first)

The PDFs of every paper below were returned by the fetch tool as undecodable bytes, so the sources actually read were the **arXiv HTML renderings**, the **official code
repositories** and the PMLR/USENIX landing pages. Each statement carries a source tag:

* **[V]** = text read verbatim from the arXiv HTML or from repository code/README;
* **[S]** = taken from the fetch tool's *model-generated summary* of a part it could not read verbatim — **not verified**, treat as a lead;
* **[A]** = my own analysis (MPC cost reasoning for this project, or measurements in this repository).

Equations were not read from rendered PDFs; two sign conventions (Trifecta SymBa, Polar-FFA `P_σ`) are inconsistent between text and code and are called out. Nothing here
claims that this project reproduces any paper. Repository licenses: **none of the four code repositories had a visible LICENSE file** (so default copyright applies; no code
was copied into this project — every variant here is re-implemented from the mathematical definition).

## 1. Comparison table

| | Hinton 2022 (FF) | Trifecta 2023 | DeeperForward (ICLR 2025) | Polar-FFA 2024 | Mono-Forward |
|---|---|---|---|---|---|
| arXiv / venue | 2212.13345 | 2311.18130 | ICLR 2025 (PDF unreadable) | 2408.09210 (ECAI 2024) | 2501.09238 |
| Main contribution | FF itself: two forward passes, layer-local goodness | three fixes for deeper FF: SymBa loss, batch-norm, OLU | mean-activation class "goodness", group-norm, residual CNNs, per-layer CE | split neurons into +/− polarity groups; threshold-free or symmetric goodness probability | local class-goodness projection + local CE, **no negative data** |
| Training forward passes per example | 2 (+1 neutral pass if hard negatives) | 2 | **1** [V code] | 2 | **1** |
| Inference passes | 10 (one per label) or 1 (neutral label + learned softmax; "quick but sub-optimal") | 10 (last layer, or last 3) | 1 | not found | 1 |
| Local learning | strict | SymBa + BN strict; **OLU is not strictly local** | strict (detached inputs) [V code] | strict | strict (detached) |
| Official code | none verified | `tdooms/trifecta` (self-described official, 293-line `main.py`), no license | `tobysunsun/deeperforward`, no license, author release unconfirmed | `erikberter/PolarFFA`, no license | **none found** in readable text |
| Applicability to this thesis | the baseline definition | **SymBa: high**; BN/OLU: low | idea (1-pass local CE) subsumed by Mono-Forward | goodness variants: low-medium | separate alternative: high accuracy, different privacy/cost profile |

## 2. Paper-by-paper

### 2.1 Hinton, "The Forward-Forward Algorithm: Some Preliminary Investigations"

* **Goodness and probability [V].** goodness = sum of squared ReLU activities of the layer (before normalization); `p(positive) = σ(Σ_j y_j² − θ)` (Eq. 1). The
  paper gives **no explicit per-layer loss formula** [V]; the softplus pair `softplus(θ−g⁺)+softplus(g⁻−θ)` is the project's (standard) instantiation of Eq. 1.
* **Normalization [V].** hidden vector is length-normalized before the next layer so that the next layer cannot read the previous layer's goodness from the vector length
  (otherwise "nothing new to learn"); simplest form, no mean subtraction.
* **MNIST supervised [V].** first 10 pixels replaced by one-of-N label; 4 hidden layers × 2,000 ReLUs; **60 epochs → 1.36 % test error** (backprop "about 20 epochs" for similar);
  doubling the learning rate and 40 epochs gave 1.46 %. 50,000 / 10,000 validation / 10,000 test. **Optimizer, learning rate, momentum, batch size and hard-negative probabilities are
  not stated in the text I could read** (not found ≠ absent from the paper's unread tail).
* **Neutral label and hard negatives [V].** neutral label = ten entries of 0.1; "a forward pass from a neutral label was used to pick hard negative labels and this made the
  training require about a third as many epochs". The selection probability rule is not given for MNIST; for the recurrent variant (Sec. 3.4) wrong classes are sampled "in
  proportion to" their predicted probability.
* **Inference [V].** per candidate label, accumulate goodness of **all layers except the first hidden layer**; the paper's text does not give a reason for the exclusion at that
  point (the unsupervised experiment notes that including layer 1 in the linear read-out is worse).
* **Compared with this project [A].** the project matches the *shape* (label injection into the first 10 inputs, ReLU, L2 normalization, sum-of-squares goodness, goodness
  threshold, greedy layer-wise training, candidate-label inference) but is **not a reproduction**: 2 × 128 (Benchmark v1) or 4 × 128 (reference) instead of 4 × 2000; 5 / 60 epochs;
  plain SGD 0.01 (paper's optimizer unknown); Benchmark v1 scores *all* layers including layer 1. 

* **MPC angle [A].** two forward passes + ten-candidate inference are the structural FF cost; the normalization is a secret max + square-root + division per row.

### 2.2 The Trifecta (Dooms et al.)

* **SymBa loss [V text; V code].** replaces the threshold loss by a pairwise loss on the goodness *difference*, scaled by α ("akin to focal loss"); **no threshold**.
  Code (`main.py`): `delta = pos − neg; loss = softplus(−α·delta).mean()`, default `α = 4`. The extracted text shows `log(1+exp(g_pos − g_neg))` (a sign that would *minimize* the
  separation) — a sign lost in extraction or a typo; **the code form is the one consistent with maximizing separation** and is what this project implements and tests.
* **Goodness [V code].** the code uses the **mean** of squares (the text says sum) — for SymBa this is only an α rescaling by the width (tested exactly in
  `tests/test_ff_codesign_lab.py`).
* **Gradient analysis [S].** original loss gradients are asymmetric/saturating; SymBa's is symmetric; scale degeneracy (scaling weights lowers the loss) judged negligible
  empirically [S]. **This project's own check [A]:** `∂L/∂g⁺ = −α σ(−αΔ)/n = −∂L/∂g⁻` (unit-tested).
* **Batch norm [V].** applied to each block *input* before the convolution, statistics over the concatenated positive+negative batch (so positives and negatives share batch
  statistics); layer-norm otherwise. **OLU [V code].** within pairs of layers exactly one trains per iteration; the trained block's optimizer also updates the *previous* block's
  parameters, so **an error signal crosses exactly one layer boundary** — violates strict layer-locality.
* **Results [V Table 1, CIFAR-10 shallow CNN, 100 epochs, 3 runs].** FF-threshold(τ=2): 29.27 / BN 41.02 / OLU 48.18 / both 57.92; SymBa(α=4): 59.22 / 68.51 / 65.82 / **75.23**.
  MNIST (text): TFF shallow 99.53 %. No fully-connected ablation was found. Inference uses the **last layer's** goodness (averaging all-but-first "drastically degrades" for deep
  nets; last-3 gives a few tenths) [V text].
* **Code quirks [V].** negative-label generation maps a collision with the true label to class `C−1` (over-represents class 9); GPU-only; the "val" loader is the **test** set.
* **MPC angle [A].** SymBa needs **one** sigmoid per positive/negative *pair* (baseline: two sigmoids + two softplus per pair) and no log if the loss is not displayed.
  Batch-norm needs batch mean/variance (secure inverse square root over a cross-example reduction) and couples examples; OLU adds a cross-layer backward path; **neither is
  proposed** before profiling.

### 2.3 DeeperForward (Sun et al., ICLR 2025)

* **Paper unreadable → all paper-level claims unverified.** From the official-looking repository [V code]: per layer, `y = dropout(relu(conv(x)))`; score = **mean of activations
  over spatial positions inside each of `num_class` channel groups** (mean, not squared); loss = **cross-entropy over these class scores** with the true label (no negative data,
  no threshold, no label overlay); `group_norm` (groups = classes) applied to the forward output *after* the score is computed; input layer-normalised; AdamW, lr 0.08 → 0.008
  cosine, 150 epochs, batch 128; inference = sum of scores over a validation-selected layer range, **one forward pass**; inputs detached → strictly local.
* All provided architectures are **convolutional** (AlexNet/VGG/ResNet/TinyCNN); **no fully-connected MNIST model**. README results (MNIST 99.50–99.65 %, CIFAR-10 79.5–86.2 %) are
  unverified against the paper.
* **Consequence [A].** the code is a *local-cross-entropy* method, i.e. the same family as Mono-Forward, not a goodness-threshold FF; "mean goodness" there does **not** transfer to our
  sum-of-squares formulation as a multiplication saver: the sum of squares is a 128-element dot product per row (one truncation per row), already <1 % of per-batch arithmetic [A, see
  operator profile].

### 2.4 Polar-FFA (Terres-Escudero et al.)

* **[V] polarity split:** first half of each layer's neurons positive group L⁺, second half negative L⁻; goodness is the pair `(G(l⁺), G(l⁻))`; per-group L2 normalization
  (÷ norm + 1e-5). Goodness variants in code: sum/mean of squares, sqrt, L2 norm, L1 norm. Loss = BCE on `P(G⁺, G⁻)` with `P_σ = σ(α(G⁺ − G⁻ ± θ))` (paper `+θ`, code `−θ`: **sign discrepancy**)
  or the **threshold-free** `P_s = (G⁺+ε)/(G⁺+G⁻+2ε)` (needs a division).
* Top-k "lateral inhibition" (`k = 15` [S]) is **off by default** in code and, per the paper summary [S], applied only to the goodness computation.
* Setup [V]: two layers of 1,000 units (MNIST-like), Adam 1e-3, batch 512, 50 epochs; accuracy tables only from summary [S] (best ≈ 92–93 % MNIST-like for FFA/Polar variants).
  Inference rule: not found.
* **MPC angle [A].** polarity needs two goodness reductions instead of one and a pairwise combination — the *same* number of squared multiplications (the halves partition the layer). A
  secret top-k is a **sorting/selection** network (many comparisons), and zeroing activations in a fixed-shape dense matrix **removes no multiplications**; any executed-work saving
  would require secret-dependent control flow or memory access, which is a side channel. **No sparse execution is proposed.**

### 2.5 Mono-Forward (Gong, Li, Abdulla)

* **[V]** per layer `i`, a goodness matrix `M_i ∈ R^{n×m}` (`n` units, `m` classes); class goodness `g_i = a_iᵀ M_i`; per-layer softmax cross-entropy; activations detached
  to the next layer; **one forward pass, no negative data** ("standard single-pass"); inference = argmax of the cumulative sum over layers, or the last layer only.
* **Results [V Table 2, MLP, mean±std]:** MNIST BP 98.69 ± 0.05, vanilla FF 97.35 ± 0.07, MF-cumulative 98.74 ± 0.01, MF-final 98.74 ± 0.02; CIFAR-10 BP 58.94, FF 48.75, MF 58.24/58.30
  (Adam 1e-3, batch 128, 2 × 1000 units). CNN/Mixer results and the memory claims (e.g. "31 % of backprop's memory" for MLP-Mixers, but larger memory in a ResNet-18 run [S]) are not verified.
* **Official code: none found.** Hyper-parameters beyond the table caption only from summary [S].
* **Why it matters here [A].** it separates **locality** from the **contrastive objective**: if local learning with CE reaches BP-level accuracy, FF's accuracy deficit is
  mostly due to the objective, not locality. This project's own plaintext arm (§F7 of the experiments report) supports that reading.

## 3. MPC references

| Source | What it gives (tag) | Transfer to this project [A] |
|---|---|---|
| Keller & Sun, ICML 2022 (MP-SPDZ) | quantised fixed-point training: `Q^f(x) = round(x 2^f)`, f = 16 for MNIST, k = 31, ring 2^64 for 3-party [V]; probabilistic truncation is unbiased [V]; ReLU = comparison + oblivious selection [V]; softmax/sigmoid via their exponentiation protocol (≈ 30 % cheaper than Aly–Smart) [V]; **inverse square root** protocol more efficient than alternatives [V]; division via Goldschmidt [S]; MNIST net A (128-128-10) SGD 31 s/epoch, 26 GB/epoch, 97.8 % after 15 epochs, 3-party LAN [S]; per-operator bit costs [S, unverified] | confirms the project's basic design choices (Rep3 ring, f=16/k=31, prob. trunc., comparison-based ReLU). **Their ring/truncation analysis (k vs 64-bit) is not reconciled for the low-round warning seen in our logs** — still open. |
| Piranha, USENIX Sec. 2022 | GPU platform for SecureML / Falcon (3-party) / FantasticFour (4-party); 16–48× faster training than CPU versions [V abstract] | operator breakdown not obtained (PDF unreadable). **Do not transfer** its numbers to Rep3-Ring on CPU. |
| MP-SPDZ docs (master branch, not the v0.4.4 tag) | `replicated-ring-party.x`, `ring.sh`; `use_trunc_pr` (probabilistic truncation for 3/4-party replicated); compile `-E` estimates communication; `-l` flow optimisation; runtime `-v` verbose benchmarking; "Data sent … (party 0 only)" counter [V partly]; `regint.get_random` = public randomness from the **jointly seeded** `shared_prng` [V, `Processor/instructions.h`: `RAND` → `Proc.shared_prng`] | v0.4.4 tag docs were not read; behaviour was verified against the installed source where it mattered (see operator profile). |

## 4. Design implications ranked by evidence (links to the experiments)

1. **SymBa** (pairwise, threshold-free) — preserves locality; halves sigmoid evaluations; removes `log`; **see experiments: large gain at equal budget**.
2. **Normalization replacement (fixed public scale)** — removes ≈ 40–50 % of the secret comparisons in layer-2 training and inference [A]; accuracy effect measured in plaintext.
3. **Mono-Forward-style heads** — separate method; highest plaintext accuracy; adds secure softmax and an `n×m` head per layer.
4. **Polar-FFA / DeeperForward / Trifecta-BN/OLU** — not pursued: no demonstrated MPC benefit, or they break locality/independence of examples.
