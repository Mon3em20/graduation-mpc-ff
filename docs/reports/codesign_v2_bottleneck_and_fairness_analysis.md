# Co-design v2: where Secure FF (Variant B) spends its cost, and what makes the BP–FF comparison unfair

Date: 2026-12-07 · Written for: the thesis author (Stage D/E continuation decision).
Status: **analysis + one plaintext experiment**. No MPC program was compiled, run or emulated for this report. Numbers marked *measured* come from existing run logs; *model* marks an attribution I derived and that a compile + mini run must confirm.

Sources read: `mpc/programs/ff/ff_codesign_fixednorm.mpc` (B), `mpc/programs/bp/bp_matched_matrix.mpc`, B run `results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/seed42_B_full_20261201_131445/` (party0.log, compile_stdout.log, command.txt), BP log `~/secure-bp-runs/SECURE-BP-MATCHED-MATRIX-v1_full_seed42_run_20261115_234946/full.log`, OPBENCH-v2 summary `results/codesign/phase9/opbench_v2_summary.json`, MP-SPDZ `Compiler/allocator.py` (memory-order dependencies), `Compiler/types.py` (dot products), `Compiler/ml.py` (softmax).

---

## 1. Headline findings

1. **~79 % of B's 1,009,220 rounds come from per-row Python loops that `-M` serialises** (model; it matches the measured per-batch round counts exactly, §2). The goodness `h.dot(h)` and the `dZ = h · coef[i]` loops each run one row at a time: 256 rows × 3 rounds = 768 rounds per loop per batch. MP-SPDZ `-M` (`--preserve-mem-order`) makes every memory read wait for the previous write (`allocator.py:709–722`), so the read → multiply → truncate → write chain of row *i+1* waits for row *i*.
2. **Secure BP has the same defect, but much worse.** `softmax_and_loss` and `evaluate` handle the 10 logits **per row** (exp, max-tree, division, log, argmax), which gives ≈ 44,000 rounds per batch (8.93 M rounds in total). Its 933 s are very probably dominated by that, not by backpropagation. **The current "FF needs 8.8× fewer rounds and is 4.6× faster than BP" is very likely an implementation artifact, not an algorithmic property.** This is the most important fairness problem in the project.
3. **BP was never step-size tuned; FF was.** FF went 0.01 → 0.03 after a 5-seed plaintext sweep. Giving BP the same sweep (measured today, plaintext, 5 seeds, same split and protocol, §4): lr 0.05 → **76.0 ± 2.9 %** test (it reproduces Benchmark v1 exactly), 0.2 → 80.3 ± 5.3 %, **0.3 → 83.7 ± 5.0 %**, 0.5 → 77.3 ± 12.8 % (two seeds collapse). The "Secure FF B 76.9 % ≈ Secure BP 77.2 %" parity holds only because one side was tuned.
4. Byte cost (deterministic) is dominated by truncations of the weight-update chain and by ReLU comparisons, not by FF-specific operations. The weight update truncates three times per weight (`direct_trans_mul` + `·A` + `·2^-s`); BP does the same (reduce + `·LR` + `·1/B`).
5. The remaining **FF-specific** costs are inherent to the algorithm: two rows per sample (positive and negative), layer 1 re-run when layer 2 trains, and ten candidate passes per inference sample run on 6 evaluation sweeps. These are the right targets for co-design. The engineering defects (1, 2, 4) must be fixed in **both** programs first.

## 2. Where B's rounds go (model, checked against the logs)

Measured per batch from `party0.log` timers: layer-1 epoch = 81,028 rounds / 40 batches = **2,026 rounds per layer-1 batch**. Layer-2 epoch = 81,506 / 40 = **2,038**. Validation sweep = 32,280 / 20 chunks = **1,614 per inference chunk** (500 candidate rows).

| Component (layer-1 batch, 128 samples → 256 rows) | Rounds | Evidence |
|---|---:|---|
| goodness loop `G[i] = h.dot(h)`, 256 rows | 768 | measured in OPBENCH `goodness_dots` (same code) |
| dZ loop `H[i] * coef[i]`, 256 rows | 768 | model: same read–mul–trunc–write pattern under `-M` |
| per-sample input loop (`for_range`, 1 input round per sample) | 128 | model |
| softplus + sigmoid (vectorised, 256) | 299 | measured (OPBENCH) |
| sampler 26, two one-hots 18, ReLU 9, 2 matmuls 6, update 4 | 63 | measured (OPBENCH) |
| **sum** | **2,026** | **= measured 2,026** |
| layer-2 batch = above + layer-1 forward (matmul 3 + ReLU 9) | 2,038 | **= measured 2,038** |
| inference chunk: `S[i] = h1·h1 + h2·h2`, 500 rows × 3 | 1,500 | model |
| inference chunk: rest (2 matmuls, 2 ReLUs, 9 sequential argmax steps, equality) | ≈ 114 | model, total **≈ 1,614 = measured** |

Totals: per-row loops = 400 × 1,536 + 120 × 1,500 = **794,400 of 1,009,220 rounds (78.7 %)**. A vectorised version (all rows in one `dotprods` instruction with vector size = rows, via `sfix.dot_product(list_of_columns, list_of_columns)`; dZ as one vector product against an expanded coefficient matrix) should leave ≈ 500 rounds per training batch and ≈ 120 per inference chunk: **≈ 0.22 M rounds (−79 %)**. Bytes are essentially unchanged. The operation and its rounding are identical: still one `dotprods` and one truncation per row. This must be confirmed by compiling.

## 3. Where B's bytes go (party-0 MB per batch, OPBENCH medians, measured)

| Item | Layer-1 batch | Layer-2 batch | Note |
|---|---:|---:|---|
| weight update (two truncations per weight) | 1.61 | ≈ 0.26 | fusable to one truncation |
| backward matmul `Xᵀ dZ` (reshare + truncation) | 1.61 | 0.26 | |
| ReLU (comparison) | 1.00 | 2 × 1.00 | layer 2 also re-runs layer-1 ReLU |
| forward matmul | 0.52 | 2 × 0.52 | |
| dZ product | 0.52 | 0.52 | |
| softplus + sigmoid (exp, division, log) | 0.53 | 0.53 | log only feeds the reported loss |
| sampler + one-hots | 0.22 | 0.22 | |
| **sum vs measured** | **≈ 6.0 vs 6.21** | **≈ 4.9 vs 5.00** | |

Inference: 5.97 MB per 500-row chunk (two 500-row matmuls, two 64,000-element ReLUs); 120 chunks = 716 MB = 24 % of B's bytes.

## 4. Fairness audit of the BP–FF comparison

| # | Unfairness | Effect on the current numbers | Fix (applied to **both** programs) |
|---|---|---|---|
| F1 | Per-row loops serialised by `-M` (FF goodness and dZ; BP softmax, CE and argmax per row) | BP rounds/time inflated far more than FF's | vectorise every per-row reduction; same math, same rounding |
| F2 | Step size tuned for FF only | BP accuracy understated by ≈ 7 pp | same plaintext sweep protocol for BP (done, §4.1); then pick by the **same rule** as FF |
| F3 | Compiler flags `-l -M -E ring` (BP) vs `-M -E ring` (FF) | unknown | one flag set for all programs |
| F4 | Checkpoint: BP fixed epoch 5 and 1 validation pass; FF 5 validation sweeps + secret selection | FF pays for 5 extra validation sweeps, BP gets no selection | same policy for both: per-epoch validation + secret selection (cost counted), test once |
| F5 | Measurement: BP wall time includes compilation and RSS comes from the wrapper; FF per party | time and memory not comparable | one runner for both (separate compile, per-party `/usr/bin/time`, same timers per phase) |
| F6 | Triple-truncation SGD step in both | inflates both, FF slightly more (2 layers) | fused single truncation in both |
| F7 | Loss monitoring (log, opened per epoch) in both | cost plus disclosure | identical in both, or removed from both (also reduces disclosure) |
| F8 | Different input formats (BP one-hot float labels, FF integer label) | small | document; not worth regenerating bundles |
| F9 | One seed, one run | no variance | ≥ 3 seeds × 1 run plus 3 repeats of seed 42, after the fixes |

**Inherent differences that must not be "fixed":** FF's negative pass, its layer-wise schedule and its ten-candidate inference. These are what is being compared. Report inference cost separately (proposal §3.2), and report cost **per epoch** and **at a matched target accuracy**.

### 4.1 BP step-size sweep (plaintext, measured today)

`experiments/fairness/bp_lr_sweep.py` → `results/fairness/bp_lr_sweep/bp_lr_sweep.csv`. Same split (5,000/1,000/1,000), model 784-128-128-10, batch 128, 5 epochs, seeds 42–46, validation-selected checkpoint, test once. At lr 0.05 it reproduces Benchmark v1 per seed exactly.

| lr | validation mean ± sd | test mean ± sd | per-seed test (42…46) |
|---|---:|---:|---|
| 0.05 (current) | 76.6 ± 1.8 | 76.0 ± 2.9 | 77.2 / 74.3 / 71.7 / 78.2 / 78.4 |
| 0.1 | 76.5 ± 9.7 | 75.2 ± 9.5 | 82.2 / 70.1 / 61.0 / 79.7 / 83.2 |
| 0.2 | 81.7 ± 5.7 | 80.3 ± 5.3 | 82.8 / 83.4 / 70.9 / 81.1 / 83.2 |
| **0.3** | **84.9 ± 5.0** | **83.7 ± 5.0** | 83.6 / 81.8 / 76.4 / 87.2 / 89.4 |
| 0.5 | 78.2 ± 12.2 | 77.3 ± 12.8 | 83.7 / 88.9 / 61.8 / 86.9 / 65.3 |

For comparison, FF under the same protocol (`results/codesign/finalists_report.md`): lr 0.03 73.9 ± 1.8, lr 0.05 78.3 ± 1.3, SymBa α=4 (lr 0.01) 82.4 ± 1.4. The FF rule was "best validation without collapsing seeds" (0.03 chosen conservatively below the 0.06 cliff). By the same rule BP gets 0.3 (no seed below 76 %; 0.5 collapses two seeds). BP at 5 epochs is still noisy (sd 5): its seed-44 run is unlucky at every lr.

## 5. Co-design candidates for FF (after the parity fixes)

Ordered by expected value. "Exact" = same function, rounding aside.

| ID | Change | Kind | Expected effect (to be measured) | Accuracy risk |
|---|---|---|---|---|
| **C1** | **Shared-image layer 1**: `Z1(x, c) = X_img W1 + W1[c] + b1`. The label only touches the first 10 inputs, so the image product is computed **once per sample**. Inference candidates are public (W1[c] is a public-index row: local add). Training positive/negative uses a secret one-hot × W1[0:10] product: integer × fixed-point, **no truncation**. | exact | inference layer-1 matmul ÷10 (output elements and local CPU); training layer-1 forward ÷2 | none |
| **C2** | **SymBa loss** `softplus(−α(g⁺ − g⁻))`: one nonlinearity per positive–negative pair (128 instead of 256), no threshold | model change | OPBENCH: 0.093 vs 0.527 MB and 122 vs 299 rounds per batch; plaintext +4.1 pp [2.6, 5.6] over SGD-0.05 threshold FF | needs a plaintext check at the chosen lr; under Adam it hurts |
| **C3** | **Layer-1-only scoring** at inference (train layer 2 or not) | model change | inference cost about −50 %; if layer 2 is also not trained, −34 % of all training bytes | plaintext: layer-1-only ≥ all-layer in every finalist (e.g. 74.9 vs 73.9 %). This is an honest negative result about depth at this budget, and it weakens the depth match with BP: report it as a depth ablation, not as the main FF |
| C4 | Fused SGD truncation (also in BP, F6) | engineering | about −0.8 MB per layer-1 batch (≈ −13 % of layer-1 training bytes); lower truncation-failure exposure | rounding only |
| C5 | No secret loss monitoring (also in BP, F7) | engineering / privacy | removes log_fx (k=63 truncations, a source of the 103-bit warning) and 10 openings | none on training |
| ✗ | public-offset negatives | — | sampler is 0.2 MB per batch (3 %) | leakage argument open: **not worth it** |
| ✗ | sparse / top-k gating | — | no saving in a fixed-shape oblivious circuit | leaks the pattern unless dense |

The truncation-domain warning cannot be removed by co-design: every `sfix(16,31)` product already needs k + 40 = 87 bits > 64. It is a property of the shared protocol configuration and affects BP and FF equally. Keep it as a documented limitation (plus the optional `round_nearest` cross-check).

## 6. Proposed experiment plan (needs your go-ahead for every compile and run)

New files only. Frozen artifacts stay untouched: `ff_matched.mpc`, `ff_codesign_*.mpc`, `bp_matched_matrix.mpc`, bundles, results.

1. **Parity-v2 programs** (one generator, unit tests, all equal flags `-M -E ring`):
   `bp_v2.mpc`: BP math unchanged (lr parameter), vectorised softmax/CE/argmax, fused update, per-epoch validation + secret selection, same loss opening as FF.
   `ff_v2_B.mpc`: B unchanged in math, vectorised goodness/dZ/inference scores, fused update.
   Check: compile both, run mini profiles, compare against the existing plaintext emulator bands (B) and the plaintext BP reference.
2. **Parity runs, seed 42**: BP-v2 @0.05 (equals the historical BP, but fair engineering), BP-v2 @0.3 (tuned), FF-v2-B. Expected ≈ 2–20 min each.
3. **Co-design ablations on top of FF-v2-B, one change at a time:** +C1 (exact), +C2 (SymBa), +C3 (layer-1-only scoring). Each with plaintext 5-seed accuracy first, then one secure seed-42 run.
4. **Final table:** seeds 42–44 for BP-v2 (tuned) and the best FF-v2 (3 seeds × ≈ 5–15 min), plus 3 repeats of seed 42 for timing. Metrics: test accuracy, party-0 and global bytes, rounds, MP-SPDZ time, per-phase cost, inference cost separately, cost to reach the common target accuracy.

## 7. What this changes in the claims

* "FF needs far fewer rounds / is faster than BP under MPC": **withdraw until F1–F5 are fixed**. Most likely, after vectorisation BP needs fewer rounds and bytes than FF, because FF does 4× the presentations plus ten-candidate inference.
* "Secure FF B reaches BP-level accuracy": true only against an untuned BP. Against a tuned BP (≈ 84 % plaintext) FF-B (≈ 74 %) is about 10 pp behind at this budget; SymBa (≈ 82 %) closes most of the gap.
* Still valid: Original → Higher-LR → Public-Scaling FF (same program family, deterministic bytes and rounds).
