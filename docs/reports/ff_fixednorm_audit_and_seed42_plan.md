# Fixed Normalization: static mathematical/source audit and Seed-42 paired-experiment recommendation (Phase 8)

Date: 2026-11-30. Written for: the thesis author deciding which Seed-42 secure runs to authorise. Static analysis only; no program was compiled or run.

## 1. What is being audited

`ff_codesign_base.mpc` (lr 0.03, secret L2 normalisation kept) vs `ff_codesign_fixednorm.mpc` (lr 0.03 for layer 1; secret L2 normalisation between the layers replaced by the public scale c = θ^(-1/2) folded into W2). Both are generated from the untouched `ff_matched.mpc` (sha256 d087d4ac…) by `scripts/build_ff_codesign_programs.py --lr 0.03`; `diff` of the two files shows exactly 7 hunks (16 changed lines), all listed below.

## 2. Verified statements

| Claim | Check | Result |
|---|---|---|
| c corresponds to the intended rule | c = 2^-0.5 = θ^(-1/2), θ = 2.0, data-independent (`FIXED_SCALE` in the program; test) | ✔ c² = 0.5 exactly in the step constant |
| Forward equivalence | z₂ = (c·h₁)W₂ + b₂ = h₁(cW₂) + b₂ ; bias untouched | ✔ algebra + numeric unit test |
| Update rule | arm A (lab): x = c·h, W ← W − η·xᵀdZ. Arm B (program): W′ = cW, input h, W′ ← W′ − η′·hᵀdZ. Then c·W_new(A) = W′_new(B) iff η′ = η·c². | ✔ numeric test; program sets `LR_L2 = 0.015` = 0.03·0.5 for the weights |
| Bias step | b ← b − η·db is **not** rescaled (b is not multiplied by c) | ✔ generator uses separate constants `A_FIX_B/S_FIX_B` (bug found and fixed in the previous phase; test) |
| Same FF objective | θ, softplus loss, goodness on the *pre-normalisation* ReLU output, local per-layer updates, layer-1 frozen during layer 2 — all unchanged lines | ✔ not in the diff |
| Negative sampling, checkpoint selection, inference | `secure_offsets`, `onehot`, `evaluate` ranking rule, `best[...]` selection, `FFM.*` disclosure: none appear in the diff (test forbids them in the changed lines) | ✔ unchanged; inference sums g₁ + g₂ with the same scaled layer-2 input as in training |
| Fold executed at the right moment | `W2 ← W2·cfix(c)` after loading, before layer-1 training (layer 2 is untouched then); `W2_best` copies the folded weights | ✔ |
| Protected program | `ff_matched.mpc` sha256 d087d4ac… (test asserts it) | ✔ |

## 3. What plaintext equivalence does **not** give

1. **FixedNorm is a different model, not a reimplementation.** L2 normalisation makes the layer-2 input unit-length, removing layer 1's goodness (‖h₁‖²) from layer 2's input. c·h₁ keeps it: ‖c·h₁‖² = g₁/θ, i.e. ≈ 1 near the threshold, larger for positives. Layer 2 can read layer 1's goodness directly. This is a plausible explanation of the plaintext observation that layer-2-only quality improved while all-layer accuracy stayed about the same, **and** a methodological point for the thesis (FF's original normalisation exists to prevent exactly this). The comparison must therefore be reported as "different normalisation, similar accuracy", not as "equivalent".
2. **Fixed-point.** Rep3 `sfix(16,31)`, probabilistic truncation, ulp = 2⁻¹⁶ ≈ 1.5·10⁻⁵:
   * `cfix(2^-0.5)` = 46341/65536: relative error 1·10⁻⁶ in c. The step constant uses exactly 0.5 for c²; the mismatch (~2·10⁻⁶ relative) is negligible against ulp noise.
   * `W2·cfix(c)` is one truncated product per weight: ±1 ulp random error per weight, unbiased, once. Initial |W2| ~ 0.09, so ≈ 2·10⁻⁴ relative.
   * The layer-2 step is half the baseline's (0.015 vs 0.03). Per-update magnitudes ≈ η′·|dW|/B; the rounding noise from the two-constant product is the same absolute size, so the signal-to-rounding ratio of layer-2 updates is **lower** than in the baseline arm. Effect on accuracy: unmeasured.
   * Un-normalised inputs c·h₁ have no secret rescaling; their range is bounded by layer-1 activations (no overflow risk in sfix(16,31) for this network; not proven for lr 0.03 deep training).
   * Removing the normalisation also removes the baseline's own rounding errors in `rsqrt_newton` and `1/(m c)`; arms therefore differ in numerical noise, not just in algebra.
3. **Learning-rate coupling.** FixedNorm's layer-2 effective step on the original parametrisation is η (same), but its gradient scale changes with ‖h₁‖ (no normalisation), so stability at lr 0.03 is not implied by the baseline's stability. The plaintext lab tested 0.03 safe only in its own float implementation. **A fixed-point emulation at lr 0.03 has not been run for either arm.**

I did not change any learning rate or hyperparameter.

## 4. Seed-42 comparison recommendation

**Do not use the existing lr 0.01 run as the control for FixedNorm.** It would confound two changes (lr 0.01 → 0.03 and normalisation). Recommended three-arm design, all on the *same* seed-42 input bundle (read-only reuse, no regeneration):

| Arm | Program | lr | Role |
|---|---|---|---|
| M0 | `ff_matched.mpc` (historical result `SECURE-FF-MATCHED-v1/seed42_run_20261122_212319`) | 0.01 | historical reference, untouched; answers "is the existing result the under-trained one?" |
| A | `ff_codesign_base.mpc` | 0.03 | **control** for normalisation: differs from M0 only in lr |
| B | `ff_codesign_fixednorm.mpc` | 0.03 (layer 2 via fold: 0.015 on W2′, bias 0.03) | **treatment**: differs from A only in the normalisation (+ its necessary reparametrisation, which is part of the intervention) |

Contrasts: A − M0 = lr effect; B − A = normalisation effect (accuracy **and** secure cost); B − M0 = total. Equal data order, init, checkpoint rule, one test evaluation.

Preconditions before any training run (each needs your go-ahead):
1. Run the synthetic micro-benchmark (`ff_opbench_v2_design.md`): it decides whether B can be cheaper at all (composite `fwd_l2_*` groups) and validates the method.
2. Compile-only of A and B (not yet done; a compile error is possible).
3. A plaintext **fixed-point reference/emulation at lr 0.03** for both arms (the existing `ff_matched_reference.py` is protected and hard-codes lr 0.01; a new, separate reference is required) to check stochastic-rounding behaviour at the smaller layer-2 update.
4. A verifier for the new programs' output (the existing verifier targets M0).

Budget if approved (**[estimate]** from the M0 run: 253 s, 4.5 GB party-0, 14.7 GB global, ~1.8 M rounds): A ≈ same as M0; B ≈ unknown (the micro-benchmark gives the first measured estimate). Each run writes a new directory; Seeds 43–46 are not generated or run.

## 5. Claim discipline

Nothing here shows B is faster or more accurate in MPC. Accuracy equivalence is a plaintext-lab result; cost reduction is an operator-count estimate (≈ 44 % fewer comparisons, ≈ 52 % fewer elementwise products, no sqrt/division in the normalisation path). Both must be measured under the pinned Rep3 Ring setup before the thesis can state a co-design result.
