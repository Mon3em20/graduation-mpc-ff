# SECURE-FF-MATCHED-v1 — full-size Secure Forward-Forward: design and preparation evidence

**Status (updated 2026-11-24).** Implemented, compile-verified, input bundle (seed 42) generated and verified, Python references and tests complete. On 2026-11-22 the repository owner executed, manually, a 3-party **mini rehearsal** and the **full seed-42 run** (both exit 0, `FFM.done`); their measured values, the post-run verification (full run: hard 13/13 after the H13 correction, bands 17/17) and the qualifications are in `docs/reports/secure_ff_implementation_readiness.md`. These are single-run, single-seed results; no repetition, other seed or statistical analysis exists, and the assistant itself has never launched a party process. The sections below describe the design and the **pre-run** preparation evidence (§8), which is kept as written; §9 and §11 are updated to the post-run state.

Branch `feature/secure-ff-tiny`, base commit `ef00de1`, nothing committed or pushed.

## 1. What exists

| Item | Path |
|---|---|
| MPC program (full + `mini` rehearsal profile) | `mpc/programs/ff/ff_matched.mpc` |
| Configuration | `configs/ff_secure_matched.yaml` |
| Input generator (any seed, both profiles) | `scripts/prepare_secure_ff_matched.py` |
| Independent input verifier | `scripts/verify/verify_secure_ff_matched_inputs.py` |
| Independent Python reference + emulator | `scripts/reference/ff_matched_reference.py` |
| Reference-vs-Plain-FF check and tolerance bands | `scripts/ff_matched_reference_check.py` |
| Fair-comparison / data-equivalence manifests | `scripts/build_ff_comparison_manifest.py` |
| Runner (`preflight`, `compile`, guarded `run`) | `scripts/run_secure_ff_matched.sh` |
| Post-run verifier | `scripts/verify/verify_secure_ff_matched.py` |
| Post-run comparison table | `scripts/build_secure_ff_comparison_table.py` |
| Plaintext-emulation logic check (mini only) | `scripts/ff_matched_emulation_check.py` |
| Tests | `tests/test_ff_matched_{reference,inputs,program,verification}.py` |
| Evidence | `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/` |

Tiny v1, Pre-Scaling v1, Training Smoke v1, Secure BP and the BP evidence are untouched (the only repository files modified are the documentation entries noted in the final section).

## 2. Fixed MPC configuration (unchanged)

MP-SPDZ v0.4.4 (`113c4e47dd94bca9ecab029d2f0abe649bea5c52`), Rep3 Ring, 3 parties, semi-honest, honest majority, 64-bit ring, `sfix(16,31)`, default probabilistic truncation, compile flags `-M -E ring`. `ff_matched.mpc` sets no precision, ring, truncation or protocol option (asserted by `tests/test_ff_matched_program.py`).

## 3. Plain FF → Secure FF mapping (Benchmark v1 profile)

| Plain FF (`src/baselines/ff.py`) | `ff_matched.mpc` |
|---|---|
| `FF(128, 2)`, `784-128-128`, 116,992 parameters | P0 supplies W1, b1, W2, b2 (`[input, output]`, transposed from PyTorch) |
| ReLU | strict `z > 0` (`affine_relu`, verbatim from Pre-Scaling v1) |
| `F.normalize(eps=1e-6)` between layers | `l2_normalize_rows_v1` (verbatim, validated stable max-scaled normalisation) |
| goodness = Σ relu² **before** normalisation, θ = 2.0 | `h.dot(h)` before normalisation, `THETA = 2.0` |
| loss `mean softplus(θ−g⁺) + mean softplus(g⁻−θ)` | `softplus_and_sigmoid` (verbatim), loss and gradient `dZ = 2·h·(∓σ)` |
| per-layer SGD lr 0.01, batch mean (B = 128, final batch 8) | `W -= (dW'·a)·2⁻ˢ`, constants per batch size (table below) |
| negatives `(y + randint(1,10)) mod 10` | `secure_offsets` (secret fixed-work rejection sampler) → `negative_from_offset` → `onehot` → `embed_row` (all verbatim from Training Smoke v1) |
| layer 1: 5 epochs, then layer 2: 5 epochs on frozen layer 1; no gradient between layers | `@for_range(EPOCHS)` phase 1 calls `train_batch(1, …)`; phase 2 calls `train_batch(2, …)` which recomputes the frozen normalised layer-1 output |
| one DataLoader (seed s) for all 10 layer-epochs | order is baked into the input streams (§4) |
| ten-candidate all-layer inference, first index on ties | `evaluate` (§6) |
| validation after each layer-2 epoch; checkpoint of the strictly best epoch, restored for test | secret checkpoint selection (§6) |

`train_layer` (the local FF step) is the validated Training Smoke v1 function; `tests/test_ff_matched_program.py` checks that all 12 validated functions are byte-identical to the smoke/pre-scaling sources and that `train_layer` has the same AST as the smoke version once its `if DIAG:` diagnostics are removed.

**Update constants** (`lr/B = a·2⁻ˢ`, computed per batch size; the single constant `cfix(lr/B)` would be 25.6/5.12 ulp and mis-scale the update by up to 2.3 %):

| B | s | a | encoded `a` (×2¹⁶) | relative error of `a·2⁻ˢ` vs `lr/B` |
|---:|---:|---:|---:|---:|
| 128 | 13 | 0.64 | 41943 | −9.5e-7 |
| 8 | 9 | 0.64 | 41943 | −9.5e-7 |
| 4 (mini) | 8 | 0.64 | 41943 | −9.5e-7 |

## 4. Data, order, ownership, initialization

* Split: `src.baselines.bp.datasets_and_indices` (5,000 / 1,000 / 1,000; test = seeded official-test permutation positions 1000–1999). `src.baselines.ff.get_data` returns identical indices (asserted in `data_equivalence_manifest.json`). No second MNIST download.
* Order: **one** `DataLoader(Subset(train, tr), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)` iterated 10 times; the generator state continues across the layer boundary (layer-2 epoch 1 ≠ layer-1 epoch 1, tested). Each epoch is 39 batches of 128 plus one of 8. Secure BP epochs 1–5 and Secure FF layer-1 epochs 1–5 therefore coincide (same loader construction and seed) — proven by hash equality in the manifest.
* Ownership: owner = position mod 3 (training: position inside that layer-epoch's order; validation/test: sample position). Like Secure BP, every layer-epoch re-inputs its samples from the owner of that position (this is the existing project convention; the cost is a larger input file: 13.7 M / 13.6 M / 13.6 M tokens, ≈ 95 MB per party).
* Record = 784 pixel floats + 1 integer label. No negative label, offset or one-hot is ever in a file.
* Per-party consumption order: P0 parameters, then (global order) validation, test, 10 layer-epochs. Validation and test are loaded once into secret memory and reused for the five validation evaluations.
* Initialization: `random.seed(s); torch.manual_seed(s); FF(128, 2)`; weights transposed to `[input, output]`. For seeds 42–46 the two hidden layers are **identical** to the first two layers of Secure BP's `make_model()` (both create the two 128-unit `Linear` layers first); the BP output layer (128·10+10 = 1,290 parameters) has no FF counterpart.

## 5. Secure negative generation

`secure_offsets(B)` is called once per batch **and per layer-epoch** (fresh protocol randomness each time, as the baseline draws a fresh `randint` per batch): 10 tries × 8 `sint.get_random_bit` per label, accept `u < 252`, `r = 1 + (u mod 9)`, secret first-accepted selection, fall-back `r = 1` with probability 8.7e-19 per label (TV bias 7.7e-19). No secret-dependent control flow. The secure offsets cannot equal the Python generator's stream; only the uniform {1..9} law is claimed (validated in Training Smoke v1: 400-run χ² mean 7.88, 429-case deterministic logic test).

## 6. Inference and checkpoint policy

* Benchmark v1 fixes the **all-layer** inference profile (`configs/ff.yaml`, `docs/reports/benchmark.md`): the original baseline module can also choose `second_layer_only` by validation; in the recorded baseline that variant scores 4.2–8.7 % (threshold 2.0, 15 `baseline_seed_summary` rows) / 2.6–7.8 % (threshold 3.0, 15 `seed_summary` rows) test accuracy and was never selected in any of those 30 rows. `ff_matched.mpc` implements the fixed all-layer profile.
* `evaluate`: per chunk of 50 samples, 500 candidate rows (row = c·50 + i, public candidate heads `e_c`); layer 1, `l2_normalize_rows_v1`, layer 2; `S = g1 + g2`; sequential strict-`>` scan (lowest index wins ties, like `argmax`); correct = `idx == label` (6-bit secret equality). Inference chunk size is a compile constant of the profile.
* After each layer-2 epoch: validation correct count `v` (opened, 5 values); `improved = [best < v]` (secret, 12-bit `less_than`), checkpoint `W2_best, b2_best` updated by secret select; `best` initialised to −1 so the first epoch always wins (as the baseline); the strict rule keeps the earlier epoch on ties. After epoch 5, `W2, b2 ← best` and the test count is computed. The selected epoch is opened too (it is a function of the already-opened counts; the verifier cross-checks the secret selection against the public rule).

## 7. Disclosure (production only; there is no diagnostic mode)

Opened: one weighted loss sum per layer-epoch (10), one validation correct count per layer-2 epoch (5), selected epoch + its count, one test correct count, one sampler-failure count. `tests/test_ff_matched_program.py` enforces that exactly these `.reveal()` calls and `FFM.*` print labels exist. Aggregates are still functions of the data and the model; the primary benchmark uses public MNIST, so this is not evidence of protection for arbitrary private data. Not claimed: malicious security, a formal proof, zero leakage from probabilistic truncation or from the aggregate openings.

## 8. Evidence gathered (all PLAINTEXT or compile-only; nothing here is an MPC run)

| Evidence | Result |
|---|---|
| Reference vs Plain FF baseline (`reference/plain_ff_vs_reference_seed{42..46}.json`) | max loss deviation ≤ 4.2e-8; identical validation counts, selected epoch (1) and test counts: seed 42: 620 / 627, 43: 576 / 555, 44: 651 / 599, 45: 592 / 578, 46: 643 / 629 (best validation / test correct of 1000) |
| Data equivalence (`comparison/data_equivalence_manifest.json`, 14 checks) | Plain BP = Plain FF = Secure FF bundle indices; validation/test/epoch-1 records hash-identical in the executed Secure BP bundle and the Secure FF bundle; Secure BP epochs 1–5 order hashes = Secure FF layer-1 epochs 1–5; BP program and bundle hashes equal the full-run integrity manifest; parameter counts 118,282 / 116,992 (difference 1,290) |
| Seed-42 bundle (`seed42/verification_summary.json`) | all 15 independent checks pass; records per party 17,338 / 17,336 / 17,326; tokens 13,727,322 / 13,608,760 / 13,600,910 |
| Compile-only, full (`compile_only_full/`) | exit 0, 36.1 s, peak RSS 744,624 KB, no warnings; compiler-reported matrix products: 390 × (256×784·784×128), 195 × (784×256·256×128), 5 × (784×16·16×128) |
| Compile-only, mini rehearsal (`compile_only_mini_rehearsal/`) | exit 0, 31.4 s, peak RSS 687,672 KB |
| Plaintext emulation of the mini build (`emulation_mini_seed42/`, `emulate.x`, owner forced to 0) | runs to `FFM.done`; weighted losses 9.725 / 7.647 / 10.329 / 10.243 vs plaintext reference replicates 9.79–9.81 / 7.65–7.74 / 10.32–10.33 / 10.24–10.25; failures 0 (logic check only, random negatives differ per run) |
| Pre-registered bands (`reference/tolerance_bands_seed42.json`) | 20 emulator replicates; e.g. validation epoch 1: mean 622, band 568–677; test: mean 624, band 578–670 |
| Tests | see §10 |

## 9. What is new relative to validated components (status after the manual runs)

Validated under 3-party Rep3 Ring in earlier stages: the 12 reused functions, one local FF step for both layers at B = 128, the sampler and embedding. **First executed under 3-party MPC by the owner's mini and full seed-42 runs (2026-11-22):** the multi-batch/epoch runtime loops and accumulators, the runtime-owner input idiom for FF records, ten-candidate inference with `l2_normalize_rows_v1` at 500 rows, the secret checkpoint selection (`less_than(…, 12)` and 16,384-element `if_else`), the `start_timer`/`stop_timer` calls inside loops and the final-batch (B = 8) step. All completed with exit status 0, zero sampler failures, and opened values inside the pre-registered bands. What remains unestablished: behaviour on other seeds, run-to-run variation, and the direct identity of the restored layer-2 weights (only the opened selected epoch/count is checked, H10). The Tiny v1 inference compared one positive with one negative score using the older normalisation, so the ten-candidate inference is new relative to earlier stages, not "already validated".

## 10. Reproduction

See `docs/reports/secure_ff_manual_run.md`. Tests: `~/venvs/mp-spdz-ml/bin/python -m unittest discover -s tests` (with `MP_SPDZ_ROOT` set the compile-only tests run; `FF_MATCHED_EMULATION=1` adds the plaintext-emulation test). None starts a party process.

## 11. Known limitations

* Runtime, communication and memory exist for **one** full run and one mini run only (see the readiness report); no repetition or variance.
* The opened aggregates (per-epoch loss and validation counts) are a deliberate, documented disclosure; they make validation-based checkpoint selection auditable.
* Bands detect gross failures only; a fixed-point MPC run adds forward/truncation noise that the rounding-only emulator does not model. Bands are never to be widened after an official run.
* Protocol randomness means Secure FF negatives are not bit-identical to the plaintext baseline's; only the sampling law is matched.
* The MP-SPDZ warning "computation domain is too small for low-round truncation" appears in the Secure FF full-run log (as in the Secure BP log); its effect is not analysed.
* Each seed needs its own bundle (≈ 280 MB); only seed 42 was generated and run. Seeds 43–46 are supported by the same script.
* H13 (Player-Data inputs untouched) is metadata evidence (existence, size, mtime) — see the readiness report §F for the false failure of the first verifier and its correction.
