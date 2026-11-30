# Secure FF pre-scaling validation (`SECURE-FF-PRESCALE-v1`)

Status: **conditional GO** for implementing the full-size Secure FF *training* program (section 16).
This is not Stage C: no full-size Secure FF training exists, no controlled comparison has been run, and
everything below ran on public synthetic fixtures or MNIST *test* images with a plaintext-trained model.

Evidence root: `results/mpc/ff/pre_scaling/SECURE-FF-PRESCALE-v1/`

| Part | Path |
|---|---|
| Official run (compile + 3-party execution + verification + tests) | `official/official_20261122_a/` (`manifest.json`) |
| Tolerance calibration, 10 independent full runs | `calibration/calib_1 … calib_10/` |
| Plaintext width-128 audit, model + MNIST-test fixtures | `audit/` |
| 400-run negative-generator repeat | `observations/negative_repeat_400runs.json` |
| Source | `mpc/programs/ff/ff_prescale.mpc`, `scripts/reference/ff_prescale_reference.py`, `scripts/{prepare,verify/verify,run,ff_prescale_experiment,ff_prescale_audit,ff_prescale_negative_repeat}*`, `configs/ff_prescale.yaml` |

## 1. Objective and relationship to Tiny v1

Tiny v1 (`SECURE-FF-TINY-v1`) validated the FF building blocks on a 2-3-2 fixture and listed limitations: small-activation
normalisation, supplied (not generated) negatives, a two-candidate toy inference, and untested width-128 ranges. This stage
resolves or measures each of them before full-size training is attempted. `ff_tiny.mpc` and its evidence are untouched
(SHA-256 of `ff_tiny.mpc`, `ff_tiny_reference.py`, `verify_ff_tiny.py` equal the values recorded in the Tiny v1 manifest).
All new work is a separate experiment ID and a separate program, `ff_prescale.mpc`.

**Tiny v1 re-verified before any change:** `git status` showed only the previous task's untracked files and the two
documentation edits; all hashes in the Tiny v1 manifest still match; `verify_ff_tiny.py` re-run on the stored logs gives 69/69;
the 108-test suite passed (1 skipped); and a fresh end-to-end re-execution
(`results/mpc/ff/tiny/SECURE-FF-TINY-v1/reverify_20261122/`) again compiled, ran in three modes with exit 0, and passed 69/69.
One erratum was found and recorded in the Tiny report: the `sfix(16,31)` limit is 2^14, not 2^15.

Configuration is unchanged: MP-SPDZ v0.4.4 (`113c4e4…`, confirmed from the installation), Rep3 Ring, 3 parties, semi-honest,
honest majority, 64-bit ring, `sfix(16,31)`, compile `-M -E ring`, default (probabilistic) truncation, 3 local processes.
`Player-Data/Input-P*-0` was not read or modified (hashes identical before/after, `manifest.json: player_data_unmodified`).

## 2. The small-activation normalisation defect: cause

Tiny v1 computed `g = h·h` with `sfix.dot` (one truncation to 16 fractional bits, resolution 2^-16) and used `1/sqrt(g)`,
with `g = 0` meaning "all-zero row". Two distinct failures follow, both measured on real MPC output
(`official/…/verification/verification.json`, `P01:v0_*`; error against the PyTorch-compatible `h / max(‖h‖, 1e-6)`):

1. **Squared-norm underflow.** `g` is a multiple of 2^-16, so `Σh² < 2^-16` is lost. For `h = 2^-9` the exact `g = 2^-18` is a quarter of an ulp;
   the probabilistic truncation returns 0 with probability 3/4 (otherwise 1 ulp, i.e. scale 256 and an output of 0.5 instead of 1).
   Measured in the official run: single component `2^-16`, `2^-9`, `2^-10` → all-zero output (error 1.0 = 65536 ulp); two `2^-9` components → zero vector (error 0.707 = 46341 ulp);
   three `2^-9` → mis-scaled (0.5 instead of 0.577: error 5069 ulp); four `2^-9` (`g` exact) → correct. One of the ten calibration runs returned the mis-scaled
   branch for a single `2^-9` entry (and one for `2^-10`), which is why the defect test accepts "zero **or** mis-scaled".
   The PyTorch eps clamp is irrelevant here: every non-zero `sfix` value is ≥ 2^-16 > 1e-6, so `‖h‖ > eps` always.
2. **Overflow and scale resolution.** `g > 2^14` leaves `sfix(16,31)` (a row with one entry 1000 gives `g = 10^6`; the checksum was NaN), and for large `g`
   the scale `1/sqrt(g)` has only 2^-17 absolute resolution (`wide_dynamic_range` row, `g ≈ 10^4`: error 1696–2396 ulp).

Realistic data is far from (1): across 3 seeds × 3 stages × 2 layers × positive/negative, 1,000 validation rows each, **no row** had `g` rounding to zero, the smallest
goodness was 0.157 and the smallest non-zero row norm 0.396 (section 8). But 0.85–2.2 % of individual non-zero activations are below 2^-8 and some are below one ulp,
so the *row-level* behaviour must not depend on those elements — hence the fix.

## 3. Alternatives for the normalisation

| Alternative | Outcome |
|---|---|
| Raise eps / clip small activations / change the algorithm | Rejected (task rule; also changes the function being trained). |
| Tiny v1 (`dot` + `sqrt` + division + Newton) | Measured, defective as above. Kept only as `l2_normalize_rows_v0` for characterisation. |
| Per-element division `u_j = h_j / m` | Considered; not implemented (128 secure divisions per row). Not measured. |
| Exact untruncated `Σ v²` (2^-32 resolution) with secret-exponent `sqrt` | Considered from the MP-SPDZ source (`sqrt_simplified_fx` needs `k > 47` working precision, no headroom in the 64-bit ring with the project's truncation); not implemented, not measured. |
| **Max-scaled normalisation (selected)** | Implemented, 3-party validated. |

## 4. Selected normalisation (`l2_normalize_rows_v1`)

```
m  = max_j |h_j|                          secret, binary tree of secret comparisons on the transposed matrix
nz = (m > 0);  small = (m < 2^-8);  c = 1 + 255·small      # exact power-of-two prescale 2^8
u  = (h·c) · (1 / (nz ? m·c : 1))          |u_j| ≤ ~1, max ≈ 1  (so s ≥ ~1: no squared-norm loss)
s  = u·u  (one truncation, s ∈ [~1, 128])
out = u · rsqrt(nz ? s : 1)                 rsqrt = 1/sqrt(s) then one Newton step;  all-zero row → u = 0 → 0
```
Nothing is opened and there is no secret-dependent control flow (`if_else` selects only). `1/(m·c) ≤ 2^8`, so the reciprocal never overflows;
for `m` above ~1000 `1/m` is only a few ulp and carries a few-percent relative error, but it scales all of `u` identically and cancels in `u/‖u‖`.
The max-tree is batched over rows (matrix transposed so each comparison layer is one vector over all rows): the number of rounds does not grow with the number of rows.
During development a per-row version (rows serialised by `-M` memory ordering) needed ~7,600 measured rounds for 19 rows against 521 batched (development log not preserved).

Results (19 fixtures × 128 components; actual MPC vs PyTorch-compatible reference; ulp = 2^-16):

| Case | v1 error | Old scheme error |
|---|---|---|
| all zero | 0 | 0 |
| single 2^-16 / 2^-9 / 2^-10 | 0 / 0 / 0 | 65536 (zero vector) |
| single 2^-8, 1.0 | 0 / 0 | 0 / 0 |
| single 1000 | 0 | NaN (overflow) |
| two / three / four × 2^-9 | 0.95 / 0.78 / 1.0 | 46341 / 5069 / 0 |
| near-minimum mix; 2^-9…2^-8 mix; tiny+moderate | 1.03 / 0.48 / 1.0 | 46341 / 4.6 / 0.4 |
| wide dynamic range (100 … 2^-16) | 0.45 | 1696 |
| 128-dim: ReLU-like (half zero), uniform [0,1), all 2^-9, [0,2^-8), trained-like | 1.47 / 1.33 / 0.62 / 0.85 / 0.89 | 0.9 / 0.9 / 1.4 / 60 / 0.9 |

Over 10 independent full runs the worst v1 error on any case was **1.50 ulp**; the fixed-point emulator (`emulate_v1`) stays within 2 ulp of the float reference (unit-tested),
and all cases also match the mathematical unit vector (`math_ref_diff_ulp`) to numerical precision. Cost on the same 19 rows (official run, includes preprocessing):

| | global data | party-0 measured rounds | run time |
|---|---|---|---|
| old scheme (`normbench v0`) | 0.269 MB | 277 | 0.025 s |
| max-scaled (`normbench v1`) | 0.868 MB | 521 | 0.047 s |

≈3.2× communication and ≈1.9× rounds for correctness on small/large rows. This is a real overhead for the later cost study (it is a candidate item for the MPC-aware optimisation stage, not part of this task).

## 5. Secure negative-label generation

`y⁻ = (y + r) mod 10` with `r` uniform on `{1,…,9}`, the true label `y` and `r` both secret-shared; the output stays secret.

**Randomness (verified in the pinned source, not assumed).** `sint.get_random_bit()` (`Compiler/types.py:2219`) issues the `BIT` instruction; for Rep3 Ring the bits come from
`BitPrep::buffer_ring_bits_without_check` (`Protocols/ReplicatedPrep.hpp:711-732`): each of the 2 relevant parties contributes a random bit and the contributions are XORed with a secure multiplication, so under the
stated model (semi-honest, at most one corrupted party) no single party knows any bit. This is not public randomness. (`randoms` / `get_random_int` also exist; they were not used.) `Replicated::get_n_relevant_players() = n − 1 = 2` for three parties (`Protocols/Replicated.h:61`).

**Uniformity.** Rejection sampling on 8 random bits `u`: accept iff `u < 252` (= 9·28; implemented as `1 − b2·b3·b4·b5·b6·b7`), then `r = 1 + (u mod 9)` with `u mod 9` computed from
`Σ 2^i mod 9 · b_i` (≤ 30) and three secret `< 9/18/27` selects. The first accepted try out of 10 is chosen by secret arithmetic, no secret-dependent branch.
`test_mpc_mod9_arithmetic_is_correct_for_all_8_bit_values` checks the exact in-MPC arithmetic for all 256 values; the accepted `r` are exactly uniform (28 values each).
Residual failure probability `(4/256)^10 = 8.7e-19` per label; the generator reports a secret failure indicator (fallback `r = 1`, still ≠ `y`; negligible bias) and the run counts failures. No modulo bias is introduced.

**Tests (real 3-party MPC, `official/…/runs/negative_*`):**
- mapping for all 10 labels × 9 offsets (90 pairs, public synthetic, `negative mapping`) equals `(y + r) % 10`, in 0..9, never equal to `y`: PASS (`P09:*`).
- 9,000 secret draws (labels `i mod 10`): secret count of `y⁻ = y` = **0**, in-range count 9000, failures 0; revealed (y, r, y⁻) agree with the Python mapping; offsets in 1..9: PASS (`P10:*`).
- Distribution of this run: offset counts χ²(8 dof) = 8.56 (critical 26.12 at p = 0.001); label × offset table χ²(80) = 103 (120.10); in-MPC histogram equals the recount of revealed offsets.
- Repeats: 400 further independent MPC executions (`observations/negative_repeat_400runs.json`): mean χ² 7.88 (expected 8), max 24.9, none above 26.12, 14 above the 5 % and 2 above the 1 % critical values
  (expected ≈20 and ≈4), pooled 3.6 M draws χ²(8) = 9.71. Disclosure: in the 10 calibration runs one single-run test exceeded the p = 0.001 criterion (χ² = 26.9), and an earlier development run had 31.5; the 400-run repeat and the pooled statistic show no bias, so single-run χ² tests have a ~0.1 % false-alarm rate by construction.

**Cost (9,000 labels, official run):** 720,000 random bits, 45.3 MB global traffic, 198 measured rounds, 0.156 s, party peak RSS ≈ 85 MB, compile peak RSS 254 MB.

**Disclosure.** `negative diag` opens the public synthetic labels, offsets and negatives (test only). `negative prod` opens exactly three aggregate counters (violations, in-range, failures; expected 0 / N / 0).
Their values do not depend on the data unless the generator is broken; they would reveal a failure, not a label.
**Not done:** embedding the secret `y⁻` as a one-hot into the 784 pixels of a negative training row (10 secret equality tests). That is part of full-size training and must be tested there before claiming the whole negative-data path is private.
Party P0 supplies the labels in this test; in the real system the label owner supplies them. Whether the *plaintext baseline's* negatives are drawn with `randint` is unchanged (same distribution).

## 6. Ten-candidate all-layer inference

`infer diag|prod K`: for each image and each `c ∈ 0..9` the label pixels are set exactly as `add_label` does (first ten pixels zero, pixel `c` one; unit-tested, and equal to `src/baselines/ff.py::add_label` under torch),
all `10·K` rows go through one batched forward pass (candidate-major layout), goodness `g_l` is computed from the **pre-normalisation** activations of every layer, activations are normalised between layers with the stable scheme,
`S(c) = Σ_l g_l`, and the prediction is a secure argmax in which the **lowest label wins ties** (strict `>`; tested with 3-way ties, all-equal, negatives and 1-ulp leads; this is a stated project convention, implemented identically in the plain-Python reference `argmax_first`).
Model: the seed-42 `784-128-128` FF trained with the project baseline (final-epoch model, all-layer inference as Benchmark v1; 62.4 % validation accuracy on 1,000 images). 8 held-out MNIST **test** images were run.

| Check | Result |
|---|---|
| reference = baseline `FF.candidate_scores` (float32) | max score diff < 2e-4, same argmax (`test_python_float_reference_equals_baseline_float32_scores`, torch variant too) |
| MPC predictions vs float reference | **8/8 identical** (also 8/8 equal the true labels): `[2,1,1,3,7,6,8,3]` |
| MPC scores vs float reference | worst 17.3 ulp = 2.6e-4 (tolerance 38 ulp, calibrated); vs emulator ≤ 6 ulp |
| float top-2 gaps of these 8 images | 0.030 … 0.251 (≫ error) |
| `infer prod` | opens only the 8 predicted labels, identical to the diag-mode labels |

Cost for 8 images × 10 candidates (official): compile 1.0 s, run 0.30 s, 11.1 MB global (party 0: 4.1 MB, 2,485 measured rounds), party peak RSS ≈ 32 MB.
**Caveat:** score noise of ~2.6e-4 can flip a prediction when the true top-2 gap is smaller. In the 1,000-image validation audit 0.3–0.4 % of images (per seed) have a gap < 3e-4 and 0.7–0.9 % have a gap < 1e-3 (float32 scores), so a small fraction of MPC predictions may differ from the plaintext model. This is an upper-bound estimate; only 8 images were run under MPC.

## 7. Width-128 numerical range audit (plaintext float32, `audit/audit_summary.json`)

Benchmark-v1 FF profile trained with the baseline's `train_layer_epoch`, seeds 42/43/44, measured at init and after each layer on 1,000 validation images, positive (true label) and negative (uniform incorrect label). Dataset was read from `~/datasets/MNIST` (no download). Validation accuracy: 62.4 / 56.2 / 63.2 %.

| stage, layer | pre-ReLU | max activation | goodness g (min … max, median) | softplus input u | min non-zero ‖h‖ | non-zero acts < 2^-8 | rows with g→0 |
|---|---|---|---|---|---|---|---|
| init, L1 | −1.04…1.03 | 1.03 | 0.47 … 9.17, 2.4 | −7.1…7.2 | 0.685 | 0.85 % | 0 |
| init, L2 | −0.25…0.28 | 0.28 | 0.17 … 0.46, 0.27 | ±1.83 | 0.409 | 2.2 % | 0 |
| trained, L1 | −1.04…0.87 | 0.87 | 0.60 … 3.52, 1.95 | −1.5…1.4 | 0.774 | 0.93 % | 0 |
| trained, L2 | −0.27…0.55 | 0.55 | 1.57 … 2.40, 1.99 | −0.40…0.43 | 1.25 | 1.4 % | 0 |

* **Fixed-point range.** `sfix(16,31)` represents `|x| < 2^14` (resolution 2^-16). Largest goodness 9.2 (1,800× below the limit); largest pre-activation 1.04; weights ≤ 0.112, biases ≤ 0.29; per-batch gradients: `|dW|` ≤ 0.18, `|db|` ≤ 0.28. No overflow risk at width 128 for this profile. With pre-activations below 1.1 the unreduced matrix-product sums stay far below the 64-bit ring limit (≈ 2^33 in raw units).
* **Small activations.** Minimum non-zero activation 4.8e-8 — below the 1.5e-5 resolution, so such elements become exactly zero in MPC (inherent to `sfix`, not a bug); this does not affect the normalised row.
* **Update resolution (training risk).** At layer-2 epoch 5 the largest `|dW|` of a batch is 0.0034–0.0038 (≈ 220–250 ulp) and `lr·dW` (lr = 0.01) is ≈ 2.2–2.5 ulp at most; most entries are far smaller. The probabilistic truncation is unbiased (stochastic rounding), so the expected update is preserved, but the noise is comparable to the step. This must be examined in the first full-size training smoke test (section 16, condition 3).
* **Score ties.** Top-2 score gap is ≥ 2.4e-5 but < 1e-3 for 0.7–0.9 % of validation images (see section 6).

`tests/test_ff_prescale_ranges.py` encodes these conclusions (it reads `audit_summary.json`; skipped if the audit was not generated).

## 8. Softplus, sigmoid, reciprocal square root (real MPC, `math diag`)

| Primitive | Range | Worst error (official) | Worst over 10 runs | Tolerance |
|---|---|---|---|---|
| softplus (stable `relu(u)+log(1+e^{-|u|})`) | `|u| ≤ 8` (audit range ±7.2) | 4.08 ulp | 3.23 ulp | 7 ulp |
| softplus | `8 < |u| ≤ 24` | 1.31 ulp (characterisation) | | |
| sigmoid | `|u| ≤ 8` | 1.67 ulp | 2.27 ulp | 5 ulp |
| sigmoid | `8 < |u| ≤ 24` | 1.97 ulp (characterisation) | | |
| `1/sqrt(s)`, sqrt + division | s ∈ [1,128] | 5.8 ulp | 17.6 ulp | — |
| `1/sqrt(s)`, + one Newton step (**used**) | s ∈ [1,128] | 0.92 ulp | 1.23 ulp | 4 ulp |
| `InvertSqrt` (Lu et al.) | s ∈ [1,128] | 236 ulp | 236 ulp | rejected |

Over the whole grid (`2^-16 … 16000`) the Newton scheme is exact at small `s` and degrades above ≈ 1000 (2.5 % relative at 10,000; 12.8 % without Newton) — irrelevant to the selected normalisation (`s ≤ 128`) but a reason the old scheme (`g` up to 10^4) was fragile. Exponent range: `exp(−|u|)` with `zero_output=True` is validated to `|u| = 24`, three times the audited range; the exponent argument is never positive, so no overflow. References are the stable float formulas; under torch, `F.softplus`/`torch.sigmoid` agree to 1e-12 (torch returns the identity above threshold 20: ≤ 2e-9 difference there).

## 9. 784-128-128 forward smoke (`forward diag`)

Rows: 2 positive (true label embedded) + 2 negative (labels offset by 3 and 7), MNIST test images 0 and 1, trained seed-42 model, secret inputs from P0 (model) and P1 (rows); native `direct_mul` matrix products (`4×784 · 784×128`, `4×128 · 128×128`), strict ReLU, goodness, stable normalisation.

| Quantity | Error vs float reference (official) | Tolerance |
|---|---|---|
| layer-1 goodness (4 rows) | 5.9 ulp | 18 ulp |
| layer-2 goodness | 3.0 ulp | 18 ulp |
| normalised layer-2 (4 × 128) | 2.7 ulp | 12 ulp |
| normalised layer-1, row 0, first 16 | 3.6 ulp | 12 ulp |
| ‖normalised row‖² − 1 | 5.0 ulp | 12 ulp |

Measured cost: compile 1.01 s (peak RSS 52 MB, compiler-estimated 783 VM rounds — an estimate), run 0.132 s, party-0 data 1.10 MB / **1,037 measured rounds**, global 1.48 MB, party peak RSS 22.1–22.5 MB. Estimated and measured round counts are different quantities and are reported separately in the manifest (the compiler prints `inf` for some programs).
Neither number says anything about training or about BP.

## 10. Reference methodology and tolerances

`ff_prescale_reference.py` is pure Python and independent of MPC logs. Float references follow the baseline (`F.normalize(eps=1e-6)`, `candidate_scores`); emulators quantise to 2^-16 and model the new normalisation, but not the real approximation error of `exp/log/sqrt/div` nor the random truncation bit — they are context, never proof.
Tolerances (`TOLERANCE_ULPS` in `verify_ff_prescale.py`) follow the Tiny-v1 rule: `max(4, ceil(2 × worst error over 10 independent real runs of the whole set))` ulp per class, calibrated on `calibration/` **before** the official run; the statistical tests use χ² p = 0.001 critical values. The `P07` (inference) tolerance is larger because the float reference uses the unquantised trained weights while MPC quantises them to 2^-16; the emulator, which models that quantisation, is within 3–6 ulp of MPC.
The `P01:v0_defect` rows are *characterisation of a known defect* (they pass when the old scheme fails), not claims that the old scheme is correct.

## 11. Test results

| Command | Outcome |
|---|---|
| `python3 -m unittest tests.test_ff_prescale_{reference,program,verification,ranges}` (system python, `MP_SPDZ_ROOT` set) | 57 tests OK, 2 skipped (torch-only tests) |
| same with `~/venvs/mp-spdz-ml/bin/python` | 57 OK, 0 skipped |
| full suite, venv python | 165 tests OK, 1 skipped (YAML config test; no PyYAML in the venv) |
| MPC verification of the official run (`verify_ff_prescale.py`) | 82/82 checks pass |
| the same final verifier on the 10 calibration runs | 82/82 in 9 runs; 81/82 in one run (`calib_9`: single-run offset χ² = 26.9 > 26.12, discussed in section 5) |

Compile tests (`CompileTests`) compile every mode with MP-SPDZ. Verification tests feed deliberately wrong logs (norm error, old scheme not failing, softplus error, wrong tie rule, negative equal to true label, biased offsets, non-zero violation count, label leakage in prod mode, forward/inference errors, wrong prediction, score leakage in prod inference) and require rejection.
System-python full suite still has 5 pre-existing torch import errors (unchanged from before this work).

## 12. Evidence and exact commands

```
export MP_SPDZ_ROOT=~/MP-SPDZ
~/venvs/mp-spdz-ml/bin/python scripts/ff_prescale_audit.py --output-dir results/mpc/ff/pre_scaling/SECURE-FF-PRESCALE-v1/audit
python3 scripts/ff_prescale_experiment.py --run-id <new-unique-id>        # inputs, 10 compiles+runs, verify, tests, manifest
python3 scripts/ff_prescale_negative_repeat.py --inputs <run>/inputs/negative --runs 100 --out <file>.json
```
Per mode (`runs/<mode>/`): `command.txt` (exact compile and run commands: `python3 compile.py -M -E ring ff_prescale <args>` and `Scripts/ring.sh <schedule> -IF <inputs>/Input`, which is what `compile-run.py -M -E ring` executes), `compile_stdout.log`, `compile_stderr.log`, `compile_time.txt`, `run_stdout.log`, `run_stderr.log`, `run_time.txt`, `rss_kb.txt`, `party{0,1,2}.log`.
`manifest.json` holds experiment ID, git HEAD + dirty file list (nothing was committed), SHA-256 of every source/test/config, audit-input hashes, input hashes and token counts, bytecode hashes, software versions, per-run statistics, and test outcomes.
Memory is the per-party peak RSS (`/usr/bin/time`); rounds are the runtime-counted rounds of party 0, separate from the compiler's estimate.

## 13. Communication / memory summary (official run, all from the manifest)

| Mode | Compile s | Run s | Global MB | P0 rounds | Party peak RSS MB |
|---|---|---|---|---|---|
| norm (v0+v1, 19 rows) | 4.96 | 0.617 | 1.26 | 5,765 | 38 |
| normbench v0 / v1 | 0.52 / 0.59 | 0.025 / 0.047 | 0.269 / 0.868 | 277 / 521 | 18.4 / 18.9 |
| math | 1.68 | 0.067 | 0.70 | 709 | 20.5 |
| negative 9,000 (diag / prod) | 3.88 / 0.11 | 0.156 / 0.116 | 45.3 / 44.6 | 198 | 85 / 63 |
| forward (4 rows) | 1.01 | 0.132 | 1.48 | 1,037 | 22 |
| infer (8 images) diag / prod | 1.02 / 0.94 | 0.303 / 0.310 | 11.12 / 11.12 | 2,485 | 32 |

Local loopback on one WSL2 host; the runtime reports that communication latency dominates. No Secure BP comparison is implied.

## 14. Security and disclosure

Semi-honest, honest-majority (≤ 1 corrupted party), Rep3 Ring; no malicious security, no formal proof, no claim of zero leakage from truncation or from the fixed-point approximations; the project's qualified probabilistic-truncation statement stands unchanged (defaults untouched; a source-level test forbids `use_trunc_pr`, `round_nearest`, `use_edabit`, `program.use_split` in the new program).

| Mode | What is opened | Why it is acceptable here |
|---|---|---|
| `norm`, `math`, `forward` | all outputs (inputs are public synthetic fixtures or public MNIST test images + a model trained on public data) | verification; not evidence that the same openings are safe for private data |
| `normbench` | one checksum | cost measurement |
| `negative mapping` | y, r, y⁻ (public synthetic pairs) | mapping test |
| `negative diag` | labels (public pattern), offsets, negatives, histogram, 3 counters | distribution test on a public pattern |
| `negative prod` | 3 aggregate counters only | expected 0 / N / 0 |
| `infer diag` | 10 candidate scores per image + predictions | verification on public images |
| `infer prod` | predicted labels only | the intended output; verified equal to diag |

Secret computations (normalisation, argmax, negative generation, forward pass, softplus) contain no `reveal`/`print` (source-level test). Aggregate outputs on tiny batches can still leak (e.g. one loss over 2 examples); that remains true for the Tiny v1 `prod` mode and must be revisited for real data. The negative generator's security is claimed only under the Rep3 randomness assumption stated in section 5.

## 15. Remaining limitations / blockers

* Secret `y⁻` → one-hot embedding into training rows is not implemented/tested (section 5).
* Only 8 images were inferred under MPC; the 0.3–0.9 % near-tie flip rate is an estimate from plaintext gaps.
* Normalisation costs ≈3.2× the old communication; rounds are independent of batch size only because the transposed max-tree is batched.
* The compiler's round estimate printed `inf` for some programs (`norm`, `infer`, `normbench v1`); measured rounds are available for all.
* No exact untruncated `Σv²` variant and no per-element-division variant were evaluated.
* The `ff_tiny.mpc` normalisation remains the (defective for tiny rows) v0 scheme by design; it must not be reused for full-size work.
* Late-training update resolution (section 7) is unvalidated under MPC.
* `Stage C` remains incomplete; no training, no controlled comparison.

## 16. Go / no-go

| Component | Status | Evidence |
|---|---|---|
| Tiny v1 evidence | re-verified, preserved | section 1, `reverify_20261122/` |
| small-activation normalisation | **fixed and validated** (≤ 1.5 ulp on all 19 fixtures) | section 4 |
| all-zero normalisation | correct | `P01:v1:all_zero`, `T11:l2_zero_row` in Tiny |
| secure negative generation | **implemented and MPC-tested** (label embedding pending) | section 5 |
| 10-candidate inference | **implemented and validated** (8/8, ties defined) | section 6 |
| width-128 range | measured, safe | section 7 |
| softplus/sigmoid stability | validated over measured and 3× larger range | section 8 |
| reciprocal square root | validated in the operating range, Newton step required | section 8 |
| 784-128-128 forward smoke | compiled and executed | section 9 |
| tests, manifest, documentation | complete | sections 11–13 |

**Decision: conditional GO** to start implementing the full-size Secure FF training program on the comparison model, because every numerical or correctness issue identified here is either resolved or measured and none requires changing the fixed-point or protocol configuration.
Conditions, to be checked early in the training work (do not start a long run before them):
1. use `l2_normalize_rows_v1`, never the Tiny v0 normalisation;
2. implement and MPC-test the secret one-hot embedding of `y⁻` before any claim that the negative-data path is private;
3. run a one-batch training smoke test and compare `lr·dW` updates against the plaintext reference at early *and late* training states (section 7 resolution risk); if the stochastic-rounded updates diverge, present the measured trade-off and wait for authorisation before changing precision;
4. keep production-mode openings to aggregates and re-evaluate aggregate leakage for the real batch size.
