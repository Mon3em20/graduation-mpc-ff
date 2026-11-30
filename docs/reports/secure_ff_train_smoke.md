# Secure FF training integration gate (`SECURE-FF-TRAIN-SMOKE-v1`)

Status: **conditional GO** for implementing multi-batch full-size Secure FF training (section 12).
This is a one-batch smoke test on public MNIST training data and plaintext-trained checkpoints. It is not Stage C,
not full training, and not a comparison with Secure BP (which has not started).

Scope note: the task text that reached me ended inside Priority B ("Explain the fallback."). I implemented Priorities A and B as written
and, following the stated objective (resolve the four open items and build a reproducible training smoke test), the training smoke test.

Evidence root: `results/mpc/ff/training_smoke/SECURE-FF-TRAIN-SMOKE-v1/`

| Part | Path |
|---|---|
| Official run (compile + 3-party runs + verification + tests) | `official/official_20261123_a/` (`manifest.json`) |
| Tolerance calibration (2 full runs, 80 verified executions) | `calibration/` (`calibration_summary.json`) |
| Plaintext fixtures: 3 checkpoints, one batch, scenarios | `fixtures/` |
| Plaintext rounding-resolution emulation (NOT MPC) | `noise_study/noise_study.json` |
| 400-run sampler repeat | `observations/sampler_repeat_400runs.json` |
| Source | `mpc/programs/ff/ff_train_smoke.mpc`, `scripts/reference/ff_train_smoke_reference.py`, `scripts/{prepare_,verify/verify_,run_,}ff_train_smoke*`, `configs/ff_train_smoke.yaml` |

## 1. Existing work verified before any change

`git status` showed only the previous tasks' files (branch `feature/secure-ff-tiny`, HEAD `ef00de1`, nothing committed). Every SHA-256 in the Tiny v1 and
Pre-Scaling v1 manifests still matches the files on disk (no source changed since those runs), their stored verifications are 69/69 and 82/82,
and `ff_tiny.mpc` / `ff_prescale.mpc` are untouched. The new program is a separate file; the seven validated functions
(`rsqrt_newton`, `rows_max_abs`, `l2_normalize_rows_v1`, `softplus_and_sigmoid`, `negative_from_offset`, `load_model`, `affine_relu`) are copied
**verbatim** from `ff_prescale.mpc` and a unit test asserts the bodies are byte-identical. No Secure BP file was touched; `Player-Data/Input-P*-0`
was not read or modified (hashes identical before/after). Configuration unchanged: MP-SPDZ v0.4.4 `113c4e4…`, Rep3 Ring, 3 parties, semi-honest,
honest majority, 64-bit ring, `sfix(16,31)`, `-M -E ring`, default probabilistic truncation.

## 2. Priority A — secret one-hot negative inputs (implemented, MPC-tested)

`onehot(label)` computes `e_j = [label == j]` for `j = 0..9` with secret equality tests (`sint.equal(j, bit_length=6)`); `embed_row` copies the image and overwrites
its first ten features with `sfix(e_j)` (`oh[j][idx] * 65536` = 1.0 or 0.0 in `sfix(16,31)`), exactly `add_label()` of `src/baselines/ff.py`. Positive rows use the secret one-hot of the
true label, negative rows the one-hot of `y⁻ = (y + r) mod 10`. Neither `y`, `r`, `y⁻` nor the one-hot is opened outside the diagnostic modes.

Results (`official/…/runs/embed_*`, verification rows `A01…A10`; the 90 fixtures are all 10 labels × 9 offsets; the images have non-trivial first ten features (0.25 + (j+1)/64), so a missing overwrite is detectable):

| Required check | Result |
|---|---|
| every label 0..9, every offset 1..9, all 90 combinations (public synthetic offsets, `embed det`) | each pair exactly once; negative = `(y+r) % 10` for all 90 |
| secret negative never equals the true label, always in 0..9 | 0 violations (also under the secure sampler, `embed rand`) |
| exactly one active one-hot element, at the index of `y⁻` | all 90 rows, det and rand |
| pixels 10.. unchanged | max diff 5e-8 (print precision of 7 decimals) |
| first ten features fully overwritten | head == one-hot in every row; originals were neither 0 nor 1 |
| full negative and positive rows equal the independent Python reference | max diff 5e-8 |
| production mode | `embed prod` opens only 5 counters (one-hot count, index check, differs-from-true, tail intact, sampler failures) = 90/90/90/90/0 for all three label patterns |
| cost independent of the labels | labels all 0 / all 9 / mixed: identical data (7.40 MB global), identical rounds (138) |

Cost: 90 embeddings with secure sampler, production counters: 7.40 MB global, 138 measured rounds, 0.043 s.

## 3. Priority B — audit of the random rejection sampler

Code audited: `candidate_from_bits`, `select_first_accepted`, `secure_offsets` (restructured only so the selection logic can be tested with supplied bits; the arithmetic is the validated one).

| Question | Finding (evidence) |
|---|---|
| 1. Secret, protocol-generated random bit? | Yes: `sint.get_random_bit()` = `BIT` instruction; Rep3 Ring generates each bit as the XOR of one bit input by each of `n−1 = 2` parties (`Protocols/Replicated.h:61`, `buffer_bits_from_players` / `buffer_ring_bits_without_check`, `Protocols/ReplicatedPrep.hpp:672-737`). |
| 2. Unknown to every individual party? | Under the stated model (semi-honest, ≤ 1 corrupted party) yes: each contributor knows only its own bit, and the pair rotates (`base_player++`). It is **not** hidden from two colluding parties (outside the threat model). |
| 3. Secret-dependent execution time? | No: the code has no secret-dependent branch or loop (static unit test), the sampler takes no secret input, and the production embedding costs the same bytes and rounds for different labels (`A10`). |
| 4. Does a variable number of attempts leak acceptance? | There is no variable number of attempts: all `TRIES = 10` candidates are always evaluated and the first accepted one is selected by secret arithmetic (`first = accept * none_yet`). The acceptance pattern stays secret-shared and is never opened. |
| 5. Fixed or variable retry policy? | Fixed: 10 candidates of 8 bits (80 random bits per label), compile-time constant. |
| 6. All candidates rejected? | Probability `(4/256)^10 = 8.7e-19` per label. A secret failure flag is set, `r = 1` is used (so `y⁻ ≠ y` still holds), and the sum of flags is reported as an aggregate (`AGG.failures`; opening it reveals only that a fallback happened). |
| 7. Fallback biased? | Yes, minimally: offset 1 gains exactly `8.67e-19` probability mass; total-variation distance from uniform `7.7e-19` (exact `Fraction` computation in `test_exact_output_distribution_and_fallback_bias`). |
| 8. Fresh randomness per sample? | Every (label, try, bit) is a distinct element of its own `get_random_bit` vector, each consumed once from the preprocessing buffer. Opened-bit test: 2,000 samples × 80 bits, no repeated sample, per-position bias, all 3,160 pairwise correlations and lag-1 serial correlation below the Bonferroni critical |z| = 5.12 (max 2.73 / 4.13 / 3.96). |
| 9. Party-specific bits independent? | By the protocol assumption (each party's bit comes from an OS-seeded `SeededPRNG`); the tests above would catch gross dependence but cannot prove independence. |

**No redesign was necessary**: the 252-value rejection rule and the fixed-work selection stay. Verification beyond the earlier statistics:

* **Deterministic logic test under real MPC** (`sampler det`, 429 cases with supplied secret bits): every possible first byte (0..255), first acceptance at every try 0..9, all-rejected → fallback `r = 1`/`fail = 1` (2 cases), last-try acceptance, 160 random sequences — **0 mismatches** with the plaintext definition `accept = u < 252`, `r = 1 + u mod 9`, including the per-candidate accept bits and `r` values.
* **Distribution**: 9,000 secure offsets in the official run: χ²(8) = 7.03 (critical 26.12). 400 further independent executions (`observations/sampler_repeat_400runs.json`): mean χ² 7.88 (expected 8), max 22.9, 20 runs above the 5 % and 4 above the 1 % critical values (expected 20 and 4), none above 0.1 %, pooled 3.6 M draws χ²(8) = 7.03, 0 failures. (A single-run χ² test has a ~0.1 % false-alarm rate by construction; the earlier pre-scaling evidence disclosed one such event.)
* Cost: 9,000 labels: 43.2 MB global, 176 measured rounds, 0.110 s.

## 4. Training step design (what is computed)

`ff_train_smoke.mpc train <diag|prod> <L1|L2|L12> 128 <fixed|secure>`: B = 128 positive and 128 negative rows (256 × 784), one **local** FF SGD step per updated layer,
exactly the baseline's objective (`mean softplus(θ − g⁺) + mean softplus(g⁻ − θ)`, θ = 2, strict ReLU, goodness before normalisation, lr 0.01).
For layer 2 the layer-1 output is recomputed with layer 1's *current* parameters and normalised with `l2_normalize_rows_v1`; no gradient crosses layers.
Gradient: `dZ'_i = h_i · c_i` with `c = −2σ(θ − g⁺)` / `+2σ(g⁻ − θ)` (no `1/B`), `dW' = Xᵀ dZ'` (one native `direct_trans_mul`), `db' = Σ dZ'`.

**Update-resolution design (the reason for the constants).** The step is `W ← W − (lr/B)·dW'` with `lr/B = 0.01/128 = 5.12 ulp`; storing that as one `sfix` constant would be 5 ulp (−2.3 %).
It is therefore applied as `(dW' · 0.64) · 2⁻¹³` (`0.64 = (lr/B)·2¹³` is exact to 9e-7, `2⁻¹³ = 8 ulp` is exact), the same idea as the matched BP program's `(0.05·grad)·(1/B)`. Deferring `1/B` also keeps `dZ'` of order 1 instead of ~10⁻³ (which would lose 0.4 % of every `dZ` to quantisation).
The final product is truncated by the runtime's probabilistic (stochastic, unbiased) truncation — not changed.

## 5. Training smoke results (real 3-party MPC; official run, 139/139 checks)

Fixtures: Benchmark-v1 FF (seed 42) checkpoints after init / layer 1 (5 epochs) / layer 2 (5 epochs) and the first batch of the seed-42 shuffled loader. Scenarios with supplied
offsets (`fixed`, public synthetic) were executed 10× each (independent real executions) so the stochastic rounding can be analysed.

| Scenario | Update | Forward/loss vs emulator (worst ulp) | Update error vs rounding model (max, ulp) |
|---|---|---|---|
| S1 init, L1 then L2 | layer 1, layer 2 | goodness 5.0 / 3.0, loss 1.0 / 0.02 | 1.84 / 1.00 |
| S2 layer 1 after 5 epochs | layer 1 | 4.0, 0.98 | 1.58 |
| S3 layer 2 at init | layer 2 | 2.0, 1.03 | 1.00 |
| S4 layer 2 after 5 epochs (**late**) | layer 2 | 6.0, 0.99 | 1.00 |
| S5 init, **secure random negatives** (offsets opened in diag, replayed by the reference) | both | goodness 5.0 / 4.0, loss 1.0 / 1.0 | 1.0 / 1.0 |

Tolerances (G 19, U 15, L 4, R 4 ulp) were calibrated on 80 independent executions *before* the official run (worst observed 9.0 / 7.0 / 2.0 / 1.8 ulp). The "rounding model" is: the update equals the emulator's expected step plus unbiased stochastic rounding.
It is confirmed quantitatively: the observed rms of the update error divided by the rms predicted from the fractional parts of the exact step is **0.998 / 1.000 / 0.999 / 0.997 / 1.007** (S1 L1 / S1 L2 / S2 / S3 / S4; all within 1 % of 1.0), the mean error has |z| ≤ 1.95, and the mean of 10 independent runs converges as `1/√10` (ratio 1.005 / 1.009 / 1.003 / 0.989 / 0.999), i.e. the updates are unbiased.
Production runs (S6–S8) open only `AGG.loss_<layer>` and `AGG.failures`; S8 (supplied offsets) matches the emulator within 2 ulp, S6/S7 (secure negatives, offsets unknown) lie within 2.0 σ of the 200-draw reference loss distribution.

### 5.1 The resolution risk, measured (`C10`, `C11`)

| Scenario | exact step: rms / max (ulp) | entries below ½ ulp | single-step cosine with the exact update | cosine of the mean of 10 runs |
|---|---|---|---|---|
| S1 init, layer 1 | 13.0 / 115 | 50 % | 0.9997 | 1.000 |
| S1 init, layer 2 | 2.13 / 22.9 | 60 % | 0.987 | 0.999 |
| S2 layer 1, 5 epochs | 1.12 / 24.2 | 69 % | 0.965 | 0.996 |
| S3 layer 2, init | 1.88 / 15.1 | 54 % | 0.982 | 0.998 |
| **S4 layer 2, 5 epochs** | **0.23 / 3.07** | **95 %** | **0.674** | 0.945 |

* In the late layer-2 state 95 % of the exact per-step updates are below half an ulp and the rounding noise (rms 0.25 ulp) is as large as the signal (rms 0.23 ulp): a **single** MPC step is noise-dominated (cosine 0.67), but unbiased, and averaging 10 steps restores a cosine of 0.945.
  The 0.3–0.5 % of entries with an exactly zero update confirm the update is stochastic, not truncated to zero.
* **Plaintext emulation of the update rounding only (NOT an MPC measurement)** (`noise_study.json`; baseline training loop, 3 seeds, 5 epochs): validation accuracy (all-layer inference) differs from float SGD by ≤ 0.1 pp with stochastic grid updates (layer 1 and layer 2) and ≤ 0.2 pp with deterministic round-to-nearest, final local loss by ≤ 1.7e-5 (stochastic) / ≤ 2.8e-4 (nearest). Forward/gradient quantisation is not emulated in that study (the MPC checks above cover them for a single step), and multi-step accumulation under MPC was not run.

Conclusion for the open item: updates at `lr = 0.01` are within `sfix(16,31)` resolution *in expectation* and the real runtime reproduces the rounding model exactly; whether the per-step noise matters over a full schedule must be confirmed with a multi-batch MPC run (condition 2 below). No precision change is proposed or made.

## 6. Cost (official run; local loopback, 3 processes, one WSL2 host)

| Run | Compile s (peak RSS) | Run s | Global MB | P0 measured rounds | Party peak RSS MB |
|---|---|---|---|---|---|
| S1 both layers, 128 batch, supplied offsets | 10.8 (556 MB) | 0.96 | 51.6 | 5,910 | 168 |
| S2 layer 1 only | 7.8 (512 MB) | 0.47 | 24.7 | 2,097 | 136 |
| S4 layer 2 only | 3.7 (159 MB) | 0.56 | 28.7 | 4,051 | 68 |
| S6 both layers, **secure** negatives, production openings | 9.0 (518 MB) | 0.91 | 49.3 | 5,930 | 149 |
| S8 same with supplied offsets | 8.9 (517 MB) | 0.89 | 48.7 | 5,904 | 148 |

The sampler + secret embedding of 128 labels cost ≈ 0.6 MB and 26 rounds per batch (S6 − S8). Compiler round estimates printed `inf` for several programs and are recorded separately from the runtime-counted rounds. `sampler bits` needs 1.3 GB at compile time (80 × 2,000 openings); no other mode exceeds 556 MB. These are one-batch figures; no throughput or Secure-BP comparison is implied.

## 7. Tests

| Command | Outcome |
|---|---|
| `python3 -m unittest tests.test_ff_train_smoke_{reference,program,verification}` (system python, `MP_SPDZ_ROOT` set) | 46 tests OK, 21 skipped (numpy/torch-only tests) |
| same with `~/venvs/mp-spdz-ml/bin/python` | 46 OK, 0 skipped |
| full suite, venv python | 211 tests OK, 1 skipped (YAML config test; no PyYAML in the venv) |
| MPC verification of the official run | 139/139 checks pass; the same verifier passes 139/139 on both calibration runs |

Verification tests feed deliberately wrong logs and require rejection: negative equal to the true label, two active one-hot entries, head not overwritten, altered tail, production leakage, label-dependent cost, wrong selection / missing fallback,
correlated or repeated random bits, biased offsets, wrong-sign / missing / 10 %-biased updates, wrong goodness or loss, and disclosure in production training. The compile test builds every mode with MP-SPDZ.
During development one reference-range check for the secure-negative production loss (60 draws) was too tight and flagged a loss 2σ from the mean; it was replaced by a 200-draw mean ± 5σ test before the official run.

## 8. Disclosure

| Mode | Opened | Safe because |
|---|---|---|
| `sampler det/bits/dist`, `embed det/rand`, `train diag` | test vectors, bits, labels, offsets, negatives, losses, updated parameters | public synthetic fixtures / public MNIST training data and a model trained on public data; **no evidence that the same openings are safe for private data** |
| `embed prod` | 5 integrity counters | expected 90/90/90/90/0; they reveal a failure, not a label |
| `train prod` | one batch-mean loss per updated layer + failure count | aggregate over 128 examples; still a function of the batch and the model, to be re-evaluated for real data |

`y`, `r`, `y⁻` and the one-hot vectors never appear in a production-mode output (source-level tests). The qualified probabilistic-truncation statement stands; defaults untouched (forbidden tokens are asserted absent from the source). No malicious security, no formal proof, no zero-leakage claim.

## 9. Limitations and open items

* One batch per scenario (≤ 2 layer updates). Accumulation over hundreds of steps under MPC, and the effect on accuracy, are not validated.
* Data ownership is simplified (P0 model, P1 images+labels, P2 supplied offsets in fixed mode); the project's index-modulo-3 ownership and shuffling are not exercised.
* Plain-text-trained checkpoints are used; training from an MPC-initialised model is untested.
* The loss aggregate over 128 examples and the failure counter are the only production openings; their leakage for real data is unassessed.
* Single-step update noise in late layer 2 is as large as the signal (section 5.1); the plaintext emulation suggests it is harmless but is not an MPC result.
* Secure BP comparison has not started.

## 10. Reproduction

```
export MP_SPDZ_ROOT=~/MP-SPDZ
~/venvs/mp-spdz-ml/bin/python scripts/ff_train_smoke_fixtures.py --output-dir <fixtures-dir>        # plaintext fixtures
python3 scripts/ff_train_smoke_experiment.py --run-id <new-unique-id> --reps 10                     # compile, 3-party runs, verify, tests, manifest
python3 scripts/ff_train_smoke_sampler_repeat.py --inputs <run>/inputs/sampler_dist --runs 400 --out <file>.json
~/venvs/mp-spdz-ml/bin/python scripts/ff_train_smoke_noise_study.py --output <file>.json          # plaintext emulation
~/venvs/mp-spdz-ml/bin/python scripts/ff_train_smoke_calibrate.py --runs <run>/runs ... --fixtures <fixtures-dir> --out <file>.json
```
(`ff_train_smoke_experiment.py` reads the fixtures from the evidence root; the fixture script refuses to overwrite an existing directory.)
Each run directory holds `command.txt` (exact `python3 compile.py -M -E ring ff_train_smoke <args>` and `Scripts/ring.sh <schedule> -IF <inputs>/Input` commands), compile and run logs, timing, per-party RSS and the three party logs; `manifest.json` records the git HEAD and dirty list, SHA-256 of every source/test/config and fixture, input hashes and token counts, bytecode hashes, versions, statistics and test outcomes.

## 11. Go / no-go

| Item | Status | Evidence |
|---|---|---|
| Tiny v1 / Pre-scaling v1 evidence | verified, preserved | section 1 |
| Secret one-hot negative inputs | **implemented, 90 combinations MPC-tested, production counters** | section 2 |
| Rejection sampler security audit | **9 questions answered, no redesign needed**, logic tested on 429 deterministic cases, 400-run distribution | section 3 |
| Layer-wise update at 784-128-128, batch 128 | **executed on 3-party MPC, matches the rounding model** | section 5 |
| Update resolution | **measured**: unbiased, noise = model; late layer 2 single-step SNR ≈ 1 | section 5.1 |
| Production-style openings | aggregates only, verified | sections 5, 8 |
| Secure BP comparison | not started | — |

## 12. Decision: conditional GO for multi-batch full-size training

The four open items are resolved or measured and none requires changing precision, protocol or truncation. Conditions before claiming a trained model:
1. keep `l2_normalize_rows_v1`, the `(dW'·a)·2⁻ˢ` step and the fixed-work sampler exactly as validated here (copied-function tests guard this);
2. first run a **multi-batch MPC training loop on a small schedule** (e.g. one epoch of layer 2 from the post-layer-1 checkpoint, evaluated with the validated 10-candidate inference) and compare with the plaintext baseline *before* any full run — this is the only way to confirm that unbiased but noisy late-stage updates do not hurt accuracy under MPC;
3. use the project's data ownership/shuffling for the real run and re-assess the aggregate-loss and failure-counter openings for real data;
4. do not start Stage D profiling or any BP-versus-FF cost claim from these one-batch numbers.
