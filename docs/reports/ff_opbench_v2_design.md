# FF-OPBENCH-v2: isolated operator micro-benchmark — design (Phase 8, seed-42 track)

Date: 2026-11-30. Written for: the thesis author, who must authorise the first synthetic run.
**Status: prepared and statically verified only. Nothing was compiled, emulated or run.** The programs are Python-syntax-checked and text-tested; that is *not* evidence that MP-SPDZ compiles them.

## 1. What the audit of the old `ff_opbench.mpc` (v1) found

I checked each point of the brief against the file actually in the repo (`mpc/programs/ff/ff_opbench.mpc`, sha256 42b69fa7…):

| Brief item | Finding in the repo | Action |
|---|---|---|
| A. timers around groups in one executable | **Partly valid.** MP-SPDZ v0.4.4 `START/STOP` (Processor/Instruction.hpp:1339–1345) snapshot the *calling thread's own* `P.total_comm()` and `Proc.stats`, and `TimerWithComm::stop` adds the delta (Tools/TimerWithComm.cpp). So a timer's "MB / rounds" **is** a genuine *party-0, this-thread* delta between the two instructions (confirmed by the recorded logs: consecutive "Starting/Stopped timer" lines carry cumulative deltas). It is **not** global traffic, includes preprocessing generated live inside the region, and cannot split preprocessing from online cost for Rep3 Ring. Global bytes exist only as one program-end counter, which v1 could not attribute. | Replaced by isolated executables (below); the timer is kept as a *second, independent* attribution. |
| B. placeholder `variant_negative_onehot_by_public_shift` | **Not present** in v1 (grep: no match); candidate C was simply not benchmarked. | Implemented for real (`neg_onehot_public_shift`) and tested against a Python reference. |
| C. labels from a 4-bit random int | **Valid.** `sint.get_random_int(4)` ranges 0..15. (EQZ cost is data-independent, but the labels were not valid classes.) | Labels are now `regint.get_random(32) % 10`, offsets `1 + regint.get_random(32) % 9` (§4). |
| D. checksum is a constant-false branch printing 0 | **Not what v1 does**: it revealed `sum(sinks)` of real synthetic results. It *is* however a meaningless check (a sum of random numbers that nothing compares). | Replaced by a statistical sanity check plus an exact correctness self-test (§5). |
| E. relevance | v1 contained primitives (`exp2`, `division`, `log`, `sqrt`, `rsqrt`, random bits) that are internals of the real blocks, not separate program operations. | Removed as stand-alone groups; every v2 group names its counterpart in the real program (§3). |

`ff_opbench.mpc` / `build_ff_opbench.py` / `test_ff_opbench.py` are left untouched (history). **Superseded — do not run v1.**

## 2. Measurement method

Each group is one file `mpc/programs/ff/opbench_v2/ffob_<group>.mpc`, compiled in two modes (`program.args[1]`):

* `op`: synthetic setup → `start_timer(1)` → operator → `stop_timer(1)` → sanity check (opens 2 synthetic scalars).
* `null`: **identical** code and compile flags, but the operator is not executed (a zero template of the result's shape feeds the same check).

Reported per group (all from party-0 logs of a 3-party local Rep3 Ring run; repeat 3×):

| Quantity | Source | Kind |
|---|---|---|
| operator wall time, party-0 sent MB, rounds, CPU s, communication s | `Time1 = …` line of the `op` run (timer delta) | **measured**, party 0, includes live preprocessing |
| party-0 MB and rounds, independent check | `Data sent` of `op` minus `null` | measured; must agree with the timer to within the check-opening bytes (`timer_vs_total_diff_mb`) |
| **global** MB (all parties) | `Global data sent` of `op` minus `null` | measured |
| compile wall time | `/usr/bin/time` around `compile.py` (per mode) | measured |
| preprocessing vs online split | **not available** for Rep3 Ring in this build | reported as "not separable" |
| rounds | `rounds` field (party-0 communication rounds) | measured; round counts are a property of dependency depth, not element count |

What this does **not** give: a per-operator separation inside a group, or any claim about the full training run — summing groups is an *estimate*; the composite `fwd_l2_*` groups measure the real baseline-vs-FixedNorm forward pass directly, and the `null`-subtraction is exact only up to run-to-run variation (reported as min/median/max of 3).

Not nested, single-threaded (`unlimited_compilation`, no `@multithread`/`@for_range_opt_multithread`), each timed region is its own basic block (`start_timer` opens one), so no round merging across groups.

## 3. Groups and the real operation each one mirrors (shapes of the full SECURE-FF program)

| Group | Real counterpart (ff_matched.mpc) | Shape |
|---|---|---|
| `cmp_gt0`, `relu`, `mul_elementwise` | ReLU mask / strict ReLU / secret×secret products in `train_layer`, `affine_relu` | 256×128 |
| `matmul_fwd_l1`, `matmul_fwd_l2` | `X.direct_mul(W)` layer 1 / 2 | 256×784·784×128; 256×128·128×128 |
| `matmul_bwd_l1`, `matmul_bwd_l2` | `X.direct_trans_mul(dZ)` | 784×256·256×128; 128×256·256×128 |
| `weight_update_l1` | `W − (dW·A_FIX)·S_FIX` (2 public-constant products; constants for lr 0.03, B 128) | 784×128 |
| `goodness_dots` | `h.dot(h)` per row | 256 rows |
| `softplus_sigmoid` | `softplus_and_sigmoid(U)` (baseline loss, 256 values) | 256 |
| `symba_sigmoid` | **Candidate A**: `sigmoid_only`, 128 pair margins, no log | 128 |
| `rows_max_abs`, `l2norm_train`, `l2norm_infer` | `rows_max_abs`, `l2_normalize_rows_v1` between layers (training batch / inference chunk) | 256×128; 500×128 |
| `fixednorm_fold_w2` | **Candidate B** one-off `W2·cfix(c)` (once per run) | 128×128 |
| `neg_sampler`, `neg_from_offset`, `onehot_pos` | `secure_offsets`, `negative_from_offset`, `onehot` (baseline does onehot twice/batch) | 128 labels |
| `neg_onehot_public_shift` | **Candidate C** (real implementation; expected ≈ 0 bytes, doubles as a check of the method) | 128 labels |
| `fwd_l2_train_{baseline,fixednorm}` | layer-2 training forward: `affine_relu(L1) → [l2_normalize] → affine_relu(L2) → goodness` | 256 rows |
| `fwd_l2_infer_{baseline,fixednorm}` | `evaluate()` chunk: same chain + `g1+g2` | 500 rows |

The L2-normalisation saving of Candidate B is read from (a) `l2norm_train/infer` directly and (b) the composite baseline − fixednorm difference; (b) is the number to quote.
Not benchmarked on purpose: `exp2`/`log`/`sqrt`/division alone (internals of the blocks above), checkpoint selection and data loading (identical in both arms).

## 4. Synthetic data, labels, randomness

* No dataset, model, private bundle or persistent party-data is read or written (static test greps for `input_from`, `Player-Data`, `Input-P`, `open(`, `mnist`).
* Matrices: `sfix.get_random(lo, hi, size=…)` secret randomness (data-independent protocols; identical setup in both modes cancels in the subtraction).
* Labels: `regint.get_random(32) % 10` → 0..9. `regint.get_random` is *public* randomness from the jointly seeded `shared_prng` (all parties and thus an adversary corrupting one party know it); for benchmark labels that is irrelevant because only cost is measured and the protocols are data-independent. Bias: 2³² mod 10 = 6, so the class probabilities differ by ≤ 2⁻³² (static test). Offsets `1 + (·) % 9`: same bound. The `onehot_pos` check (sum must equal exactly 128) fails if any label leaves 0..9.
* Candidate C in the *real* program needs the offset stream to be public and independent of the labels and data; the plaintext lab (`neg='public_offset'`) drew it from an independent stream. A leakage argument for using the shared PRNG in training has **not** been written and remains open (§7).

## 5. Verification built into the programs

* `ffob_selftest.mpc` (compile once, run once): public deterministic constants (multiples of 2⁻⁸), 13 operators (ReLU, `rows_max_abs`, `l2_normalize_rows_v1` incl. a zero row, softplus, sigmoid via both functions, one-hot, negative label, negative one-hot baseline and public-shift, fixed-scale fold, weight-update chain, goodness dots). Outputs are revealed (synthetic, public by construction) and compared offline to `ffob_selftest_expected.json` with explicit tolerances; baseline and public-shift negatives must be identical.
* Group sanity check (both modes, same cost): reveals `Σ result` and `Σ result²` of the synthetic result; `scripts/ffob_parse_log.py` compares the mean square to an analytic/Monte-Carlo expectation band [0.5×, 2×], the bit balance for `cmp_gt0`, and the exact count of ones for one-hots. This catches degenerate/zero/wrong-magnitude outputs; it is a plausibility check, **not** a proof of correctness (the self-test is).

## 6. Exact commands for a later, authorised run (not executed)

```bash
cd /home/abdelmonem/graduation-mpc-ff
python3 scripts/build_ff_opbench_v2.py --check        # text only; must exit 0
# Stage 1 – selftest + three groups, 1 repetition (smoke):
FFOB_AUTHORIZED=yes FFOB_TS=$(date +%Y%m%d_%H%M%S) FFOB_REPS=1 \
  scripts/run_ffob_microbench.sh relu neg_onehot_public_shift l2norm_train
# Stage 2 – all 23 groups, 3 repetitions each:
FFOB_AUTHORIZED=yes FFOB_TS=$(date +%Y%m%d_%H%M%S) scripts/run_ffob_microbench.sh
```
The runner copies `ffob_*.mpc` into `~/MP-SPDZ/Programs/Source/`, compiles with `env -u DEBUG python3 compile.py -M -E ring ffob_<g> <op|null>` (the same flags as the recorded SECURE-FF runs), runs `env -u DEBUG Scripts/ring.sh ffob_<g>-<mode>`, and writes **only** to the new directory `results/codesign/opbench_v2_seed42_<TS>/` (`compile/`, `logs/`, `source_sha256.txt`, `mpspdz_commit.txt`, `parsed_summary.jsonl`). It refuses to start without `FFOB_AUTHORIZED=yes`, refuses an existing directory, and reads no input bundle. Parse offline later with `python3 scripts/ffob_parse_log.py scripts/…/ffob_selftest_expected.json <logs>`.

Expected output (per log): `FFOB.config …`, `Starting/Stopped timer 1 …`, `FFOB.check group=… mode=… n=… sum=… sumsq=…`, `FFOB.done`, then `Time = …`, `Time1 = …`, `Data sent = … MB in ~… rounds`, `Global data sent = … MB`. Self-test log: 13 `FFOB.st name=… values …` lines and `FFOB.st_done`.

**Resource estimate [estimate, from the sizes of earlier runs]:** 47 compiles (23 groups × 2 modes + self-test) + 139 runs (23 × 2 × 3 + 1); each compile 5–60 s (the 500-row composites are the largest), each run 5–90 s wall, < 2 GB RSS per party, logs a few KB each (< 5 MB total). Stage 1 (≈ 10 runs) should take a few minutes; stage 2 up to ~1.5–2 h. All numbers are guesses until stage 1 reports its first compile times.

## 7. Remaining technical uncertainty

1. **None of the programs has been compiled.** Possible compile errors (e.g. `sint(regint_vector % 10)` vector conversion, `OH[i][regint]` runtime indexing, `Matrix.set_column`, passing a Python int to `print_ln`) are unverified; a failure will be reported, not patched around silently.
2. Rep3 `regint.get_random` randomness is shared-seed public; fine for benchmarking, **not** yet argued for use inside training (Candidate C leakage argument open).
3. Party-0 counters: global traffic is symmetric-ish but not identical across parties; the global number is the sum over all three.
4. The `null` subtraction assumes the check/setup cost is independent of the operator output values (true for these data-independent protocols) and that run-to-run time variance is small (time is reported as min/median/max; bytes should be nearly identical, except for `random`-dependent buffering).
5. Preprocessing is not separable from online cost in this protocol build.
6. Per-operator costs do not simply add to the full-run cost (batching, buffer reuse, memory traffic): hence the composite groups, and the full-run comparison remains the only end-to-end evidence.
