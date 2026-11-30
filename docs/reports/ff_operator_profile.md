# Secure FF operator and communication profile (Phase 3)

Date: 2026-11-30. Written for: the thesis author deciding which MPC-cost reductions are worth building.

**Scope and honesty statement.** No MPC party process, no MP-SPDZ compilation and no emulator was started for this report. It combines (a) **measured** values from the
existing, immutable seed-42 run `SECURE-FF-MATCHED-v1/seed42_run_20261122_212319`, (b) an **analytic element-count model** of the program source, validated against the
compiler's own counters, and (c) a prepared, **not yet executed** operator micro-benchmark (§6). Statements are tagged **[measured]**, **[counted]** or **[estimate]**.
An element count is *not* a communication cost: per-operator bytes/rounds/seconds do not exist yet and are exactly what §6 would produce.

## 1. Measured: where the time, data and rounds of the full run go [measured]

Source: `secure_ff_measured.json` and `party0.log` (MP-SPDZ timers, party 0; "Time" includes preprocessing; data = party-0 counter, global = all parties).

| Phase (timers) | Seconds | Party-0 MB | Runtime rounds | share of data | share of rounds | per unit |
|---|---:|---:|---:|---:|---:|---|
| Layer-1 training (5 epochs × 40 batches) | 71.4 | 1,241.1 | 405,140 | 27.6 % | 22.6 % | 6.2 MB, **2,026 rounds**, 0.36 s per batch |
| Layer-2 training (5 epochs × 40 batches) | 100.1 | 1,699.0 | 788,738 | 37.8 % | 43.9 % | 8.5 MB, **3,944 rounds**, 0.50 s per batch |
| Validation inference (5 × 1,000 samples, secret checkpoint selection) | 68.1 | 1,295.9 | 502,000 | 28.8 % | 27.9 % | 13.0 MB, **5,020 rounds**, 0.68 s per 50-sample chunk |
| Test inference (1 × 1,000) | 13.4 | 259.2 | 100,400 | 5.8 % | 5.6 % | same per chunk |
| Total (timers) | 253.0 | 4,495.2 | 1,796,278 | | | run total 4,501 MB / 1,799,138 rounds; global 14,748.1 MB |

Observations (all derived from the table):

* **Inference used only for checkpoint selection and the final score is 34.6 % of the data, 33.5 % of the rounds and 32 % of the time.** The five validation sweeps cost
  5 × 259 MB; they exist only to pick a layer-2 epoch, and epoch 1 was selected.
* **Layer 2 costs 1.37× layer 1 in bytes and 1.95× in rounds although it has a 6× smaller matrix product.** The extra per-batch cost of layer 2 over layer 1
  (+2.3 MB, +1,918 rounds) is the frozen layer-1 forward pass plus the max-scaled L2 normalization (the layer itself is cheaper than layer 1 because it has no one-hot embedding).
* **Rounds are independent of batch size** (matrix rows are batched), so per-batch round counts are a fixed *latency* tax: 400 batches × (2,026 or 3,944) rounds. The run is
  communication-bound even on loopback: the party-0 communication timers add to 179.5 s of the 253.0 s (71 %).
* The party-0 data counter and global counter must not be added or doubled (global/party-0 = 3.28 here).

## 2. Counted: logical operator elements, validated [counted]

`experiments/ff_codesign/op_counts.py` counts secret-shared elements per operator class directly from `ff_matched.mpc` (JSON: `results/codesign/operator_counts.json`).
**Validation against the compiler's own "Program requires" block of the real compile log:** random bits 4,000,000 (model 4,000,000); matrix multiplications 390 × (256×784·784×128)
(model: 39 batches × 5 epochs × 2 = 390), 195 × (784×256·256×128) (model 195). The model therefore reproduces two independent compiler counters exactly.

Totals of the unchanged program (training both layers, 5 evaluations of 1,000 validation + 1 of 1,000 test samples):

| Class | Elements | In layer-1 training | In layer-2 training | In inference |
|---|---:|---:|---:|---:|
| secret comparisons (ReLU, abs, max-tree, sampler `<`) | 64.5 M | 7.2 M (11 %) | 26.5 M (41 %) | 30.8 M (48 %) |
| secret × secret element-wise multiplications (each followed by a truncation) | 107.8 M | 14.8 M | 46.9 M | 46.2 M |
| dot products (goodness, `u·u`; **one communicated element per output row**, not per MAC) | 0.33 M outputs | | | |
| public-constant products in the weight update (2 per weight) | 46.8 M | 40.2 M | 6.6 M | 0 |
| matrix-multiply MACs | 23.7 G | | | |
| `exp2`, `log`, division, sqrt (vector elements) | 0.10 M, 0.10 M, 0.32 M, 0.11 M | | | |
| 6-bit equality tests (one-hots) | 1.0 M | | | |
| random bits | 4.0 M | | | |

**Where the comparisons are.** In one layer-2 training batch or one inference chunk, ReLU appears twice (layer 1 and layer 2) and the L2 normalization needs one `|·|`
select plus a 127-comparison max tree over every row: ≈ **50 % of all comparison elements in layer-2 training and in inference belong to the normalization** (counted:
65,280 of 131,328 per training batch; 127,500 of 255,500 per inference chunk). Together layer-2 training and inference hold 89 % of the comparisons of the whole run.

## 3. What each candidate changes (counted; costs pending §6)

| Variant | comparisons | secret mults | exp2 | log | div | sqrt | 6-bit EQ | random bits | Locality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | strict |
| **A** SymBa: one sigmoid per pair, no log | 0.999 | 0.998 | **0.50** | **0** | 0.84 | 1 | 1 | 1 | strict |
| **B** fixed public scale instead of L2 normalization | **0.56** | **0.48** | 1 | 1 | 0.31 | **0** | 1 | 1 | strict |
| **C** public-offset negatives (negative one-hot = re-indexing) | 0.98 | 0.97 | 1 | 1 | 1 | 1 | **0.50** | **0** | strict |
| A + B | 0.56 | 0.47 | 0.50 | 0 | 0.16 | 0 | 1 | 1 | strict |
| A + B + C | 0.54 | 0.44 | 0.50 | 0 | 0.16 | 0 | 0.50 | 0 | strict |

Reading it correctly:

* **B is the only candidate that reduces the dominant classes** (comparisons and secret multiplications) by ≈ 44 % (comparisons) and ≈ 52 % (multiplications). Whether that is ≈ 45 % of *bytes* depends on the per-element costs of a
  comparison vs a truncated multiplication vs a matmul output (unknown until §6) — and on rounds, which depend on dependency depth, not element count: removing the max-tree
  (7 comparison layers), the division and the square root removes serial depth, which is where the layer-2 round surcharge (+1,918 rounds per batch) lives. **[estimate]**
* **A saves few elements but is about depth/latency**: `log_fx` is an iterative secure function. Caveat **[A]**: a log is needed only to *display* the loss; the
  threshold loss's gradient also needs only sigmoids, so dropping the log is available to the baseline as an implementation optimization and is **not** a SymBa advantage.
  SymBa's genuine counted advantage is B (batch) instead of 2B sigmoids and no θ; both are small in elements.
* **C** removes the sampler's 4 M random bits, 0.35 M comparisons and half of the one-hot equalities. The earlier smoke-test measurements (**[measured]**, `secure_ff_train_smoke.md`)
  put the whole sampler at 43.2 MB global / 176 rounds per 9,000 labels (≈ 0.7 MB per 128-label batch, ≈ 3 % of a layer-1 batch's ≈ 20 MB global) and the secret embedding of 90 labels at
  7.4 MB global / 138 rounds, which is larger than the sampler itself but is amortized over a different batch shape; its exact share of a training batch is therefore **uncertain
  (could be ~10–50 % of a layer-1 batch)** and is the first thing §6 settles.
* **The weight update is a hidden cost centre**: 2 public-constant products on each of the 100,352 + 128 layer-1 weights per batch (≈ 40 M per run, comparable in count to the
  secret multiplications), because lr/B = 5.12 ulp cannot be applied in one product without a coarse rounding (design note in `ff_matched.mpc`). Folding the constants into the
  elementwise coefficient (`dZ`) would change fixed-point resolution and is **not** proposed without a numerical study.

## 4. Candidate F (sparse gating) and top-k: no saving under fixed shapes [A]

`h * mask` or a secret top-k keeps the matrix shapes; every product still executes on all `256 × 128` entries. A saving needs secret-dependent shapes, skipped work or memory
accesses; their cost or timing would depend on the secret activation pattern (access-pattern leakage). **Rejected without implementation**; no privacy argument was constructed
that would justify it.

## 5. Training-work equivalence and comparison with BP (what can and cannot be said)

* FF work per run (Benchmark v1): 400 updates, **100,000 presentations** (5,000 × 5 × 2 layers × positive/negative); BP: 200 updates, 25,000 presentations. Measured single runs:
  FF `Time` 253.5 s / 4.5 GB (party 0) vs BP 933.3 s / 1.5 GB — the FF run is **faster in time but moves 3× more data per party-0 counter** in these two single runs, with different compile flags and
  unequal-work protocols (README comparison caveats stand). **No claim that FF is cheaper or dearer than BP is made.**
* Fixed training-work comparisons are possible only after both programs are profiled with the same operator micro-benchmark; none exists.

## 6. Prepared, NOT executed: operator micro-benchmark (`FF-OPBENCH-v1`)

Files: `mpc/programs/ff/ff_opbench.mpc` (generated by `scripts/build_ff_opbench.py`; helpers are byte-copies of `ff_matched.mpc`; `tests/test_ff_opbench.py` checks this).
It contains **public synthetic data only** (random sfix/sint/bits generated inside MPC; no MNIST, no private input bundle, no `Player-Data` use), opens one checksum, and
measures per operator group: seconds, MB, rounds (timers). Groups: `<0` comparison, ReLU product, secret×secret and secret×public products, forward/backward matmuls, the
two-constant weight update, goodness dots, baseline `softplus_and_sigmoid`, `exp2`, division, `log`, `sqrt`, `rsqrt_newton`, `rows_max_abs`, `l2_normalize_rows_v1` (256 and 500
rows), `secure_offsets`, `onehot`, random bits, and the candidate replacements (SymBa sigmoid-only, fixed-scale product).

**Proposed commands (to be run by the repository owner, or by me after explicit approval — I have not run them):**

```bash
export MP_SPDZ_ROOT=$HOME/MP-SPDZ
cd "$MP_SPDZ_ROOT"
cp /home/abdelmonem/graduation-mpc-ff/mpc/programs/ff/ff_opbench.mpc Programs/Source/ff_opbench.mpc
env -u DEBUG python3 compile.py -M -E ring ff_opbench            # expected: seconds to ~1 minute, < 1.5 GB RSS
env -u DEBUG Scripts/ring.sh ff_opbench 2>&1 | tee /home/abdelmonem/graduation-mpc-ff/results/codesign/opbench_run_<NEW_TIMESTAMP>.log
```

Expected resources (**[estimate]** from the sizes of the existing runs): compile ≈ 5–20 s; run ≈ 1–3 min wall-clock, party RSS < 1 GB; output a few hundred log lines; **no input files,
no change to `Player-Data` or to any existing result directory**. The log must be saved to a **new** path; it must not touch any existing `results/mpc/ff/**` directory.
The micro-benchmark has never been compiled: a compile error is possible and would be reported, not worked around silently.
