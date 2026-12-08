# PARITY-v2: a fair Secure BP vs Secure FF setup, and co-design C1–C3

Date: 2026-12-07 · Written for: the thesis author. Follows `codesign_v2_bottleneck_and_fairness_analysis.md`.
Status: programs implemented and compiled, **mini runs verified against pre-registered bands (all pass)**, full-shape **cost probes** measured. **Full runs made by the owner on 2026-12-07 (TS 20261207_175559), all verified: see §8.** §3–§4 keep the pre-run **extrapolations** from the probes; they matched the measurements to within 0.3 % (MB) and 2.5 % (rounds). Bytes and rounds are deterministic, so their extrapolation is reliable; seconds are not. The full runs are the owner's manual step (§6).

## 1. What was built (new files only; nothing historical was modified)

| File | Purpose |
|---|---|
| `mpc/programs/v2/bp_v2.mpc` | Secure BP with the same learning rule as `bp_matched_matrix.mpc`; parity engineering P1–P3 |
| `mpc/programs/v2/ff_v2.mpc` | Secure FF = Variant B math; parity engineering P1–P3; co-design switches C1, C2, C3 |
| `scripts/prepare_bp_v2_inputs.py` | BP bundle with validation/test **before** training (needed for per-epoch validation). The full bundle is checked **token by token** to be a reordering of the v1 BP bundle (`passed: true`) |
| `scripts/run_v2.sh` | **One** runner for both: `compile.py -M -E ring` (no `-l`), compile timed separately, run wall time without compile, per-party peak RSS, Player-Data manifest, guarded run/full flags |
| `scripts/reference/parity_v2_reference.py` | Float and fixed-point-aware emulator references and bands. For B it reproduces the validated v1 reference **exactly** (tested); BP is computed directly from the bundle file |
| `scripts/verify/verify_parity_v2.py` | Same hard checks and the same metric extraction for BP and FF |
| `experiments/fairness/{bp_lr_sweep,v2_plaintext_accuracy,probe_extrapolate}.py` | Plaintext fairness evidence; probe extrapolation |
| `tests/test_parity_v2.py` | 14 tests (shared helpers byte-identical in both programs, fused update in both, no per-row loops, same flags, disclosure tags, runner guards, reference = v1, SymBa gradient vs finite difference, C1 identity, bundle parse) |

**Parity engineering, identical in both programs** (the shared helper block is byte-identical and tested):
- **P1:** every per-row reduction is vectorised. FF: goodness, dZ, inference scores, argmax tree. BP: softmax max-tree, exp, divisions, log-sum-exp, target·logits, argmax tree. Same functions and same truncation parameters.
- **P2:** fused SGD step: one probabilistic truncation per parameter instead of two. lr/B is represented to about 1e-4 relative.
- **P3:** the same checkpoint policy: validation after every epoch, secret strict-improvement selection (copies timed), test once.
- Also the same: compile flags, runner, measurement scope, and disclosure kind (aggregates only).

## 2. Verification

* **Mini runs** (20/10/10, seed 42), all against emulator bands from the new reference (50 replicates, rule mean ± max(5 sd, floor)), hard checks 11/11 each:
  - BP-v2 lr 0.05: bands 6/6
  - BP-v2 lr 0.3: 6/6
  - FF-v2 B: 8/8
  - B_C1: 8/8, against B's bands (exact reformulation)
  - B_C2: 8/8
  - B_C3: 6/6
  - B_C1_C2_C3: 6/6

  Directories: `results/mpc/v2/mini/*_20261207_164538`, `…_164932`.
* **Probes** (full shapes: batch 128, inference chunk 50 (FF) / 100 (BP); 2 or 3 full batches plus the 8-row batch; one epoch). All hard checks pass. Probe accuracy is meaningless by design: records are read in the wrong roles. Directories: `results/mpc/v2/probe/`; extrapolation `results/mpc/v2/probe/extrapolation_20261207.json`.
* **Unit tests:** new suite 14/14; full-suite result in §7.

## 3. Cost per unit of work (measured in the probes; party-0 counters)

| | MB per full training batch | rounds per batch | MB per inference chunk | rounds per chunk |
|---|---:|---:|---:|---:|
| historical FF B (`ff_codesign_fixednorm`, from its log) | 6.21 (layer 1) | **2,026** | 5.97 (50 samples) | **1,614** |
| **FF-v2 B** | 5.48 (L1) / 4.98 (L2) | **535 / 547** | 5.96 | **72** |
| FF-v2 B_C1 | 5.49 / 4.98 | 537 / 548 | **5.04** | 72 |
| FF-v2 B_C2 | **5.21 / 4.71** | 535 / 547 | 5.96 | 72 |
| FF-v2 B_C3 | 5.48 (layer 1 only) | 535 | **2.99** | 60 |
| historical BP (`bp_matched_matrix`) | (≈ 7.5, from total) | **≈ 44,000** | — | — |
| **BP-v2** | 6.54 | **555** | 1.87 (100 samples) | 388 |

The per-row model of the previous report predicted ≈ 500 rounds per FF batch after vectorisation. Measured: 535. It predicted −0.8 MB per layer-1 batch from the fused update. Measured: −0.73 MB.

## 4. Full benchmark: historical measured vs PARITY-v2 extrapolated (seed-42 schedule)

| Program | party-0 MB | runtime rounds | MP-SPDZ time | Plaintext test accuracy, 5 seeds (same procedure) |
|---|---:|---:|---:|---|
| Secure BP v1 (measured) | 1,497.7 | 8,928,348 | 933.3 s | lr 0.05: 76.0 ± 2.9 |
| **Secure BP-v2** (estimate) | **≈ 1,408** | **≈ 133,500** | ≈ 49 s* | lr 0.05: 76.0 ± 2.9 · **lr 0.3: 83.7 ± 5.0** |
| Secure FF B v1 (measured) | 2,963.9 | 1,009,220 | 201.5 s | 73.7 ± 1.7 |
| **Secure FF-v2 B** (estimate) | **≈ 2,771** | **≈ 223,400** | ≈ 69 s* | 73.7 ± 1.7 |
| FF-v2 B_C1 | ≈ 2,663 (−3.9 %) | ≈ 224,000 | * | same function as B |
| FF-v2 B_C2 | ≈ 2,668 (−3.7 %) | ≈ 223,400 | * | **82.0 ± 1.3** |
| FF-v2 B_C3 | ≈ 1,444 (−48 %) | ≈ 113,400 (−49 %) | * | 75.0 ± 1.3 |
| **FF-v2 B_C1_C2_C3** | **≈ 1,284 (−54 %)** | **≈ 113,800 (−49 %)** | ≈ 33 s* | **82.6 ± 1.1** |

\* Probe seconds come from sub-second runs and are not reliable. Use the full runs for time.
Excluded from the estimates (outside the timers in both programs): loading the 2,000 validation/test records and the one-off W2 folding.
Accuracy: plaintext float reference of exactly these procedures (`results/fairness/v2_plaintext_accuracy.json`, `results/fairness/bp_lr_sweep/`), seeds 42–46, validation-selected checkpoint, test once. Secure accuracy for seed 42 comes from the full runs.

## 5. What this means (subject to the full runs)

1. **The historical "Secure FF is faster and needs ~9× fewer rounds than Secure BP" was an engineering artifact.** With equal engineering, Secure BP needs about 2× fewer bytes and about 1.7× fewer rounds than Secure FF B. It is also more accurate once both are step-size tuned under the same rule (83.7 vs 73.7 %).
2. **The co-design matters only after parity.** On top of FF-v2 B:
   - **C3:** a depth-1 FF loses nothing (75.0 vs 73.7 %) and halves the cost. The second FF layer never paid for itself at this budget.
   - **C2:** SymBa adds +8.3 pp and lowers the bytes of the loss.
   - **C1:** an exact reformulation with a small byte saving. Its main effect is local CPU in inference: probe chunk time about −75 %, to be confirmed in full runs.
   - **Together:** FF-v2 C1+C2+C3 is estimated **below BP-v2 in bytes (−9 %) and rounds (−15 %)** at **82.6 ± 1.1 % vs 83.7 ± 5.0 %** plaintext accuracy (BP lr 0.3), with 101k vs 118k parameters.
   
   This is the first point in the project where an FF variant may be cheaper than a fairly engineered BP at comparable accuracy. It must be stated with the caveats in point 4.
3. Inference cost is FF's structural weakness. One FF inference chunk of 50 samples costs 5.96 MB; BP needs 1.87 MB per 100 samples (≈ 6× per sample). C3 halves it and C1 helps CPU. Report it separately, as the proposal requires.
4. **Caveats:**
   - C3 changes the architecture (1 layer vs BP's 3).
   - C2 uses the SymBa recipe (loss + lr 0.01) chosen on the same validation set.
   - BP at lr 0.3 is unstable across seeds (sd 5).
   - All runs are local, on one host, seed 42.
   - The truncation-domain warning remains for both.

## 6. Full runs (owner's manual step; about 1–3 minutes each, estimated)

```bash
cd ~/graduation-mpc-ff && export MP_SPDZ_ROOT=$HOME/MP-SPDZ V2_CONFIRM_RUN=yes V2_CONFIRM_FULL=yes
TS=$(date +%Y%m%d_%H%M%S); FFB=results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42; BPB=results/mpc/v2/bundles/bp_seed42_full
for a in lr0.05 lr0.3; do scripts/run_v2.sh run bp_v2 full $a $BPB results/mpc/v2/full/bp_${a}_$TS; done
for v in B B_C1 B_C2 B_C3 B_C1_C2_C3; do scripts/run_v2.sh run ff_v2 full $v $FFB results/mpc/v2/full/ff_${v}_$TS; done
# verification against the full bands (results/mpc/v2/reference_full/, 20 emulator replicates; B_C1 uses B's bands,
# B_C1_C2_C3 uses B_C2_C3's):
python3 scripts/verify/verify_parity_v2.py --run-dir results/mpc/v2/full/ff_B_$TS --bands results/mpc/v2/reference_full/bands_ff_B_full.json --write
```

Then: 3 repeats of seed 42 for timing (the same commands with a new TS), and seeds 43–46. Those need new bundles (`prepare_secure_ff_matched.py --seed S`, `prepare_bp_v2_inputs.py --seed S --initialization-seed S`, ≈ 1.7 GB in total).

## 7. Status of checks

* New tests: 14/14 OK. Full suite: 391 OK, 6 skipped.
* Nothing committed. Historical programs, bundles and results are untouched; v2 writes only under `results/mpc/v2/` and `results/fairness/`.

## 8. Measured full runs (seed 42, TS 20261207_175559, one run each)

All 7 runs: compile = 0, run = 0, **hard checks 11/11, every metric inside its pre-registered full band** (`verification.json` in each run directory). B_C1 was checked against B's bands and B_C1_C2_C3 against B_C2_C3's. Party-0 counters. Time = MP-SPDZ time (online + preprocessing), one run, local host.

| Program | time (s) | party-0 MB | rounds | peak RSS (MiB) | best val (epoch) | **secure test** | float ref test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Secure BP v1 (historical) | 933.3 | 1,497.7 | 8,928,348 | — | — | 772 | 772 |
| Secure FF B v1 (historical) | 201.5 | 2,963.9 | 1,009,220 | — | — | 769 | — |
| **BP-v2 lr 0.05** | **39.7** | 1,412.7 | 136,208 | 91 | 767 (5) | **772** | 772 |
| **BP-v2 lr 0.3** | **37.7** | 1,412.7 | 136,208 | 91 | 850 (5) | **833** | 836 |
| **FF-v2 B** | **96.7** | 2,775.7 | 225,780 | 156 | 769 (1) | **762** | 748 |
| FF-v2 B_C1 | 72.1 | 2,667.2 | 226,380 | 137 | 787 (5) | 749 | (= B) |
| FF-v2 B_C2 | 98.4 | 2,672.8 | 225,780 | 156 | 806 (3) | 797 | 816 |
| FF-v2 B_C3 | 60.1 | 1,448.9 | 115,997 | 126 | 783 (5) | 764 | 762 |
| **FF-v2 B_C1_C2_C3** | **34.4** | **1,288.9** | **116,397** | 111 | 812 (5) | **802** | 826 |

Per phase (seconds / party-0 MB):

| Program | training | validation (5 × 1000) | test (1000) | checkpoint copies |
|---|---:|---:|---:|---:|
| BP-v2 lr 0.05 | 34.3 s / 1,290.7 | 3.9 s / 93.4 | 1.1 s / 18.7 | 0.04 s |
| FF-v2 B | 74.9 s / 2,054.3 | 18.0 s / 596.2 | 3.4 s / 119.2 | 0.01 s |
| FF-v2 B_C1 | 63.8 s / 2,056.4 | 6.5 s / 504.1 | 1.3 s / 100.8 | 0.02 s |
| FF-v2 B_C3 | 42.5 s / 1,080.3 | 14.3 s / 299.4 | 2.9 s / 59.9 | 0.04 s |
| FF-v2 B_C1_C2_C3 | 30.3 s / 1,030.9 | 3.0 s / 207.3 | 0.6 s / 41.5 | 0.04 s |

Findings (measured, seed 42, single runs):
1. **Parity engineering alone:**
   - Secure BP: 933 s → 40 s (**23.5×**), 8.93 M → 136 k rounds (65×).
   - Secure FF B: 201 s → 97 s (2.1×), 1.01 M → 226 k rounds (4.5×).
   - Accuracy of both is unchanged (BP 772 = v1; FF B 762 vs 769, within bands).
   
   The historical "FF faster than BP" ordering **reverses**: under equal engineering, BP-v2 needs 2.4× less time, 2.0× fewer bytes and 1.7× fewer rounds than FF-v2 B, and is more accurate (83.3 % at lr 0.3; 77.2 % at lr 0.05 vs 76.2 %).
2. **Co-design on top of parity:**
   - C1 (exact reformulation): −25 % time, mostly in inference (validation 18.0 → 6.5 s).
   - C2: +3.5 pp secure test.
   - C3: −48 % bytes, −49 % rounds, −38 % time, with no accuracy loss.
   - **C1+C2+C3:**
     - Against FF-v2 B: 2.8× faster, −54 % bytes, −48 % rounds, +4.0 pp.
     - Against BP-v2: **9 % faster** (34.4 vs 37.7 s; vs 39.7 s at lr 0.05), **−8.8 % bytes, −14.5 % rounds**.
     - Accuracy: **80.2 %** vs BP lr 0.3 at 83.3 % (−3.1 pp) and BP lr 0.05 at 77.2 % (+3.0 pp).
3. Training alone: C1C2C3 1,031 MB / 30.3 s vs BP 1,291 MB / 33–34 s. Inference is still FF's weak point: test 41.5 MB vs 18.7 MB per 1000 samples (2.2×), although C1+C3 cut it 2.9× relative to B.
4. Observations:
   - FF B's validation is flat after epoch 1 (769 → 764), so the secret selection keeps epoch 1.
   - BP lr 0.3 dips at epoch 4 (val 573) before recovering to 850. This is the same instability seen in the 5-seed plaintext sweep.
   - C1C2C3's secure test (802) is below its float reference (826) but inside its fixed-point emulator band.
5. Limits: one run per program (time ± noise unknown), seed 42 only, local 3-party host, C3 is a 1-layer FF vs a 3-layer BP, truncation-domain warning in both. **Next:** 3 timing repeats of seed 42, then seeds 43–46.
