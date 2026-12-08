# Fair Secure BP vs Secure FF comparison — every metric named in the topic description

Date: 2026-12-07 · For: the thesis and the supervisors.
Sources:
- Full runs `results/mpc/v2/full/*_20261207_175559`: all 7 verified, hard checks 11/11, every band passes.
- Derived table: `results/fairness/comparison_v2/comparison_seed42.csv`.
- Plaintext seeds: `results/fairness/v2_plaintext_accuracy.json` and `results/fairness/bp_lr_sweep/bp_lr_sweep.csv`.
- Method and history: `parity_v2_and_codesign_results.md`.

**Update 2026-12-08:** batch 2 (29 runs, `*_20261208_003116`) is in **§9**: secure seeds 42–46, 4 timing runs per program, and BP-1h measured. **§9 supersedes the single-run numbers below.**

**Evidence level (sections 1–8):**
- Secure numbers come from **one run, seed 42, on one local host**.
- Bytes and rounds are deterministic for a fixed schedule.
- Time is a single measurement.
- Accuracy over seeds is plaintext only, for now.

## 0. What makes this comparison fair

| Held equal in BP-v2 and FF-v2 | Value |
|---|---|
| Framework, protocol, threat model | MP-SPDZ 0.4.4 (pinned), Rep3 ring, 3 parties, semi-honest, honest majority |
| Arithmetic | 64-bit ring, sfix(f = 16, k = 31), probabilistic truncation |
| Compiler and runner | `compile.py -M -E ring` (no `-l` in either), one runner, the same measurement scope |
| Engineering | Vectorised reductions (no per-row loops), fused SGD truncation, the shared helper code byte-identical (tested) |
| Data | Same MNIST split 5,000 / 1,000 / 1,000, same seed-42 sample order, batch 128, 5 epochs |
| Model selection | Validation after every epoch, secret checkpoint selection (cost counted), test once |
| Disclosure | Per-epoch aggregate counts and losses only |
| Step size | Each method uses its best plaintext lr under the same rule. BP is also reported at its historical lr 0.05 |

What remains different, and is the object of study, is the learning rule itself:
- **BP:** 784-128-128-10, softmax/CE, end-to-end backpropagation, 118,282 params.
- **FF:** local layers, positive and negative passes, 10-candidate inference.
  - FF-v2 B: 784-128-128, 116,992 params.
  - FF-v2 C3: 784-128, 100,480 params.

## 1. Master table (seed 42, secure, measured)

| Metric (description term) | BP v1 hist. | FF B v1 hist. | **BP-v2 lr 0.05** | **BP-v2 lr 0.3** | **FF-v2 B** | FF-v2 +C1 | FF-v2 +C2 | FF-v2 +C3 | **FF-v2 C1+C2+C3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Computation:** MP-SPDZ time (s) | 933.3 | 201.5 | 39.7 | 37.7 | 96.7 | 72.1 | 98.4 | 60.1 | **34.4** |
| **Communication:** party-0 MB | 1,497.7 | 2,963.9 | 1,412.7 | 1,412.7 | 2,775.7 | 2,667.2 | 2,672.8 | 1,448.9 | **1,288.9** |
| **Communication:** global MB (3 parties) | 5,224.5 | 9,867.7 | 4,803.0 | 4,803.0 | 9,115.4 | 8,683.3 | 8,788.7 | 4,849.0 | **4,279.1** |
| **Interaction / latency:** rounds | 8,928,348 | 1,009,220 | 136,208 | 136,208 | 225,780 | 226,380 | 225,780 | 115,997 | **116,397** |
| **Utility:** secure test accuracy % | 77.2 | 76.9 | 77.2 | **83.3** | 76.2 | 74.9 | 79.7 | 76.4 | **80.2** |
| Utility: selected val % (epoch) | 76.7 (5)† | 78.7 (2) | 76.7 (5) | 85.0 (5) | 76.9 (1) | 78.7 (5) | 80.6 (3) | 78.3 (5) | 81.2 (5) |
| **Scalability:** peak RSS per party (MiB) | 750‡ | 196 | 91 | 91 | 156 | 137 | 156 | 126 | 111 |
| Deployment: compile time (s) | n/r | 20.8 | 2.4 | 2.0 | 4.2 | 3.2 | 3.7 | 3.0 | 2.2 |

† BP v1 had no validation selection (fixed epoch 5).
‡ BP v1 memory was measured over the wrapper process tree, a different scope; not comparable.
The historical columns are the **unfair** baseline. They are kept only to show what changed.

## 2. Where the cost goes (training vs inference) — the "gradient computation/exchange" question

| | Training s / MB / rounds | Validation, 5 × 1000 (s / MB / rounds) | Test, 1000 (s / MB / rounds) | Checkpoint copies |
|---|---|---|---|---|
| BP-v2 (lr 0.05) | 34.3 / 1,290.7 / 109,940 | 3.9 / 93.4 / 19,400 | 1.1 / 18.7 / 3,880 | 0.04 s |
| FF-v2 B | 74.9 / 2,054.3 / 214,278 | 18.0 / 596.2 / 7,200 | 3.4 / 119.2 / 1,440 | 0.01 s |
| FF-v2 C1+C2+C3 | **30.3 / 1,030.9 / 106,340** | 3.0 / 207.3 / 6,000 | 0.6 / 41.5 / 1,200 | 0.04 s |

Per sample:

| | Training KB per example presentation (25,000) | Inference KB per sample | Inference rounds per 1000 samples |
|---|---:|---:|---:|
| BP-v2 | 51.6 | **18.7** | 3,880 |
| FF-v2 B | 82.2 | 119.2 | 1,440 |
| FF-v2 C1+C2+C3 | **41.2** | 41.5 | **1,200** |

Reading this honestly:
- **Training:**
  - Co-designed FF needs **20 % fewer bytes** than BP, about 3 % fewer rounds, and 8–12 % less time.
  - The −14.5 % total-round advantage comes mostly from **inference/validation**. There FF needs 3.2× fewer rounds (shallow, batched tree argmax) but 2.2× more bytes (10 candidate labels per sample).
- **Inference:**
  - BP is cheaper in bytes and FF is cheaper in rounds.
  - On a high-latency network, rounds dominate, so FF's inference would be faster there. On a high-bandwidth LAN, BP's would be.
  - This is a projection (§3), not a measurement.

## 3. Latency, network deployment, energy — projected, not measured

All runs were on one host (loopback). The description asks about latency and deployment cost, so I give a **first-order projection**: T ≈ T_local + rounds × RTT + party-0 bytes / bandwidth. It ignores overlap and protocol pipelining and serves to rank the programs, not to predict exact times.

| | LAN (RTT 0.5 ms, 1 Gbit/s) | WAN (RTT 50 ms, 100 Mbit/s) |
|---|---:|---:|
| BP v1 (historical) | ≈ 5,400 s | ≈ 124 h |
| FF B v1 (historical) | ≈ 730 s | ≈ 14.1 h |
| BP-v2 | ≈ 118 s | ≈ 1.93 h |
| FF-v2 B | ≈ 232 s | ≈ 3.22 h |
| FF-v2 C1+C2+C3 | **≈ 103 s** | **≈ 1.65 h** |

**On the WAN, rounds dominate:**
- The parity engineering alone moves BP from days to about 2 hours.
- Co-designed FF is about 15 % faster than BP-v2.

**Energy:**
- **Not measured** (no power counters on this host).
- The standard proxies are time × 3 parties for CPU and total bytes for network energy. Both favour C1+C2+C3 slightly over BP-v2: −9 % time, −11 % global bytes.
- This should be stated as a proxy only.

## 4. Utility over seeds (plaintext float reference of exactly these procedures, seeds 42–46)

| | Test % mean ± sd | Secure seed 42 | Note |
|---|---:|---:|---|
| BP lr 0.05 | 76.0 ± 2.9 | 77.2 | the historical setting |
| BP lr 0.3 | **83.7 ± 5.0** | 83.3 | best under the same lr rule; unstable (epoch-4 dip in the secure run as well) |
| FF B | 73.7 ± 1.7 | 76.2 | |
| FF B + C2 (SymBa) | 82.0 ± 1.3 | 79.7 | |
| FF B + C3 (1 layer) | 75.0 ± 1.3 | 76.4 | the 2nd layer adds nothing |
| **FF C2 + C3** (= C1+C2+C3) | **82.6 ± 1.1** | 80.2 | C1 is exact, so the plaintext is identical |

**Secure fidelity:** every secure result lies inside its pre-registered fixed-point emulator band. BP lr 0.05 reproduces the float test count exactly (772).

## 5. Privacy

- Both programs run under the **same** cryptographic guarantee: semi-honest security with honest majority, no party sees the data, weights or gradients.
- Both open **only** per-epoch aggregates: loss sums and validation correct-counts, the best epoch and the test count. This is verified by a static test on the print tags.
- The co-design does **not** weaken privacy. C1, C2 and C3 change the computation, not what is revealed. The rejected option "public-offset negatives" was rejected precisely because it would reveal more.
- **Not done:** a formal leakage analysis of the opened aggregates and of the truncation-domain warning. The warning applies equally to both programs.

## 6. Description items not covered by measurements

| Item in the description | Status |
|---|---|
| FF local learning under MPC | **Measured** (this report) |
| Co-design of learning rule × MPC cost model | **Measured** (C1/C2/C3 ablation) |
| Communication / computation / latency / utility | **Measured** (latency projected) |
| Energy, multi-machine deployment | **Not measured** (proxies only, §3) |
| Scalability to large networks | **Not measured** (one size; per-batch costs are linear in batch, so the scaling with width is unmeasured) |
| SNNs, gating, attention, selective activation, predictive coding | **Not implemented.** C3 removes a whole layer that does not pay for itself. It is a static, design-time form of "selective participation", **not** dynamic gating, and must not be presented as such |

## 7. Conclusions (seed 42 secure + 5-seed plaintext)

1. **With unfair engineering**, "FF beats BP" (4.6× faster, 8.8× fewer rounds). **With fair engineering it reverses:** BP-v2 beats unmodified FF (2.4× faster, 2.0× fewer bytes, 1.7× fewer rounds, and more accurate).
2. **MPC-aware co-design of FF beats fair BP on cost:**
   - −9 % time, −9 % party-0 bytes, −11 % global bytes, −15 % rounds.
   - In training: −20 % bytes, −8 to −12 % time.
   - Accuracy: −3.1 pp secure (80.2 vs 83.3), −1.1 pp in the plaintext 5-seed mean, where BP's sd of 5.0 overlaps.
3. Inference: FF costs more bytes (2.2×) and fewer rounds (3.2×) than BP.
4. **Central hypothesis: supported in a qualified form.**
   - Forward-only local learning is **not** cheaper under MPC by itself.
   - Co-designing the learning rule with the MPC cost model makes it cheaper than a fairly engineered BP for training, at comparable accuracy.

**Pending, so the claims can be stated with spread:**
- 3 timing repeats of seed 42.
- Secure seeds 43–46.

Both affect time and accuracy only; bytes and rounds will not change.

## 8. Depth control: one-hidden-layer BP (added 2026-12-07 evening). **This changes conclusion 2.**

**Why:**
- C3 makes FF a 1-layer network (784-128, 100,480 params), while the BP baseline has 2 hidden layers.
- The matched-depth control is BP 784-128-10 (101,770 params).
- It is run with exactly the same procedure: the same PARITY-v2 program with the `_h1` switch, a bundle with byte-identical records (only the P0 parameters differ), and the same lr rule (best mean validation, 5 seeds).

**Integrity of the switch:**
- The 2-layer `bp_v2` recompiles to **byte-identical bytecode** (100/100 files) as in the full runs.
- The generalised reference reproduces the stored 2-layer band references exactly.
- Mini runs: lr 0.05_h1 and lr 0.1_h1, each hard 11/11 and bands 6/6.
- Tests: 17/17.

**Plaintext, 5 seeds** (`experiments/fairness/bp_depth_control.py` → `results/fairness/bp_depth_control/bp_1hidden_lr_sweep.csv`):

| lr | val mean | test mean ± sd |
|---|---:|---:|
| 0.05 | 86.0 | 85.5 ± 1.3 |
| **0.1 (selected by the rule)** | **87.1** | **85.8 ± 2.9** |
| 0.2 / 0.3 / 0.5 | 85.2 / 84.5 / 85.5 | 84.6 ± 4.4 / 83.8 ± 7.1 / 85.1 ± 7.6 |

**Comparison:** BP 2 hidden layers is 83.7 ± 5.0 (lr 0.3); FF C1+C2+C3 is 82.6 ± 1.1. The second hidden layer **hurts** BP at this budget (5 epochs, 5,000 samples), just as it does not help FF.

**Secure cost, seed 42:**
- **Estimated** from full-shape probes (`results/mpc/v2/probe/extrapolation_bp_h1_20261207_190444.json`).
- Bytes and rounds are deterministic. The probe seconds were taken under CPU load and are not used.
- Full runs pending.

| | party-0 MB | rounds | training MB / rounds | validation (5 × 1000) MB / rounds | test MB / rounds | float-ref test, seed 42 |
|---|---:|---:|---:|---:|---:|---:|
| BP-v2, 2 hidden (measured) | 1,412.7 | 136,208 | 1,290.7 / 109,940 | 93.4 / 19,400 | 18.7 / 3,880 | 83.6 (lr 0.3) |
| **BP-v2, 1 hidden (estimate)** | **≈ 1,068** | **≈ 128,200** | ≈ 987 / 105,580 | ≈ 64 / 18,800 | ≈ 12.7 / 3,760 | **86.9 (lr 0.1)** · 86.2 (lr 0.05) |
| FF-v2 C1+C2+C3 (measured) | 1,288.9 | 116,397 | 1,030.9 / 106,340 | 207.3 / 6,000 | 41.5 / 1,200 | 82.6 |

**Revised conclusion** (replaces conclusion 2 for the matched-depth question):
- **At matched depth, training cost is a tie.** BP-1h needs about 4 % fewer bytes and about 1 % fewer rounds than co-designed FF.
- **Over the whole benchmark:**
  - BP-1h needs about **17 % fewer bytes**.
  - FF needs about **9 % fewer rounds**. This comes entirely from inference: FF's batched tree argmax uses 3× fewer rounds, but 3× more bytes per sample.
  - BP-1h is about **3 pp more accurate** (85.8 vs 82.6 plaintext 5-seed; 86.9 vs 82.6 float seed 42).
- The rounds advantage would make FF slightly faster on a high-latency WAN. The WAN projection, using the probe estimate for BP-1h local time: ≈ 1.8 h vs 1.65 h.

**Restated hypothesis verdict:**
- MPC-aware co-design **reduces Secure FF's cost by 2.2–2.8×**: strongly supported.
- Co-designed FF **matches** a fairly engineered, depth-matched BP on training cost.
- FF does **not** beat that BP overall: it costs more bytes and is less accurate; it has fewer rounds.
- "Biologically inspired local learning fundamentally reduces MPC cost" is therefore **not supported** at this scale. The evidence supports "it can be made competitive".

## 9. Secure multi-seed results and timing repeats (batch 2, 2026-12-08). **Final numbers.**

**Runs:**
- `results/mpc/v2/full/*_20261208_003116` (log `batch2_20261208_003116.log`).
- All **29 runs verified**: `scripts/verify/verify_batch2.py 20261208_003116 --write`. Each run has hard checks 11/11 and every band passes against its own seed's bands.
- Per-run table: `results/fairness/comparison_v2/batch2_all_runs.csv` (it includes the 7 runs of 2026-12-07).

**Evidence:**
- Accuracy: 5 seeds (42–46), secure.
- Time: the mean over every full run of the program. This is 7–8 runs, since time does not depend on the seed.
- Bytes and rounds were identical in every run of a program. They are deterministic.

| | params | test acc. secure, 5 seeds | plaintext 5 seeds | time (s) | party-0 MB | rounds | training s / MB / rounds | LAN proj. | WAN proj. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BP-v2, 2 hidden, lr 0.3 | 118,282 | 83.2 ± 5.9 | 83.7 ± 5.0 | 37.1 ± 1.3 | 1,412.7 | 136,208 | 32.2 / 1,290.7 / 109,940 | 116 s | 1.93 h |
| **BP-v2, 1 hidden, lr 0.1** | 101,770 | **85.8 ± 2.9** | 85.8 ± 2.9 | **32.5 ± 1.0** | **1,072.3** | 130,860 | **28.0** / **986.7** / **105,340** | 107 s | 1.85 h |
| FF-v2 B (unmodified) | 116,992 | 73.5 ± 3.2 | 73.7 ± 1.7 | 94.8 ± 4.8 | 2,775.7 | 225,780 | 73.4 / 2,054.3 / 214,278 | 230 s | 3.22 h |
| **FF-v2 C1+C2+C3** | 100,480 | 82.1 ± 1.3 | 82.6 ± 1.1 | 33.0 ± 0.7 | 1,288.9 | **116,397** | 29.1 / 1,030.9 / 106,340 | **102 s** | **1.65 h** |

Projection: T + rounds·RTT + bytes/bandwidth. LAN: 0.5 ms and 1 Gbit/s. WAN: 50 ms and 100 Mbit/s.

**Per seed, secure test accuracy (%) for seeds 42 / 43 / 44 / 45 / 46:**
- BP-2h: 83.2 / 80.8 / 74.8 / 87.9 / 89.5
- BP-1h: 86.9 / 86.1 / 80.9 / 87.0 / 88.2
- FF B: 72.7 / 72.7 / 73.4 / 69.8 / 78.7
- FF C1C2C3: 82.2 / 80.0 / 82.0 / 82.8 / 83.5

**Secure vs plaintext:** every secure mean is within 0.6 pp of its plaintext 5-seed mean. Fixed-point MPC costs no measurable utility.

**Repeat noise at seed 42**, from probabilistic truncation:
- FF B: 72.7–76.2.
- C1C2C3: 80.2–82.8.
- BP-2h: 83.2–83.8.
- BP-1h: 86.9 every time.

**The BP-1h estimate holds:**
- Measured 1,072.3 MB vs estimated ≈ 1,068.
- Measured 130,860 rounds vs estimated ≈ 128,200 (+2 %).

### Final conclusions (replace sections 7 and 8)

1. **Fair engineering reverses the historical result.** Unmodified FF costs 2.6× the time, 2.0× the bytes and 1.7× the rounds of BP-v2, and is 10 pp less accurate.
2. **MPC-aware co-design works on FF.**
   - C1+C2+C3 cut FF's time by 2.9×, its bytes by 2.2× and its rounds by 1.9×.
   - They raise accuracy by 8.6 pp and halve the seed spread.
3. **Against the 2-hidden-layer BP:** co-designed FF is cheaper on every cost metric (−11 % time, −9 % bytes, −15 % rounds). It is 1.1 pp less accurate, which is within BP's seed spread.
4. **Against the depth-matched BP-1h**, the fairest baseline:
   - FF is **not** cheaper. Training is a tie: 29.1 vs 28.0 s, 1,031 vs 987 MB, 106.3k vs 105.3k rounds.
   - Over the whole benchmark, BP-1h needs 17 % fewer bytes and FF needs 11 % fewer rounds. FF's round advantage comes only from validation and inference.
   - BP-1h is **3.7 pp more accurate** (85.8 vs 82.1).
   - FF wins only in the latency-dominated WAN projection: 1.65 h vs 1.85 h, about 11 % faster.
5. **Central hypothesis: partially supported.**
   - Forward-only local learning is **not inherently** cheaper under MPC.
   - Co-designing it with the MPC cost model makes it competitive with fairly engineered BP. It reaches parity in training and fewer rounds for high-latency inference, at a utility cost of about 4 pp.
   - It does not make it fundamentally cheaper.
