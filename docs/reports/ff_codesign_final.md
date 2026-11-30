# Forward-Forward × MPC co-design: final report

Date: 2026-11-30. Written for: the thesis author and supervisors (Stage-E decision). Companion reports: `codesign_project_state.md`, `ff_accuracy_root_cause.md`,
`codesign_literature_matrix.md`, `ff_operator_profile.md`, `ff_codesign_experiments.md`.

## 0. Bottom line (what is and is not established)

| Claim | Status |
|---|---|
| The Benchmark-v1 FF baseline is reproducible and bug-free in the audited respects. | **Verified** (F0 parity, 19 new tests, static audit) |
| Its low accuracy is mostly an **optimization-scale problem** (SGD 0.01, 200 updates/layer): same 400 updates at lr 0.05 → **+18.5 pp test** (5/5 seeds); 0.03 → +14.1 pp. | **Measured, plaintext** |
| The 2nd layer contributes ≈ 0 pp (−1.5 … +0.4 pp) at 38 % of the run's party-0 communication. | **Measured accuracy; cost from the existing secure run** |
| Replacing the secret L2 normalization by a **public constant scale** is accuracy-neutral (|Δ| ≤ 0.5 pp in 8 paired comparisons) and removes **44 % of secret comparisons, 52 % of element-wise multiplications, all square roots**. | Accuracy **measured**; MPC saving **counted, not measured** |
| The public scale improves the accuracy–communication trade-off under MPC. | **NOT established**: no bytes/rounds/runtime of the variant exist. I make no co-design success claim. |
| The BP-vs-FF gap in the project (75.96 % vs 59.76 %) reflects the algorithms. | **Not supported**: it is confounded by the learning rate (BP 0.05, FF 0.01). |

## 1. Verified baseline

Benchmark-v1 FF (784-128-128, θ = 2, SGD 0.01, batch 128, 5 epochs/layer, uniform negatives, all-layer scoring): mean test **59.76 %** (SD 3.18, 55.5–62.9), validation per seed 62.0 / 57.6 / 65.1 / 59.2 / 64.3.
Re-derived here (F0; seeds 42, 43 exactly; the paired runs reproduce all 5 test values: 62.7 / 55.5 / 59.9 / 57.8 / 62.9). Secure FF (one run, seed 42): validation 60.8 %, test 60.9 %, `Time` 253.451 s, party-0 4,501 MB,
~1.80 M runtime rounds, global 14,748.1 MB. Experiments with different splits (5,000/1,000/1,000; 90/30/30; 50,000/10,000/9,000) are kept separate everywhere. Details and conflicts: `codesign_project_state.md`.

## 2. The accuracy problem and its evidence

(Full tables: `ff_accuracy_root_cause.md`.) Ranked: (1) step size/budget — baseline 61.6 % validation, **80.5 %** at lr 0.05, **89.2 %** at 60 epochs, **90.8 %** with Adam; (2) layer 2 never learns in the baseline regime
(starts at goodness 0.30 vs θ = 2.0; loss stays at 2 ln 2; positive>negative pairs 39.9 %; layer-2-only accuracy 5.2 %, *below chance*) so all-layer scoring is 1.9 pp worse than layer-1-only; (3) epoch-1 checkpoint selection is a symptom of
(2). Not causes: sampler (uniform sampler verified: 0 true-label hits, flat offsets), hard negatives (uniform better by ≈ 1 pp), threshold (θ selected on validation already), dead neurons (0 % in layer 1), implementation defects (none found).
The usable SGD range is narrow (0.05 works, 0.06 kills 1–2 of 5 seeds, ≥ 0.07 kills all): lr 0.03 is the conservative choice.

## 3. Literature findings (details and verification status: `codesign_literature_matrix.md`)

* **Hinton:** normalization exists to stop layer *l+1* from reading layer *l*'s goodness from the vector length; MNIST recipe 4×2000, 60 epochs, 1.36 % error; optimizer/lr not stated in the text read. The project is a *shape-match*, not a reproduction.
* **Trifecta:** SymBa `softplus(−α(g⁺−g⁻))` is threshold-free with a symmetric gradient; batch-norm couples examples and needs a secure inverse-sqrt; OLU lets a gradient cross one layer boundary (not strictly local) — only SymBa was evaluated.
* **DeeperForward (code only; paper unreadable):** per-layer *cross-entropy over class scores* (mean activation per class channel group), no negatives — a local-CE method, convolutional only.
* **Polar-FFA:** polarity halves add no multiplication saving; top-k/sparse gating saves nothing in a fixed-shape dense circuit and is a side-channel risk.
* **Mono-Forward:** local class-goodness heads + CE, no negatives; reported near-BP MLP accuracy (98.74 % MNIST); no official code found. Our plaintext arm: 79.2 % (final layer) / 83.7 % (summed) at lr 0.05 vs FF 80.5 % — **at tuned step size the objective is not the FF bottleneck**.
* **MPC:** Keller & Sun and the project's own protocol choices agree (Rep3 ring 2^64, f = 16, probabilistic truncation); Piranha's numbers do not transfer; the unresolved low-round-truncation warning of both secure logs is still unanalysed.
* No repository had a license file; no code was copied.

## 4. Proposed co-design modification (Stage-E candidate) — **MPC-aware public-scale FF ("FF-PS")**

Preconditions applied to **both** arms of any comparison: the learning-rate correction (public constants) — otherwise Stage E would be measured against a handicapped baseline.

**Algorithm (layer ℓ = 1, 2; θ = 2; label embedding e(x, y) as before).**

```
h¹ = ReLU(W¹ e(x,y) + b¹)                     g¹ = Σ_j (h¹_j)²
u  = c · h¹,   c = θ^(-1/2)                    (public, data-independent; replaces  h¹ / ‖h¹‖₂ )
h² = ReLU(W² u + b²)                           g² = Σ_j (h²_j)²
L_ℓ = mean softplus(θ − g_ℓ⁺) + mean softplus(g_ℓ⁻ − θ)         (unchanged)
W_ℓ ← W_ℓ − η ∂L_ℓ/∂W_ℓ  per layer, earlier layers frozen         (unchanged)
score(y) = g¹(y) + g²(y);   ŷ = argmax_y   (ten candidates, unchanged)
```

**Secure realization (no secret operation):** `c` is folded into layer 2: `W̃² = c·W²` (one public product per entry, once, at start), layer-2 input = raw `h¹`, weight step `η·c² = η/2` (θ = 2 ⇒ c² = ½ exactly), bias step `η` (unit-tested equal to the lab's definition,
`tests/test_ff_codesign_lab.py::ReparametrisationTests`). Programs: `mpc/programs/ff/ff_codesign_base.mpc` (step size only) and `ff_codesign_fixednorm.mpc`, generated from `ff_matched.mpc` by asserted text substitution
(`scripts/build_ff_codesign_programs.py --lr 0.03`; diff is 24 lines (docstring header, step constants, three normalization lines, W2 folding); `ff_matched.mpc` hash unchanged). **Neither has been compiled or run.**

**Locality / biological reading.** Strictly local (no cross-layer gradient; layer-wise greedy as before). It *weakens* the FF rationale that each layer sees only the orientation of the previous layer: layer 2 now sees length too and can
read layer-1's goodness (layer-2-only accuracy 5 % → 46–90 %). Here it is harmless because layer 2 adds ≈ 0; for deeper nets the "new information per layer" property would erode — untested.

## 5. MPC operator changes

Counted (validated against the compiler: 4,000,000 random bits, 390 + 195 matrix products) — per run, baseline = 1: public scale: comparisons **0.56**, element-wise multiplications **0.48**, sqrt 0, division 0.31; plus SymBa: `exp2` 0.5, `log` 0 (log
is also removable from the baseline since it only serves loss display); plus public-offset negatives: random bits 0, 6-bit equalities 0.50. **Introduced:** one public product on 16,384 weights once; larger layer-2 input range (|h¹| ≲ a few; far inside `sfix(16,31)`).
**Not known:** bytes, rounds, seconds. The existing measurements say layer 2 costs +2.3 MB and +1,918 rounds per batch over layer 1 and that 71 % of wall time is communication, so a reduction of the normalization's serial depth (7 comparison layers, a division, a square root)
is plausible to matter for rounds, but this is an **estimate**.

## 6. Communication and runtime measurements

Only the existing run is measured (§1). `FF-OPBENCH-v1` (public synthetic operator micro-benchmark) and the two derived secure programs are prepared and **not executed**. Planned resource budgets are in §10.

## 7. Accuracy comparisons and statistics

`ff_codesign_experiments.md` §3: 5 seeds, identical data/initialization/order, validation-only selection, test once. Headline (test, all-layer scoring, 400 updates unless stated): baseline 59.8 ± 3.2; SGD 0.03 73.9 ± 1.8; SGD 0.05 78.3 ± 1.3; **+ public scale 78.4 ± 1.2 (Δ +0.16 [−0.15, +0.47])**;
SymBa α=4 82.4 ± 1.4 (+4.1 [+2.6, +5.6] over SGD 0.05); 20 epochs at SGD 0.03: 87.4 ± 0.5 (+ public scale 87.7 ± 0.5); Adam 89.0 ± 0.3. Communication-to-target (layer-1 training, measured per-epoch cost): 80 % validation costs ≈ 4.7 GB at the baseline step size vs ≈ 1.2 GB at lr 0.05 or SymBa.

## 8. Ablation findings

Step size ≫ everything else (15–19 pp); SymBa +2.5 pp (val) under SGD, negative under Adam (gradient-scale effect); public scale 0 pp; public-offset negatives 0 pp; mean-vs-sum goodness: algebraically equivalent (SymBa) / negligible (threshold); hard negatives −1 pp (historical);
second layer ≤ +0.4 pp; Mono-Forward arm ≈ FF at equal step size, single pass.

## 9. Privacy and security analysis

* **Unchanged:** Rep3 Ring, 3 parties, semi-honest, honest majority, ring 2^64, `sfix(16,31)`, default probabilistic truncation, `-M -E ring`; the same disclosure policy (only per-epoch weighted loss, validation counts, selected epoch, test count, sampler failure count); no input format change; the program's source forbids `use_trunc_pr`/`use_split`/`round_nearest` edits (tested).
* **Public-scale variant:** `c` and the step sizes are public constants derived from public hyper-parameters (θ), not from private norms; no secret value is opened to calibrate anything. The length information that now flows from layer 1 to layer 2 stays secret-shared inside the circuit — it is a *learning* property, not a disclosure.
* **Public-offset negatives (candidate C, not implemented in the secure programs):** `regint.get_random` draws from the jointly-seeded `shared_prng` (`Processor/instructions.h`), so offsets are common knowledge; the negative label is `(y+r) mod 10` kept secret and never opened with `r`. **Caveat (open):** with a public `r`, anything that later reveals information about the negative label reveals the same about `y` (today's secret `r` blocks that). The only openings are batch-aggregate losses, but a formal leakage statement was not made. Requires per-sample runtime re-indexing of secret arrays (local, untested) or a per-batch common offset (a different, correlated negative distribution).
* **Sparse/top-k gating:** not implemented; no privacy argument supports secret-dependent skipping.
* **Not claimed:** malicious security, zero leakage from probabilistic truncation, or any effect of the unresolved "domain too small for low-round truncation" warning.

## 10. Fixed-point and numerical limitations; what to run next (needs your approval)

* Plain SGD at lr 0.05 is at the stability edge; stochastic-rounded updates were emulated only at lr 0.01 earlier (≤ 0.2 pp). **Use lr 0.03 for the secure arms**; `A_CONST` constants checked in range for both batch sizes (`tests/test_ff_codesign_programs.py`).
* `sfix(16,31)` resolution 2^-16: with lr 0.03 the layer-2 weight update uses `A = 0.96, 2^-13`; resolution effects of the larger step on the 100,352-entry update chain are unmeasured.
* Plaintext is float32, secure is fixed-point with stochastic rounding: agreement for these variants must be shown by a secure run, not assumed.

**Proposed secure steps — NOT executed; each needs your go-ahead (I will not start any party process, compile or emulator on my own):**

| # | Command (from `~/MP-SPDZ`, `MP_SPDZ_ROOT=$HOME/MP-SPDZ`) | Expected budget | New artifacts (never an existing directory) |
|---|---|---|---|
| 1 | `cp <repo>/mpc/programs/ff/ff_opbench.mpc Programs/Source/ && env -u DEBUG python3 compile.py -M -E ring ff_opbench && env -u DEBUG Scripts/ring.sh ff_opbench 2>&1 \| tee <repo>/results/codesign/opbench_run_<ts>.log` | compile < 1 min, run 1–3 min, RSS < 1 GB; synthetic data only | `results/codesign/opbench_run_<ts>.log` |
| 2 | compile only: `python3 compile.py -M -E ring ff_codesign_base` and `… ff_codesign_fixednorm` (sources copied as above) | ~20–40 s each, ~750 MB RSS (matched compile: 18.8 s, 745 MB) | `results/mpc/ff/codesign/compile_only_<ts>/` |
| 3 | full seed-42 runs of `ff_codesign_base` and `ff_codesign_fixednorm` with the **existing** verified seed-42 bundle passed read-only via `-IF` (as in `command.txt` of the matched run; my generator keeps the input stream byte-compatible) | baseline-size: ≈ 254 s, 4.5 GB party-0, 14.7 GB global, ≤ 240 MB RSS per party; the fixed-norm run should be cheaper (unknown) | `results/mpc/ff/codesign/<ID>/seed42_run_<ts>/` (+ a verifier for the new programs, still to be written) |

I would run step 1 first (smallest, informative, no private data) and decide on step 3 from its numbers.

## 11. Reproducibility

```bash
PY=~/venvs/mp-spdz-ml/bin/python
env -u MP_SPDZ_ROOT -u FF_MATCHED_EMULATION $PY -m unittest discover -s tests            # 318 tests, 6 skipped (all compile/emulator tests gated off)
$PY experiments/ff_codesign/run_matrix.py budget optim sgdlr sgdmom adam_more symba symba_big symba_adam norm norm_adam tuned tuned2 pubneg base_adam_pubneg finalists
$PY experiments/ff_codesign/analyze.py budget optim …              # per-seed CSV
$PY experiments/ff_codesign/make_tables.py ; $PY experiments/ff_codesign/finalists_report.py
$PY experiments/ff_codesign/op_counts.py ; $PY experiments/ff_codesign/op_counts_mono.py
python3 scripts/build_ff_opbench.py ; python3 scripts/build_ff_codesign_programs.py --lr 0.03
```

The run scripts never overwrite an existing result file. Total plaintext compute ≈ 1 h on 7 cores. Source hashes at the time of writing: `ff.py` 54dbd56d…, `ff_matched.mpc` d087d4ac…, `ff_opbench.mpc` 42b69fa7…; `git` HEAD `ef00de1` + uncommitted tree; **nothing committed or pushed.**

## 12. Limitations and future work

One split and architecture, 5 seeds sharing one data split; tuned on the same validation set as the paired tests; plaintext only; secure cost unmeasured; the derived MPC programs uncompiled; no verifier for them yet; hard negatives, deep (≥ 4 layer) public-scale behaviour, wider layers, and BP re-tuned at equal footing are open; the BP-vs-FF
comparison must be redone with matched step-size tuning before any claim.

## 13. Final research decision

1. **Why was FF accuracy low?** Under-training: plain SGD with lr 0.01 for 200 updates per layer (+18.5 pp test from lr 0.05 alone, +27.6 pp validation by 60 epochs), compounded by a second layer that never learns in that regime and degrades the all-layer score.
2. **Bugs vs limitations?** No result-changing implementation bug was found. Algorithmic/configuration limitations: step size/budget, layer-2 scale mismatch, narrow SGD stability window, layer 1 never checkpointed, 2×128/5k scale. One metadata inconsistency (benchmark source hash) with no behavioural effect.
3. **Most useful paper?** For measurable accuracy: **Trifecta (SymBa)** — +2.5 pp val / +4.1 pp test over the best stable threshold-SGD setting, 5/5 seeds, but it behaves mainly as a gradient rescaling (worse under Adam). Hinton's paper supplies the normalization rationale that this work deliberately relaxes. Mono-Forward clarifies that locality is not the bottleneck.
4. **Stage-E contribution?** One change: **MPC-aware public-scale normalization** (replace the secret L2 normalization by `c = θ^(-1/2)`, folded into W2), evaluated against a baseline with the corrected step size. SymBa and public-offset negatives are secondary, separately ablated options.
5. **Operations eliminated/reduced?** Per run (counted): secret comparisons −44 %, element-wise multiplications −52 %, all square roots, 69 % of divisions, 7 serial comparison layers per normalization (≈ half of the comparisons in layer-2 training and in inference).
6. **Operations introduced?** One public product on W2 once; larger layer-2 input range; no new secret operation.
7. **Privacy/security preserved?** Same protocol, parameters, truncation, disclosure policy; no private value used to calibrate `c`; the layer-1→layer-2 length flow stays secret-shared; public-offset negatives need a separate leakage argument and are not part of the proposal.
8. **Training budget justified?** Keep the existing schedule (5 epochs/layer) with lr 0.03 for comparability (73.9 % test), and 20 epochs (87.4 %) as the accuracy point; no budget beyond 20 epochs is supported (diminishing: +0.3 pp/100 updates at 40–60 epochs, 20 epochs at lr 0.05 is already 88.4 %). Time-to-target is communication-bound; at the baseline step size 80 % costs ≈ 4× more.
9. **Improves the accuracy–communication trade-off?** Accuracy side: *yes for the step-size correction (measured, large), neutral for the public scale (measured)*. Communication side of the public scale: *plausible by counting, not measured*. **Therefore a successful co-design result is not yet demonstrated.**
10. **Missing evidence:** operator micro-benchmark and secure runs of the two derived programs (bytes, rounds, seconds; ≥ 3 seeds); stochastic-rounding emulation at lr 0.03; BP re-tuned for the BP–FF comparison; ≥ 4-layer behaviour of the public scale; a leakage argument for public-offset negatives; analysis of the low-round-truncation warning; verifier/bands for the new programs.
