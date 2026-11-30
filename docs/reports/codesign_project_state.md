# Co-design project state (Phase 0)

Date: 2026-11-30. Branch `feature/secure-ff-tiny`, `HEAD` = `ef00de17b88a98f5babeb1d8778c240565f1cdf5`, working tree dirty (all Secure-FF work is
**uncommitted/untracked**; nothing was committed or pushed by this task). Worktrees: one (`/home/abdelmonem/graduation-mpc-ff`). Branches: `feature/secure-ff-tiny`,
`main`, `origin/main`, `origin/docs/update-experiment-status`.

**The public `main` is NOT the latest state.** The full-size Secure FF program (`mpc/programs/ff/ff_matched.mpc`), the Secure FF input generators, references and
verifiers, and every Secure FF result exist only in this local, uncommitted workspace.

Status labels used below: **VERIFIED** = re-derived in this task by running code or recomputing hashes; **ARTIFACT** = read from a preserved CSV/log/JSON, not
re-run; **HISTORICAL** = recorded by earlier work whose provenance I could not re-derive; **CONFLICTING**; **MISSING**.

## 1. Environment

| Item | Value | Status |
|---|---|---|
| MP-SPDZ checkout | `~/MP-SPDZ`, tag `v0.4.4`, commit `113c4e47dd94bca9ecab029d2f0abe649bea5c52` (= `configs/ff_secure_matched.yaml`); its working tree only has untracked copies of project `.mpc` files in `Programs/Source` | VERIFIED |
| MPC configuration | Rep3 Ring (`replicated-ring-party.x`), 3 parties, semi-honest, honest majority, 64-bit ring, `sfix(16,31)`, default probabilistic truncation, compile `-M -E ring` | ARTIFACT (`command.txt`, YAML) |
| Python for plaintext work | `~/venvs/mp-spdz-ml/bin/python`, torch 2.14.1+cpu, torchvision 0.29.1+cpu, 8 cores, MNIST in `~/datasets` | VERIFIED |
| Model checkpoints on disk | **none** (no `.pt/.pth/.ckpt` outside `.venv`; checkpoints in `ff.py` live only in memory as `state_dict` copies) | MISSING |

## 2. Source hashes (SHA-256, this task)

| File | SHA-256 |
|---|---|
| `src/baselines/ff.py` (HEAD, unmodified) | `54dbd56dbc541adf7f1a413337720673f4b10baff40b9c90ae8a899d56021ea4` |
| `src/baselines/bp.py` | `e58a8675bc4e123bc282be3926c56180babdfe30778257c190367f3e02125212` |
| `mpc/programs/ff/ff_matched.mpc` | `d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4` (identical to the hash recorded in the bundle and both run directories) |

**CONFLICTING:** `results/benchmarks/plaintext/metadata.json` records `src/baselines/ff.py` = `ba6dad28…` and `bp.py` = `69efb600…`, which are **not** the hashes of the
committed files (`54dbd56…`, `e58a8675…`). `ba6dad28…` is the `ff.py` of commit `2204385`; commit `32d7358` (the Benchmark v1 commit) then refactored `ff.py`
(`train_layer_epoch`, `sample_negative_labels`, hard-negative support). Functional impact: **none observed** — the F0 parity run below reproduces the recorded
per-seed baseline numbers and the Secure-FF reference losses to the printed precision. The benchmark's exact source version is nevertheless not recoverable from its
metadata (MISSING: commit id per result row; no result CSV records a commit).

## 3. Reconciled evidence (experiments are kept separate; accuracies are never merged)

| Experiment | Split | Model / budget | Result | Status | Artifact |
|---|---|---|---|---|---|
| **Benchmark v1 BP** (project baseline) | 5,000 / 1,000 / 1,000 (split seed 42; test = official-test permutation positions 1000–1999) | 784-128-128-10, SGD 0.05, batch 128, 5 epochs, 200 updates, 25,000 presentations | mean test 75.96 % (SD 2.89, 71.7–78.4), seeds 42–46; seed 42: val 76.6, test 77.2 | ARTIFACT | `results/benchmarks/plaintext/{runs,summary}.csv` |
| **Benchmark v1 FF** | same | 784-128-128 ReLU, L2-norm, θ=2.0, SGD 0.01, batch 128, 5 epochs/layer, 400 updates, 100,000 presentations, uniform negatives, all-layer scoring | mean test 59.76 % (SD 3.18, 55.5–62.9); per seed test 62.7/55.5/59.9/57.8/62.9, val 62.0/57.6/65.1/59.2/64.3; **layer-2 epoch 1 selected in 5/5 seeds** | ARTIFACT; seeds 42, 43 re-derived | same; F0 parity: `results/codesign/F0_parity.json` |
| Historical FF threshold selection (stage A) | same, validation only | θ ∈ {0.5,1.5,2.0,3.0}, 5 seeds | validation-selected θ=3.0 (mean val 62.78 vs 61.64 at θ=2.0); test at θ=3.0 60.64 % (3 timing repetitions) | HISTORICAL/ARTIFACT | `results/baselines/ff.csv` (`threshold_*`, `aggregate`) |
| Full-data FF reference (4×128) | 50,000 / 10,000 / 9,000 (test = positions 1000–9999) | 784-128×4, 60 epochs/layer, θ=2.0, SGD 0.01, scoring excludes layer 1, 3 seeds | fixed-60: mean test 73.34 % (SD 1.62); validation-selected last-layer checkpoint (always epoch 1): 75.96 % (SD 0.78); ≈ 780 s/seed | ARTIFACT | `results/baselines/ff.csv` (`reference_ff_*`); log `results/archive/evidence/stage_a_ff_reference_checkpoint_v2.log` |
| FF negative comparison (same model, 3 seeds) | full-data | uniform vs `neutral_softmax_hard`, **both arms train the auxiliary predictor** | best-val-checkpoint test 75.96 % vs 75.01 %; best val 74.06 vs 72.97 %; fixed-60 test 73.34 vs 71.97 % (uniform better on all three seeds) | ARTIFACT | `results/baselines/ff.csv` (`negative_comparison_*`), log `stage_a_ff_negative_comparison_v1.log` |
| Bounded Secure BP | 90 / 30 / 30 | 784-8-10, batch 3, 3 epochs | A1: val 3/30, test 3/30; BP-COMP-001 val 13/30, test 14/30 | ARTIFACT | `results/mpc/bp/…`, `docs/reports/bp_mpc.md` |
| Secure BP matched (one run, seed 42) | 5,000 / 1,000 / 1,000 | 784-128-128-10, 5 epochs | val 76.7, test 77.2 %, `Time` 933.263 s, p0 1,497.67 MB, global 5,224.49 MB | ARTIFACT | `docs/experimental-results/secure-bp-full-run/` |
| **Secure FF matched (one run, seed 42)** | 5,000 / 1,000 / 1,000 | Benchmark-v1 FF, secure negatives, ten-candidate all-layer inference, secret checkpoint selection | selected layer-2 epoch 1, val 608/1000, test 609/1000 (60.9 %); `Time` 253.451 s; p0 4,501 MB / ~1.80 M runtime rounds; global 14,748.1 MB; per-party RSS ≤ 240.3 MB; verification hard 13/13, bands 17/17 | ARTIFACT | `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/` |

Record per result (provenance fields): code commit `ef00de1` + uncommitted tree for everything above (no result row stores its own commit — MISSING); split
identifier = `data_equivalence_manifest.json` hashes (`dataset_split_order.{train,validation,test}` image/label SHA-256, checked equal across Plain BP, Plain FF,
Secure BP and Secure FF bundles: all 14 checks pass, VERIFIED by reading the manifest); seeds as stated; checkpoint rule: Benchmark v1 = best layer-2 epoch on
validation (strictly greater, ties keep the earlier epoch, variant chosen per epoch among all-layer/second-layer) — **layer 1 is never checkpointed (final epoch
used)**; test is evaluated once after selection.

### F0 — baseline reproduction (VERIFIED in this task)

`experiments/ff_codesign/ff_lab.py` with default options (project baseline settings, same data helpers, same RNG streams) was run for seeds 42 and 43:
seed 42 validation 62.0 %, test 62.7 % (selected layer-2 epoch 1, all-layer); seed 43 validation 57.6 %, test 55.5 %; per-epoch layer-2 local losses
1.9474, 1.5704, 1.4046, 1.3941, 1.3933 for seed 42 — equal to the recorded plaintext reference and to the Secure-FF run's opened losses
(1.9466, 1.5699, 1.4046, 1.3939, 1.3932). The baseline is therefore reproducible; the conflicting metadata hash (§2) did not change behaviour.

## 4. Conflicts and gaps (nothing resolved by overwriting)

1. **CONFLICTING** benchmark metadata source hashes (§2).
2. **CONFLICTING (cosmetic):** `stage_a_ff_negative_comparison_v1.log` says it appended to `results/ff_mnist_results.csv`; the rows now live in `results/baselines/ff.csv`
   (files were renamed/moved; row counts 1,448 + 2,005 prior are not re-derivable).
3. `ff.csv` holds two `reference_ff_aggregate` rows (`hinton_ff_sanity_v1` without best-checkpoint fields, `hinton_ff_checkpoint_v2` with them) — identical fixed-60 values.
4. **Secure FF vs Plain FF (same seed 42):** 60.9 % vs 62.7 % test; cause **not analysed** by earlier work. This task shows (see root-cause report) that the secure model's
   selected checkpoint is layer-2 epoch 1 and that layer-1-only scoring would be at least as good.
5. All secure measurements are single runs; BP/FF secure scopes differ (compile `-l`, wall-clock, RSS scope). Both secure logs print the low-round-truncation domain
   warning ("computation domain is too small for low-round truncation; at least 103 bits"); unanalysed.
6. MISSING: per-result commit, saved weights, per-sample predictions, any secure operator-level profile.

## 5. What this phase concluded

The baseline is reproducible and the evidence base is internally consistent apart from the metadata hash conflict. The decisive observations that feed Phase 1 are already
visible in preserved artifacts: (a) layer-2 epoch 1 is selected in 5/5 seeds and in 3/3 full-data seeds for the last layer; (b) plaintext `second_layer_only` test
accuracy in all five Benchmark-v1 seeds is 4.2–8.7 %, i.e. at or **below chance**.
