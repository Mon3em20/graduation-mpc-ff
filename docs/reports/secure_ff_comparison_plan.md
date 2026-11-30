# Secure FF comparison plan (SECURE-FF-MATCHED-v1)

Machine-readable counterparts: `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/comparison/{data_equivalence_manifest,comparison_manifest}.json`. This document states the design and reporting rules. Measured Secure FF values (single run, seed 42) are in `docs/reports/secure_ff_implementation_readiness.md` §E/§G and in `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/comparison_table.md`; `comparison_post_run/` holds the post-run machine-readable manifests (the `comparison/` copies are the pre-run design record).

## 1. Principle

Each secure implementation is matched to **its own** plaintext baseline; the two algorithms are *not* forced to share a learning rule, optimizer or budget. What is shared is the data, the hidden backbone, the MPC stack and the reporting boundaries.

## 2. Common data (proven, not assumed)

| Fact | Evidence |
|---|---|
| Same MNIST copy, split policy, seed | `src.baselines.bp.datasets_and_indices` = `src.baselines.ff.get_data` (5,000/1,000/1,000, split seed 42, test = official-test permutation positions 1000–1999); raw-file SHA-256 recorded |
| Same images and labels | float32-pixel and uint8-label SHA-256 of validation, test and layer-1-epoch-1 records are identical between the dataset, the **executed** Secure BP bundle (`~/secure-bp-runs/SECURE-BP-MATCHED-v1_seed42_corrected`, read-only) and the Secure FF bundle |
| Training order | Secure BP epochs 1–5 and Secure FF layer-1 epochs 1–5 use one identical DataLoader construction and seed → equal order hashes; FF layer-2 epochs continue the generator (no restart), as the plaintext FF baseline does |
| Initialization | for seeds 42–46 `FF(128,2)` equals the first two layers of BP `make_model()` (tensor equality) |
| Representation | pixels and labels identical; the FF input replaces the first ten features by a one-hot (algorithm-specific); BP uses the label as a 10-class target. The FF representation is **not** the raw BP input |

## 3. Configurations

| Dimension | Secure BP (`SECURE-BP-MATCHED-v1`, executed, seed 42) | Secure FF (`SECURE-FF-MATCHED-v1`, seed-42 run measured) |
|---|---|---|
| Hidden backbone | 784-128-128 | 784-128-128 |
| Output mechanism | 10-class output head | 10-candidate all-layer goodness (no head) |
| Learning rule | global backpropagation | layer-local FF, greedy: layer 1 then layer 2 on frozen layer 1 |
| Optimizer | SGD lr 0.05 | per-layer SGD lr 0.01 |
| Batch | 128 (39) + 8 | 128 (39) + 8 |
| Training schedule | 5 network epochs | 5 epochs per hidden layer (10 layer-epochs) |
| Parameters | 118,282 | 116,992 (difference 128·10+10 = 1,290) |
| Negatives | none | uniform incorrect label, generated inside MPC |
| Checkpoint | final epoch | layer-2 epoch with best validation count (opened per epoch) |
| MPC | MP-SPDZ v0.4.4 `113c4e47`, Rep3 Ring, 3 parties, semi-honest honest majority, 64-bit ring, `sfix(16,31)`, `-M -E ring` — identical |

## 4. Actual work (analytic counts from the schedules — not measurements)

| Quantity | BP | FF |
|---|---:|---:|
| optimizer updates | 200 | 400 (200 per layer) |
| training sample presentations | 25,000 | 100,000 (50,000 positive + 50,000 negative) |
| network / layer-1 row forwards in training | 25,000 (network) | 100,000 layer-1 (50,000 trained + 50,000 frozen) + 50,000 layer-2 |
| normalization row operations (training) | 0 | 50,000 |
| secure negative-label generations | 0 | 50,000 |
| validation evaluations × rows | 1 × 1,000 | 5 × 1,000 × 10 candidates = 50,000 candidate rows |
| test inference rows | 1,000 | 1 × 1,000 × 10 = 10,000 candidate rows |

One FF layer-epoch is **not** equivalent to one BP epoch; five is a count of different things in the two columns.

## 5. Reporting rules (Track C)

1. Total cost under each method's complete baseline schedule, with explicit phase boundaries: input, preprocessing (included in MP-SPDZ `Time` for on-demand preprocessing), negative generation, positive/negative forward, local updates, validation, test inference. Compile time separately.
2. Cost per training-sample presentation, per update and per epoch / layer-epoch (FF: per phase from the timer deltas).
3. Time and communication to a **matched accuracy target** only if both learning curves reach it; otherwise print `not_reached`. Secure BP's single seed-42 run has only final validation/test accuracy (validation 76.7 %, test 77.2 %); Secure FF's epoch-wise validation counts are opened, so a matched-target comparison may or may not be possible — decide after the runs, never in advance. Validation accuracy of Secure FF is always that of the **selected checkpoint** (`FFM.best`); the last-epoch value is a separate informational row.
4. Per-party communication is party 0's counter; the global total is separate; never multiply one by three. Compiler-estimated rounds are not runtime rounds. Peak RSS is per process. **Known scope mismatches of the first single-run pair:** Secure BP's wall-clock and peak RSS cover the whole `compile-run.py` command (compile + parties), Secure FF's cover `ring.sh` / each party process only; Secure BP was compiled with `-l`, Secure FF without; both logs carry the low-round-truncation domain warning. Say so wherever the numbers are shown.
5. Utility claims need five seeds (43–46 bundles are supported but not generated or run) and timing repetitions; with seed 42 only, report a single-seed pairing and say so.
6. Plain counterpart rows: Plain BP seed 42 (`results/baselines/bp.csv`: test 77.2 %), Plain FF seed 42 (`results/baselines/ff.csv`, Benchmark v1, threshold 2.0: validation 62.0 %, test 62.7 %, selected layer-2 epoch 1). The recorded Plain FF accuracy (≈ 60 % mean over seeds) is far below BP at this budget; that is a property of the plaintext baseline, not of the secure implementation.
7. No claim that one method is "more efficient" than the other without the measured, boundary-matched numbers; Secure FF performs more local work (negatives, two phases, ten-candidate inference) per run by design.

## 6. Track definitions

* **A — Plain BP vs Secure BP:** existing evidence only (`docs/experimental-results/secure-bp-full-run/`); program SHA-256 `8134dd8d…`, bundle hashes in the integrity manifest (re-verified by the comparison manifest). Not re-run.
* **B — Plain FF vs Secure FF:** same split/images/architecture/hyperparameters/schedule, same normalization semantics, same uniform incorrect-label law, same ten-candidate all-layer inference and checkpoint rule; the independent reference reproduces the Plain FF baseline (seeds 42–46: loss deviation ≤ 4.2e-8, identical counts). Secure FF negatives are not bit-identical to the plaintext stream. Expected-value bands: `reference/tolerance_bands_seed42.json`.
* **C — Secure BP vs Secure FF:** §3–§5.
