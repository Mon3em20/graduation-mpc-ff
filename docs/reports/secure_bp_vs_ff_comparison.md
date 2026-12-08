# Secure BP vs Secure FF — comparison of the existing Seed-42 runs

Date: 2026-12-01 · Written for: the thesis author (seminar / supervisors).
Status: **documentation only**. Every number below was extracted by `scripts/reporting/extract_comparison_table.py` from the original run logs (CSV: `docs/reports/secure_comparison_table.csv`). Nothing was re-run, recompiled or estimated. Evidence-scope limits are in `comparison_limitations_and_open_issues.md`.

## Table A — Secure BP vs Secure FF (one full run each, seed 42)

Common to all rows: MP-SPDZ v0.4.4 (`113c4e47…`), Rep3 Ring, 3 parties as 3 processes on one WSL2 host, semi-honest honest-majority, 64-bit ring, `sfix(16,31)`, dataset split 5,000 train / 1,000 validation / 1,000 test (split seed 42; `data_equivalence_manifest.json`: `all_pass: true`). The BP and FF **input bundles are different files** (same underlying split and indices, verified by the manifest).

| | Secure BP | Secure FF — Original (LR 0.01) | Secure FF — Public Scaling (LR 0.03) |
|---|---|---|---|
| Architecture | 784-128-128-10, output layer, softmax + cross-entropy (118,282 parameters) | 784-128-128, two local layers, no output layer (116,992) | same as Original FF |
| Learning rule | global backpropagation | layer-local goodness objective (each layer still computes local gradients) | same, secret L2 norm replaced by a public constant scale |
| Learning rate | 0.05 | 0.01 | 0.03 (layer-2 weights 0.015 after folding) |
| Batch / epochs | 128 (+ final batch 8) / 5 | 128 (+8) / 5 per layer | same |
| **Training updates** | **200** | **400** (200 per layer) | **400** |
| **Data presentations** | **25,000** (5,000 × 5) | **100,000** (50,000 positive + 50,000 negative) | **100,000** |
| Checkpoint rule | fixed: epoch 5 | best of 5 layer-2 epochs on validation | same rule (selected epoch 2) |
| Evaluation | softmax argmax | ten-candidate goodness (g₁+g₂) | same |
| Compiler flags | `-l -M -E ring` (`compile-run.py`) | `-M -E ring` | `-M -E ring` |
| Validation accuracy | 767/1000 = **76.7 %** | 608/1000 = **60.8 %** | 787/1000 = **78.7 %** |
| Test accuracy | 772/1000 = **77.2 %** | 609/1000 = **60.9 %** | 769/1000 = **76.9 %** |
| MP-SPDZ time (incl. preprocessing) | 933.263 s | 253.451 s | 201.461 s |
| Wall time | 948.4 s (**includes compilation**, `compile-run.py` wrapper) | 254.07 s (run only) | 202.29 s (run only) |
| Compile time | not recorded separately | 18.76 s | 20.75 s |
| Party-0 communication | 1,497.67 MB | 4,501.0 MB | 2,963.91 MB |
| Global communication | 5,224.49 MB | 14,748.1 MB | 9,867.69 MB |
| Runtime rounds (party 0) | 8,928,348 | 1,799,138 | 1,009,220 |
| Peak memory | 768,248 KB = 750.2 MiB, max RSS over the wrapper's child processes | 239.8 / 240.0 / 240.3 MiB per party | 195.5 / 195.6 / 195.6 MiB per party |
| **Memory comparable?** | **No** — different instrumentation | between the two FF rows: yes | between the two FF rows: yes |
| Truncation warning | present | present | present (unresolved, see limitations) |
| Source | `~/secure-bp-runs/…_20261115_234946/full.log` (outside the repository) | `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/` | `results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/seed42_B_full_20261201_131445/` |

The middle FF experiment (Higher-LR FF, LR 0.03 with secret L2 normalisation) is in `forward_forward_experimental_progression.md`; its communication and rounds are identical to Original FF (4,501.0 MB, 14,748.1 MB, 1,799,138 rounds), its validation/test accuracy is 77.1 % / 74.9 % and its MP-SPDZ time 290.444 s.

## What differs between the BP and FF runs (read before using any ratio)

1. **Workload.** FF performs twice the updates and four times the sample presentations, and each FF run additionally evaluates ten candidate labels per sample on 5 validation sweeps (the BP run evaluates validation and test once). One FF "presentation" is one pass of one (positive or negative) row through the layers being trained; one BP presentation is one forward + backward pass. They are not interchangeable units, so **no per-presentation normalisation is offered**.
2. **Learning rates differ (0.05 vs 0.01/0.03).** They belong to different algorithms and were not tuned jointly; neither learning rate was selected for fairness.
3. **Architecture and output mechanism differ** (BP has an output layer; FF scores candidates by goodness).
4. **Compiler flags differ** (`-l` for BP only). The effect of `-l` was not measured.
5. **Memory and wall time were measured differently** (BP: wrapper; FF: per party; BP wall includes compilation).
6. **Different input bundle files, different execution dates (BP 2026-11-15/16; FF 2026-11-22 and 2026-12-01), one run and one seed each**, on a shared host.

## Descriptive arithmetic only (not an efficiency claim)

Ratios of the table values (FF ÷ BP): Original FF — party-0 bytes 3.01×, global bytes 2.82×, rounds 0.20×, MP-SPDZ time 0.27×. Public-Scaling FF — party-0 bytes 1.98×, global bytes 1.89×, rounds 0.113×, MP-SPDZ time 0.216×.
These describe the two programs as measured. They show that the FF program sends **more bytes but needs far fewer rounds** than the BP program. Because the workloads, learning rates, flags and measurement scopes differ, **they do not show that FF is faster or cheaper than BP**, and on a network with real latency or limited bandwidth the picture could differ (not measured).

## Which comparisons are valid

| Comparison | Status |
|---|---|
| BP test accuracy (77.2 %) vs FF (60.9 % / 74.9 % / 76.9 %) | **Descriptive only** — different learning rates, budgets and heads; the original FF was under-trained at LR 0.01 |
| BP vs FF bytes, rounds, time | **Descriptive only** — unmatched workloads and flags |
| BP vs FF memory | **Not comparable** |
| Secure BP vs plaintext BP (772/1000 in both) | Valid for correctness of this one run (same final test count); single seed |
| Between the FF rows | See the progression document |

Not claimed anywhere in this document: that FF is generally more efficient than BP, that either result is statistically stable (one seed, one run each), or that the truncation warning is harmless.
