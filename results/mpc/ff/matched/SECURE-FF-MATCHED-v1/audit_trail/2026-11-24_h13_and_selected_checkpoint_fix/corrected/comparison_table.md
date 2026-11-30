# Secure BP vs Secure FF (seed 42) -- measured values only

**Single run per method, one seed. No variance estimate and no statistical-significance claim.** Secure BP and Secure FF use different learning rules, budgets and workloads by design (see docs/reports/secure_ff_comparison_plan.md): this is **not** an equal-work comparison and the rows must not be read as a speed or efficiency ranking.

| Quantity | Secure BP (SECURE-BP-MATCHED-v1) | Secure FF (SECURE-FF-MATCHED-v1) |
|---|---:|---:|
| MP-SPDZ `Time` (s; the log states: including preprocessing) | 933.263 | 253.451 |
| External wall-clock (s) -- scopes differ, see note 1 | 948.40 | 254.07 |
| Compile time (s) | not recorded separately | 18.76 |
| Party-0 data sent (MB) | 1497.67 | 4501 |
| Global data sent (MB, all parties; not party-0 x 3) | 5224.49 | 14748.1 |
| Party-0 runtime rounds (measured, `~` as printed by MP-SPDZ) | 8,928,348 | 1,799,138 |
| Peak RSS (MB) -- scopes differ, see note 2 | 750.2 (whole compile-run command) | 240.3 (max of per-party peaks 239.8, 240.0, 240.3) |
| Selected checkpoint | final epoch 5 (no checkpoint selection) | layer-2 epoch 1 |
| **Selected checkpoint validation accuracy (%)** | 76.7 (767/1000, final-epoch model) | 60.8 (608/1000, `FFM.best`) |
| Last-epoch validation accuracy (%) (informational only) | 76.7 (epoch 5) | 58.1 (layer-2 epoch 5) |
| Test accuracy (%) (selected checkpoint for FF) | 77.2 (772/1000) | 60.9 |
| Plain counterpart, seed 42, validation (%) | 76.6 (Plain BP, epoch 5) | 62.0 (Plain FF, selected epoch 1) |
| Plain counterpart, seed 42, test (%) | 77.2 (Plain BP) | 62.7 (Plain FF, Benchmark v1) |

## Secure FF phases (party-0 timer deltas; MB and rounds are party-0 counters)

| Phase | Calls | Total seconds | Total MB | Total rounds |
|---|---:|---:|---:|---:|
| layer1_training_epoch | 5 | 71.392 | 1241.10 | 405,140 |
| layer2_training_epoch | 5 | 100.117 | 1699.00 | 788,738 |
| validation_inference | 5 | 68.114 | 1295.93 | 502,000 |
| test_inference | 1 | 13.424 | 259.19 | 100,400 |

Phase deltas come from the cumulative `Stopped timer` lines of party 0; they exclude input reading and model loading, whereas `Time` covers everything the party executed. Do not subtract phases from `Time` or compare them across rows. Compiler-estimated rounds are not runtime rounds and are not shown.

## Notes on scopes

1. **Wall-clock.** Secure BP: `/usr/bin/time` around the whole `compile-run.py` command (compilation + three party processes). Secure FF: `/usr/bin/time` around `Scripts/ring.sh` only; its compile time is the separate row.
2. **Peak RSS.** Secure BP: *Maximum resident set size* of the whole `compile-run.py` command tree (compile and party processes are not separable; it may reflect the compile step - the Secure FF compile step alone peaked at 727.2 MB). Secure FF: peak RSS of each of the three party processes measured by a per-process wrapper, compile excluded. The two values are not like-for-like.
3. **Compile flags.** The Secure BP run was compiled through `compile-run.py -l -M -E ring` (`-l` recorded in its log: yes); the Secure FF run through `compile.py -M -E ring` without `-l`. `-l` rewrites `for ... in range` and `if` statements of the source text; it has not been used or evaluated for `ff_matched.mpc`, `bp_matched_matrix.mpc` contains no `if` statements, and the effect of `-l` on its `for` loops has not been isolated.
4. **Truncation-domain warning.** MP-SPDZ printed "The computation domain is too small for low-round truncation ..." in the Secure BP log (True) and in the Secure FF log (True); both runs completed with exit status 0 and the warning is an unresolved limitation of the common 64-bit-ring configuration, not an error.
5. **Preprocessing.** Both `Time` lines are labelled by MP-SPDZ as including preprocessing (offline phase).
6. **Accuracy rows.** Secure FF validation accuracy is that of the *selected* checkpoint; the last-epoch value is shown separately and is not the selected checkpoint. Secure BP reports its final-epoch model.

## Provenance

* Secure FF: `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/secure_ff_measured.json`
* Secure BP metrics: saved run log /home/abdelmonem/secure-bp-runs/SECURE-BP-MATCHED-MATRIX-v1_full_seed42_run_20261115_234946/full.log; report docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md (log and report agree on Time, party-0 data, global data and RSS: {'time_s': (933.263, 933.263), 'party0_mb': (1497.67, 1497.67), 'global_mb': (5224.49, 5224.49), 'max_rss_kb': (768248, 768248)})
* Accuracies: `docs/experimental-results/secure-bp-full-run/results.csv`; Plain FF: `results/baselines/ff.csv`
