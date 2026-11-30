# Secure BP vs Secure FF (seed 42) -- measured values only

Different learning rules and budgets by design (see docs/reports/secure_ff_comparison_plan.md); the rows are NOT an equal-work comparison.

| Quantity | Secure BP (SECURE-BP-MATCHED-v1) | Secure FF (SECURE-FF-MATCHED-v1) |
|---|---:|---:|
| MP-SPDZ `Time` (s, includes preprocessing) | 933.263 | 253.451 |
| party-0 data sent (MB) | 1497.67 | 4501 |
| global data sent (MB, all parties) | 5224.49 | 14748.1 |
| max party peak RSS (MB) | 750.2 | 240.3 |
| validation accuracy (%) | 76.7 | 58.1 (last layer-2 epoch; the selected-checkpoint count is in verification.txt) |
| test accuracy (%) | 77.2 | 60.9 |
| Plain counterpart test accuracy (%) | 77.2 (Plain BP) | 62.7 (Plain FF, recorded baseline) |

## Secure FF phases (party-0 timer deltas; MB and rounds are party-0 counters)

| Phase | Calls | Total seconds | Total MB | Total rounds |
|---|---:|---:|---:|---:|
| layer1_training_epoch | 5 | 71.392 | 1241.10 | 405140 |
| layer2_training_epoch | 5 | 100.117 | 1699.00 | 788738 |
| validation_inference | 5 | 68.114 | 1295.93 | 502000 |
| test_inference | 1 | 13.424 | 259.19 | 100400 |

Boundaries: phase deltas exclude input reading and model loading; the `Time` line includes everything the party executed. Do not subtract or compare them across rows.
