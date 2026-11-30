# Research decisions

| Topic | Decision and evidence | Status |
|---|---|---|
| Dataset | MNIST. Plaintext Benchmark v1 uses 5,000/1,000/1,000; bounded MPC BP uses 90/30/30 with deterministic stratified selection. | Selected |
| Plaintext BP | Project baseline is `784-128-128-10`, five epochs, batch size 128, learning rate 0.05. | Implemented |
| Plaintext FF | Source baseline uses 128-unit local layers, threshold 2.0, L2 normalization, learning rate 0.01, batch size 128, five epochs per layer, and uniform incorrect-label negatives; hard negatives are a comparison. | Implemented |
| MPC framework | MP-SPDZ v0.4.4, commit `113c4e47dd94bca9ecab029d2f0abe649bea5c52`. | Pinned |
| MPC protocol | Three-party semi-honest honest-majority Rep3 Ring. | Selected |
| Ring | 64-bit ring. | Selected |
| Fixed point | `sfix(16,31)` is used by Tiny tests and the full `784-8-10` BP implementation. | Implemented |
| Probabilistic truncation | A0-original and A1-relu-corrected use the retained runtime default `use_trunc_pr=True`. It carries a qualified stand-alone modified-functionality limitation; no zero-leakage or UC claim is made. | Qualified |
| Split conversion | `use_split(3)` is documented separately from truncation and is not treated as a security proof. | Retained |
| Secure BP baseline | A1-relu-corrected is the complete bounded 90-update Secure BP run; A0-original is historical evidence. | Stage B complete |
| Comparison-ready BP | BP-COMP-001 preserves the 90/30/30 indices and ownership, uses deterministic per-party epoch shuffling (`42042`), and exact He/Xavier initialization (`42`). | Recorded reference |
| Secure FF | Tiny synthetic prototype `SECURE-FF-TINY-v1`, pre-scaling validation `SECURE-FF-PRESCALE-v1` and the one-batch training gate `SECURE-FF-TRAIN-SMOKE-v1` compiled, executed and verified; the full-size program `SECURE-FF-MATCHED-v1` (`ff_matched.mpc`, seed-42 inputs, references, verifiers, guarded manual runner) was executed manually on 2026-11-22: mini rehearsal (hard 13/13) and full seed-42 run (hard 13/13 after the H13 verifier correction, bands 17/17; selected checkpoint validation 60.8 %, test 60.9 %). Single run, one seed; the Secure FF/Secure BP table is not an equal-work comparison. | Stage C in progress (seeds 43-46, repetitions and analysis pending) |
| Secure BP matched | `SECURE-BP-MATCHED-v1` (`bp_matched_matrix.mpc`, seed 42, `784-128-128-10`, 5,000/1,000/1,000, five epochs) completed one full run: validation 76.7 %, test 77.2 %, MP-SPDZ `Time` 933.263 s; evidence in `docs/experimental-results/secure-bp-full-run/` (single run; unresolved truncation-domain warning). | Single-run evidence recorded |
| Profiling | Stage D must profile per-operation BP and FF costs; compiler counters and total run statistics do not satisfy it. | Not started |
| Hard negatives | The preliminary plaintext comparison is evidence for Stage A, not automatically Stage E. | Preliminary |
| Stage E | Select one measured FF bottleneck, implement one MPC-aware modification, compare with unmodified Secure FF, and perform an ablation. | Not started |
| Stage F | SNN, gating, selective activation, other datasets, and extra protocols are optional after Stages A-E. | Optional, not started |

MASCOT appears only in separate tutorial evidence and is not the selected
project training protocol. The final BP-versus-FF comparison is a mandatory
cross-stage outcome, not Stage F. No supervisor approval is inferred by these
decisions.
