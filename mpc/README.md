# MPC programs

MP-SPDZ is an external dependency, not a Python package in this repository.
Set `MP_SPDZ_ROOT` to a pinned MP-SPDZ v0.4.4 checkout at commit
`113c4e47dd94bca9ecab029d2f0abe649bea5c52`.

## Programs

- `programs/bp/bp_tiny.mpc` is a 2-2-1 secret BP correctness prototype. It
  deliberately reveals synthetic forward, loss, gradient, and update
  diagnostics for comparison with `scripts/verify/verify_bp.py`.
- `programs/bp/relu_edge.mpc` checks inactive and active ReLU behavior using
  synthetic inputs. Its revealed values are not private MNIST results.
- `programs/bp/bp_train.mpc` is the bounded end-to-end secure BP program. It
  trains a `784-8-10` model using stable softmax cross-entropy, strict
  derivative `(0 < pre[j])`, secure forward and backward passes, weight and
  bias gradients, SGD updates, and persistent parameters. It consumes three
  party input streams and reveals only aggregate validation/test losses and
  correct counts.
- `programs/bp/bp_matched.mpc` is the additive
  `SECURE-BP-MATCHED-v1` program. It trains the plaintext benchmark's
  `784-128-128-10` model with the same five-epoch schedule and parameter
  count. Generate its full-size input streams with
  `scripts/prepare_secure_bp_matched.py`; do not overwrite the bounded
  experiment's inputs or logs.
- `programs/bp/bp_matched_matrix.mpc` is the batched-matrix implementation of
  the same `SECURE-BP-MATCHED-v1` experiment that was actually executed (one
  full seed-42 run; evidence in
  `docs/experimental-results/secure-bp-full-run/`). `bp_matched.mpc` is the
  verified-but-infeasible scalar reference
  (`docs/reports/secure_bp_matched_matrix_v1.md`).
- Both future profiles are rendered from
  `programs/bp/bp_secure_template.mpc.in` with
  `scripts/generate_secure_bp_program.py`. The historical `bp_train.mpc`
  remains an immutable compatibility snapshot.

### Secure Forward-Forward programs (`programs/ff/`)

Each file is an isolated stage; earlier stages' sources and evidence are not
modified by later ones.

- `ff_tiny.mpc` (`SECURE-FF-TINY-v1`): `2-3-2` synthetic correctness fixture.
- `ff_prescale.mpc` (`SECURE-FF-PRESCALE-v1`): stable L2 normalization, secure
  negative-label generation, ten-candidate inference smoke.
- `ff_train_smoke.mpc` (`SECURE-FF-TRAIN-SMOKE-v1`): secret one-hot negative
  embedding, audited rejection sampler, one `784-128-128` batch-128 step.
- `ff_matched.mpc` (`SECURE-FF-MATCHED-v1`): full-size Benchmark-v1 Secure FF
  training and evaluation. Compile-time profile `full` (default; the official
  5,000/1,000/1,000 experiment) or `mini` (20/10/10 rehearsal). It opens only
  per-epoch aggregate losses, validation correct counts, the selected epoch, the
  test correct count and the sampler failure count. It was executed manually on
  2026-11-22 (mini and full, seed 42; single runs).

Run Secure FF only through `scripts/run_secure_ff_matched.sh` (`preflight`,
`compile`, or the guarded `run`, see
`docs/reports/secure_ff_manual_run.md`): it passes inputs with `-IF` and never
touches `Player-Data/Input-P*-0`. Input bundles come from
`scripts/prepare_secure_ff_matched.py`.

All programs use the three-party semi-honest honest-majority Rep3 Ring
protocol, a 64-bit ring, and `sfix(16,31)`. The full training run uses the
deterministic 90/30/30 MNIST subset, batch size 3, three epochs, and learning
rate `0.05`.

## Input and execution workflow

For `BP-COMP-001`, run `scripts/prepare_mpc_data.py` with an output directory,
`--shuffle-training`, `--initialization-method he_xavier`,
`--order-seed 42042`, and `--initialization-seed 42`. It requires MNIST under
`~/datasets/MNIST`, writes `Input-P0-0`, `Input-P1-0`, and `Input-P2-0`, and
records deterministic indices, epoch order, exact initial parameters, and
hashes in the manifest. Copy those files into the external MP-SPDZ
`Player-Data` directory before execution.

```bash
MP_SPDZ_ROOT="$HOME/MP-SPDZ" \
MP_SPDZ_PYTHON="$HOME/venvs/mp-spdz-ml/bin/python" \
./scripts/run_mpc.sh bp_train.mpc /path/to/unique.log
```

The runner copies only the requested authoritative source into
`Programs/Source`, compiles with `-M -E ring`, and records the selected log.
It does not prepare inputs or modify MP-SPDZ source or keys.

The preserved strict-ReLU evidence is
`results/mpc/bp/training/relu_strict_edge_audit.log`. Its exact diagnostic
source is not tracked in this repository, so that output is evidence of the
recorded execution but is not fully reproducible from repository files alone.
The newly tracked `programs/bp/relu_strict_edge.mpc` and
`scripts/verify/verify_relu_strict.py` reproduce the same public boundary
test without relabeling the historical log.

`BP-COMP-001` uses the same program and protocol with a separate input and
metadata directory under `results/mpc/bp/comparison_baseline/`. Its party
training records are deterministically shuffled by epoch and its exact
He/Xavier initial parameters are stored beside the inputs.
