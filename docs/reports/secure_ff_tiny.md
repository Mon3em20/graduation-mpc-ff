# Secure FF Tiny Prototype (`SECURE-FF-TINY-v1`)

Status: **Tiny prototype validated on a synthetic fixture.** This is *not*
Stage C. Stage C requires Secure FF on the project's comparison model and data,
or a supervisor-accepted blocker; neither exists yet.

Evidence root: `results/mpc/ff/tiny/SECURE-FF-TINY-v1/official_20261122_a/`
(manifest: `manifest.json`). Design notes: [secure_ff_tiny_design.md](../secure_ff_tiny_design.md).

## 1. Objective

Show, on a deliberately small deterministic fixture, that the Secure FF
building blocks — forward passes on positive/negative branches, strict ReLU,
pre-normalisation goodness, softplus local loss, local gradients, SGD,
L2 normalisation, layer-wise training with frozen earlier layers — run under
the project's MPC configuration and agree with an independent plaintext
reference. Separate milestones, each with its own status:

| Milestone | Status | Evidence |
|---|---|---|
| MP-SPDZ source | done | `mpc/programs/ff/ff_tiny.mpc` |
| Independent Python reference (float + sfix quantization emulator) | done | `scripts/reference/ff_tiny_reference.py` |
| Fixture/input generator | done | `scripts/prepare_ff_tiny.py` |
| Unit tests | done, passing | `tests/test_ff_tiny_*.py`, `official_20261122_a/tests/*.log` |
| MPC compilation | done, 3 modes | `runs/*/run_stdout.log` (`Program requires at most`, bytecode `Hash:`) |
| Actual 3-party Rep3 Ring execution | done, 3 modes, exit 0 | `runs/*/` incl. `party{0,1,2}.log` |
| MPC output vs reference | 69/69 checks within calibrated tolerance | `verification/verification.{txt,json}` |
| Full Secure FF / MNIST / secure negative generation | **not done** | — |

## 2. Algorithm

Per layer `z = xW + b`, `h = relu(z)`, `g = sum h^2` (pre-normalisation),
`L = mean softplus(theta - g+) + mean softplus(g- - theta)`, `theta = 2.0`;
local SGD; forwarded activation `h / max(||h||, 1e-6)`; earlier layers frozen.
Derivation and mapping to `src/baselines/ff.py` are in the design notes.

## 3. Configuration (unchanged from the project)

MP-SPDZ v0.4.4 (`113c4e47dd94bca9ecab029d2f0abe649bea5c52`, confirmed by `git rev-parse`
in the installation), Rep3 Ring (`replicated-ring-party.x`, sha256 in manifest),
3 parties, semi-honest, honest majority, 64-bit ring, `sfix(16,31)`, compile
`-M -E ring`, default probabilistic truncation (not changed; the runtime
prints "computation domain too small for low-round truncation" as in earlier
runs), compiler-selected 3-way split conversion (`integer 3-way splits` in the
resource summary). Runtime: 3 local processes on one WSL2 host.
Command (from `runs/train_diag/command.txt`):
`env -u DEBUG python3 Scripts/compile-run.py -M -E ring ff_tiny train diag -- -IF <inputs>/Input`.

## 4. Fixture and input ownership

Architecture 2-3-2, `B = 2` rows per branch, theta 2.0, lr 0.05 (deliberate; the
plaintext baseline uses 0.01 — the larger step makes updates ≫ quantisation
noise), 2 updates per layer. All values are dyadic rationals (exact in
`sfix(16,31)`):

```
W1 = [[ 1.0,-1.0, 0.5],[ 0.5, 1.5,-1.0]]  b1 = [0.5, 0.5, 0.25]
W2 = [[ 1.0,-0.5],[ 0.5, 1.0],[-1.0, 0.5]]  b2 = [0.25,-0.25]
x_pos = [[1.0,0.5],[0.5,1.5]]               x_neg = [[-0.5,0.5],[0.5,0.0]]
```

It exercises: positive and negative pre-activations; an exact zero
(`z = 0`, layer 1 update 1, negative row 2, unit 2); pos ≠ neg goodness
(3.1875/8.125 vs 3.125/1.25); non-zero gradients; updates of size 1e-2…5e-2;
L2 normalisation of non-trivial rows (asserted in `test_fixture_exercises_required_cases`).

| Party | Supplies (text input, in this order) | Tokens |
|---|---|---|
| 0 | W1 (row-major `[in,out]`), b1, W2, b2 — the model | 17 |
| 1 | positive batch | 4 |
| 2 | negative batch | 4 |

Inputs are read with `-IF <bundle>/Input`; `Player-Data/Input-P*-0` was neither
read nor modified (hashes identical before/after, `manifest.json: player_data_unmodified`).
Input hashes (train): P0 `e955b424…`, P1 `2935ebda…`, P2 `3135b659…`; counts
`[17,4,4]`; source and bundle both carry `SECURE-FF-TINY-v1` and metadata hashes
re-verified against the files (`source_input_same_experiment`, `input_hashes_match_metadata`).
All values enter as secret inputs, so no secure operation is constant-folded;
only the architecture, theta and lr are public compile-time constants.

## 5. Python reference methodology

`ff_tiny_reference.py` is pure Python and imports nothing from the MPC code or
logs. (1) `float_reference`: IEEE double, analytic gradients; (2)
`finite_difference_gradients`: central differences of the exact loss; (3)
`fixed_reference`: an `sfix(16,31)` *quantisation emulator* (round-to-nearest in
place of probabilistic truncation; exp/log/sqrt/division modelled as exact then
quantised). The emulator does **not** model the secure approximations or the
random truncation bit and is **not** a substitute for the MPC run; it is shown
only as `emulator_max_abs_diff` in `verification.json`. A torch cross-check
(`test_matches_pytorch_autograd_with_baseline_semantics`, needs the venv with
torch) confirms the reference equals PyTorch autograd with the baseline's own
expressions to 1e-12 for both layers.

## 6. Results

### 6.1 Unit tests (commands and outcomes in `manifest.json: tests`)

| Command | Outcome |
|---|---|
| `python3 -m unittest tests.test_ff_tiny_{reference,program,verification}` (system Python, MP_SPDZ_ROOT set) | 40 tests OK, 1 skipped (torch cross-check: no torch in this interpreter) |
| same with `~/venvs/mp-spdz-ml/bin/python` | 40 OK, 1 skipped (config/YAML test: no PyYAML in the venv) |
| full suite, venv python (`unittest discover -s tests`) | 108 tests OK, 1 skipped |
| full suite, system python | 5 pre-existing modules fail to import (`torch` missing there); unrelated to this work |

The verification tests also feed deliberately wrong logs (derivative 1 at
zero, missing factor 2, wrong SGD sign, goodness after normalisation, lost
state, un-normalised zero row, overflow, extra disclosure in prod mode) and
require the checker to reject each.

### 6.2 MPC vs reference (official run; `verification/verification.txt`)

Worst error per test class (absolute; 1 ulp = 1.526e-5). Tolerances
(`TOLERANCE_ULPS` in `verify_ff_tiny.py`) were set **before** this run from 10
independent real MPC runs per mode (`calibration/`, rule
`max(4, ceil(2 x worst))` ulp, 0 for exact tests). Probabilistic truncation
makes errors vary run to run, so one run alone cannot calibrate them.

| ID | Test | Worst abs error | Tolerance | Result |
|---|---|---|---|---|
| T01 | ReLU −,0,+ and derivative at 0 (secret inputs) | 0 | 0 | PASS |
| T02 | goodness (rows, all steps, final) | 1.97e-4 (13 ulp) | 2.6e-4 | PASS |
| T03 | softplus (grid ±16, all steps) | 5.4e-5 | 1.5e-4 | PASS |
| T04 | sigmoid | 3.9e-5 | 9.2e-5 | PASS |
| T05/T06 | positive / negative branch z,h,g | 1.4e-4 / 7.1e-5 | 2.4e-4 / 1.4e-4 | PASS |
| T07 | local loss | 3.0e-5 | 1.2e-4 | PASS |
| T08 | dz, dW, db vs analytic **and** vs finite differences | 4.6e-5 | 1.7e-4 | PASS |
| T09/T10 | weight / bias SGD update | 1.5e-5 / 1.6e-5 | 6.1e-5 | PASS |
| T11 | L2 norm: all-zero row exact; rows (g up to 400) 1.95e-4; trained layers 2.2e-5 | see table | 4.0e-4 / 7.6e-5 | PASS |
| T12/T13 | layer 1 / 2 training: 2 updates ran, losses match and decrease | 1.3e-5 / 2.9e-5 | 1.1e-4 / 1.2e-4 | PASS |
| T14 | persistent state: final W,b; update 2 consumed update-1 state | 1.6e-5 | 6.1e-5 | PASS |
| T15 | finite, |v| ≪ 2^15, no error lines | — | — | PASS |
| T16 | two-candidate inference scores / decision | 1.5e-4 / exact | 3.8e-4 / 0 | PASS |
| T17 | prod mode: aggregates match; only `AGG.*` opened | 1.7e-5 | 1.5e-4 | PASS |

Per-test rows with fixture, expected, actual, absolute and relative error and
evidence path are in `verification/verification.json`. Relative error is
reported for |expected| ≥ 1e-2; the largest are 1.2e-3 (softplus grid, small values such as softplus(−4) = 0.018) and 8e-4 (layer-2 update-2 `dW`/`db`); both occur on small values, where 1 ulp is a larger fraction.

Reference values (float): layer-1 loss 1.030698 → 0.907313, layer-2 1.270943 →
1.150847; MPC (diag): 1.030701 → 0.907288 and 1.270935 → 1.150864.

### 6.3 Discrepancies and approximations (investigated, not tolerated away)

* MP-SPDZ `sqrt` + division gave ~3e-4 relative error (`sqrt(25)=5.0018`);
  fixed by one Newton step (measured improvement to ≤ 2 ulp in training range).
* Softplus/sigmoid are MP-SPDZ approximations: error ≤ 4.5 ulp / 3 ulp;
  `softplus(-16)` came out as −1 ulp and `sigmoid(12)` as 1.000015 (unclamped).
* `1/sqrt(g)` has ~2^-17 absolute resolution, so at g = 400 the normalised
  output is only good to ~13 ulp (grid row, T11 tolerance 26 ulp).
* A row whose components are all < 2^-8 gets `g = 0` and normalises to zero
  where PyTorch gives a unit vector (observation log under `observations/`).
  Irrelevant for the fixture, a **risk for full-size FF** (sparse/small activations).
* Finite-difference check of the update at the ReLU kink is O(step) accurate
  (2e-8 at 1e-6); documented in the unit test.
* The sfix emulator tracks the float reference to ≤ 8e-5; MPC adds the random truncation noise.

### 6.4 Runtime and communication (measured on the local WSL2 loopback host)

| Mode | Time | Party-0 data / rounds | Global data | Compiler VM rounds |
|---|---|---|---|---|
| components | 0.052 s | 0.050 MB / 619 | 0.159 MB | 390 |
| train diag | 0.232 s | 0.076 MB / 2650 | 0.240 MB | 1725 |
| train prod | 0.231 s | 0.072 MB / 2638 | 0.230 MB | 1713 |

Includes preprocessing (MP-SPDZ reports it so). The runtime warns that >95 % of
time is communication latency (3 localhost processes, tiny data). **Peak memory
was not measured.** These numbers say nothing about full-size cost and must not
be compared with Secure BP.

## 7. Disclosure (what is opened)

* `components` and `train diag`: deliberately open the intermediates listed in
  the design notes (inputs of the component tests, z, ReLU masks, h, goodness,
  softplus/sigmoid, dz, dW, db, updated weights, normalised activations,
  inference scores). Safe only because every value is a public synthetic
  fixture; this is a correctness diagnostic.
* `train prod`: opens only the last-update batch-mean local loss per layer and
  the number of examples where the positive candidate wins (all `AGG.*`;
  checked by T17 and by a source-level test that every other `show` is behind
  `if DIAG`). With a batch of 2 even these aggregates are revealing — acceptable
  only for the synthetic fixture.
* Truncation is the runtime default (probabilistic); the project's qualified
  statement (no zero-leakage or UC claim) applies unchanged. Not changed to
  silence any warning.

## 8. Security limitations

Semi-honest, honest-majority, at most one corrupted party; no malicious
security; no formal proof; no zero-leakage claim for the approximations or
truncation. Negative inputs are supplied by party 2 — **secure negative-label
generation is not implemented or validated**, so nothing here shows that
private negative generation is secure. Inference is a two-candidate toy, not the
MNIST 10-label all-candidate procedure.

## 9. Blockers / not done

No blocker for the tiny stage. Not done: full-size Secure FF on the comparison
model; secure negative generation; MNIST-scale numerics (exp/log range, small
activations, `1/sqrt` resolution, `sfix` overflow of `g` for 128-unit layers);
memory measurement; any Secure BP vs FF comparison (explicitly out of scope).

## 10. Next steps toward full Secure FF

1. Re-use the stacked `direct_mul` pattern for `784 -> 128 -> 128`; check the
   range of `g` against `exp2_fx` (|u| < ~11 yields non-zero `e^-|u|`) and
   `sfix` capacity (2^15) at width 128.
2. Decide the small-activation policy for normalisation (e.g. a scaled `g`) and test it.
3. Implement and separately validate the project's uniform incorrect-label
   negative generation with secret labels (party-owned labels, oblivious
   `(y + r) mod 10`) before claiming private negatives.
4. Implement the 10-candidate all-layer inference; compare to
   the plaintext FF on a bounded subset (BP-COMP-001 style) before any profiling.
5. Keep Stage D profiling and Stage E (MPC-aware modification) for after a
   full Secure FF run exists.

## 11. Reproduction

```
export MP_SPDZ_ROOT=~/MP-SPDZ
python3 scripts/ff_tiny_experiment.py --run-id <new-unique-id>
python3 scripts/verify/verify_ff_tiny.py --train-log <run>/runs/train_diag/run_stdout.log \
    --components-log <run>/runs/components/run_stdout.log --prod-log <run>/runs/train_prod/run_stdout.log
```

Source identity: the working tree was not committed (no commit was requested);
`manifest.json` records HEAD `ef00de1`, branch `feature/secure-ff-tiny`, the dirty
file list and SHA-256 of every source, test and config file.

## 12. Erratum (added during pre-scaling validation; Tiny v1 evidence unchanged)

* The `sfix(16,31)` magnitude limit is **2^14 = 16384** (`k - f - 1 = 14` integer bits), not 2^15 as
  written in sections 6.2 (T15 "|v| ≪ 2^15") and 10 and as used in the stability gate of
  `verify_ff_tiny.py` (a loose bound; no Tiny v1 value was anywhere near either limit).
* The small-activation normalisation limitation of section 6.3 is characterised precisely and
  fixed for the next stage in [secure_ff_prescaling.md](secure_ff_prescaling.md); the Tiny v1
  program `ff_tiny.mpc` is intentionally left as validated (its SHA-256 is unchanged).
