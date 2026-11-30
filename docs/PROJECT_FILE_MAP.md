# Project File Map

Navigation guide for the *Biologically Plausible Secure Multi-Party Computation for Efficient Privacy-Preserving AI Training I* thesis repository (`~/graduation-mpc-ff`, branch `feature/secure-ff-tiny`, HEAD `ef00de1`). Written by static inspection only: no MPC, compilation, emulation, training or test was run to produce it, and no existing file was changed.

Companion files: [`reports/project_file_inventory.csv`](reports/project_file_inventory.csv) (one row per file), [`reports/script_execution_safety.md`](reports/script_execution_safety.md), [`reports/project_file_map_audit.md`](reports/project_file_map_audit.md).

## 1. Project overview

The project compares Backpropagation (BP) and Forward-Forward (FF) training of an MNIST classifier in plaintext and under 3-party MPC (MP-SPDZ v0.4.4, commit `113c4e47...`, Rep3 Ring, semi-honest honest-majority, 64-bit ring, `sfix(16,31)`). The repository therefore has **four tracks**: Plain BP, Plain FF, Secure BP, Secure FF. Per `README.md` and [`reports/secure_ff_implementation_readiness.md`](reports/secure_ff_implementation_readiness.md):

| Layer of evidence | Status (as documented; consistent with files present) |
|---|---|
| Plain BP / Plain FF baselines | Implemented (`src/baselines/`), results in `results/baselines/`, `results/benchmarks/plaintext/` |
| Secure BP (`SECURE-BP-MATCHED-v1`, matrix variant) | Executed in MPC (2026-11-15, outside the repo in `~/secure-bp-runs/`); evidence copy in `docs/experimental-results/secure-bp-full-run/` |
| Secure FF stages Tiny / Pre-Scaling / Train-Smoke | Implemented, unit-tested, executed in MPC as diagnostics (evidence under `results/mpc/ff/{tiny,pre_scaling,training_smoke}/`) |
| Secure FF `SECURE-FF-MATCHED-v1` | Implemented; seed-42 input bundle verified; **mini rehearsal and full seed-42 run executed in MPC manually by the owner on 2026-11-22**; post-run verification after the H13 correction. **One run, one seed.** |
| Seeds 43-46, repeated timing, statistics, Secure-FF-vs-Secure-BP interpretation, Stage D profiling, literature research | **Not done** (postponed to the research/experiment phase) |

Existing measured values live in the files named above; this map does not restate or reinterpret them.

## 2. Repository status snapshot (at inspection time)

| Item | Value |
|---|---|
| Branch / base commit | `feature/secure-ff-tiny` / `ef00de1`; nothing committed or pushed |
| Project-owned files inventoried | 2844 (tracked 146, modified 5, untracked 2692, ignored 1) |
| Modified tracked files | `README.md`, `docs/decisions.md`, `docs/design.md`, `docs/reports/progress.md`, `mpc/README.md` |
| Untracked but important | **All** Secure FF code, configs, tests and reports, and **2626 files of `results/` evidence** (e.g. all of `results/mpc/ff/`). Untracked does **not** mean disposable: it means not yet committed. |
| Excluded from inventory | `.git/`, `.venv/` (25565 files, Python 3.14 virtualenv), `__pycache__/` (58 files) |

## 3. High-level directory tree

```text
graduation-mpc-ff/
├── README.md                  root overview + four-track status        (modified)
├── requirements.txt           torch/torchvision CPU, matplotlib
├── .gitignore  .vscode/       repo/editor config (.vscode is ignored)
├── .venv/                     Python 3.14 virtualenv         [EXCLUDED, external-like]
├── configs/                   10 YAML experiment/profile configs
├── src/baselines/             bp.py, ff.py  - plaintext baselines
├── mpc/
│   ├── README.md              MPC program/run guide                    (modified)
│   └── programs/
│       ├── bp/                12 Secure-BP sources + template
│       └── ff/                4 Secure-FF programs  (untracked)
├── scripts/                   preparation, runners, drivers, builders
│   ├── reference/             independent plaintext references
│   └── verify/                verifiers, matrix audit tools
├── tests/                     26 unittest modules
├── docs/
│   ├── design.md decisions.md proposal.pdf secure_ff_tiny_design.md
│   ├── PROJECT_FILE_MAP.md    (this file)
│   ├── reports/               stage reports, audits, readiness, safety, inventory
│   └── experimental-results/secure-bp-full-run/   copied Secure BP evidence
└── results/
    ├── archive/               Stage A historical CSVs + evidence logs
    ├── baselines/             canonical plaintext CSVs
    ├── benchmarks/plaintext/  benchmark CSV/JSON/figures
    └── mpc/
        ├── bp/                Secure BP evidence (tracked)
        └── ff/                Secure FF evidence: tiny, pre_scaling, training_smoke, matched (untracked)
```

## 4. Major directories

| Directory | Role | Files | Edit normally? |
|---|---|---|---|
| `configs/` | Parameter/profile definitions; experiment IDs, MP-SPDZ pin | 10 | Rarely; some are hashed into evidence |
| `src/baselines/` | Plaintext BP/FF training code (also imported as libraries by many scripts) | 2 | Yes, with care: scripts/tests import them |
| `mpc/programs/bp/` | Secure BP MP-SPDZ sources and template | 12 | Rarely; sources were executed/hashed |
| `mpc/programs/ff/` | Secure FF sources; `ff_matched.mpc` is the benchmark program | 4 | Rarely; hashed in evidence |
| `scripts/` | Preparation, run wrappers, drivers, builders | 54 | Yes (day-to-day work) |
| `scripts/reference/` | Independent plaintext references used to verify MPC | 7 | With care |
| `scripts/verify/` | Verifiers (inputs and post-run) and BP matrix audit tools | 15 | With care |
| `tests/` | `unittest` modules | 26 | Yes |
| `docs/` | Documentation and reports | 38 | Yes (reports are append/update) |
| `results/` | **Evidence** | 2695 | **No - preserve** |

## 5. File-level catalogue

Columns: Path, Purpose, Area, Importance, Git status, Safety class, Notes. Inputs/outputs/arguments of the main scripts are in §5.6; relationships in §6; the full per-file table (with `references`/`referenced_by` lists, size, sensitivity) is in `reports/project_file_inventory.csv`.

### 5.1 Root and configuration

| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`README.md`](../README.md) | Root project overview, four-track status table (Plain/Secure x BP/FF), measured seed-42 values, pointers to evidence. | docs | critical | modified | SAFE_READ_ONLY | Modified (uncommitted) this stage; see docs/reports/readme_audit.md. |
| [`.gitignore`](../.gitignore) | Git ignore rules (venvs, caches, datasets, checkpoints, .env, .vscode, *.tmp). | repo | supporting | tracked | SAFE_READ_ONLY | Does not ignore results/; evidence is deliberately versionable. |
| [`requirements.txt`](../requirements.txt) | Plain-Python deps for baselines (torch/torchvision CPU wheels, matplotlib). | repo | supporting | tracked | SAFE_READ_ONLY | Pins torch==2.14.1+cpu; MP-SPDZ itself is external. |
| [`.vscode/settings.json`](../.vscode/settings.json) | VS Code workspace settings (hide .venv/__pycache__, terminal auto-approve rule). | editor | low | ignored | SAFE_READ_ONLY | Git-ignored; editor-local. Contains an auto-approve command rule - review if shared. |

Configs: **real benchmark configs** = `ff_secure_matched.yaml`, `bp_matched.yaml`; **reference/documentation configs** = `bp.yaml`, `ff.yaml` (the baseline scripts use module constants); **experimental/diagnostic profiles** = `ff_tiny.yaml`, `ff_prescale.yaml`, `ff_train_smoke.yaml`, `bp_mpc.yaml`, `bp_comparison.yaml`; **global** = `mpc.yaml`. Which program/script reads each is in the `referenced_by` column of the CSV (e.g. `ff_secure_matched.yaml` ← `scripts/prepare_secure_ff_matched.py`; `ff_tiny/prescale/train_smoke.yaml` ← their `ff_*_experiment.py` drivers; `bp_comparison.yaml`/`bp_mpc.yaml` ← `scripts/prepare_mpc_data.py`).

| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`configs/bp.yaml`](../configs/bp.yaml) | Reference config for the plaintext BP baseline (MNIST 5000/1000/1000, 784-128-128-10, ReLU, SGD). | BP-plain | supporting | tracked | SAFE_READ_ONLY | Documentation/reference config; scripts mostly use module constants (see header comments). |
| [`configs/bp_comparison.yaml`](../configs/bp_comparison.yaml) | BP-COMP-001 comparison experiment settings (bounded secure BP vs reference). | BP-secure | supporting | tracked | SAFE_READ_ONLY |  |
| [`configs/bp_matched.yaml`](../configs/bp_matched.yaml) | SECURE-BP-MATCHED-v1 settings (full 784-128-128-10 secure BP, Rep3 Ring 64-bit, sfix). | BP-secure | supporting | tracked | SAFE_READ_ONLY |  |
| [`configs/bp_mpc.yaml`](../configs/bp_mpc.yaml) | Bounded secure BP (784-8-10) MPC profile; command flags -M -E ring. | BP-secure | supporting | tracked | SAFE_READ_ONLY |  |
| [`configs/ff.yaml`](../configs/ff.yaml) | Reference config for the plaintext FF baseline (784-128x4, hidden layers, thresholds). | FF-plain | supporting | tracked | SAFE_READ_ONLY | Documentation/reference config; scripts mostly use module constants (see header comments). |
| [`configs/ff_prescale.yaml`](../configs/ff_prescale.yaml) | SECURE-FF-PRESCALE-v1 pre-scaling validation profile (normalisation, negatives, inference components). | FF-secure | supporting | untracked | SAFE_READ_ONLY | Experimental/diagnostic profile; does not complete Stage C. |
| [`configs/ff_secure_matched.yaml`](../configs/ff_secure_matched.yaml) | SECURE-FF-MATCHED-v1 benchmark configuration (full-size Secure FF, 784-128-128). Hashed into the input bundle metadata. | FF-secure | critical | untracked | SAFE_READ_ONLY | Real benchmark configuration; status text says full run performed manually by owner. |
| [`configs/ff_tiny.yaml`](../configs/ff_tiny.yaml) | SECURE-FF-TINY-v1 synthetic correctness fixture (diagnostic profile, NOT an MNIST benchmark). | FF-secure | supporting | untracked | SAFE_READ_ONLY | tests/test_ff_tiny_reference.py asserts it agrees with scripts/reference/ff_tiny_reference.py. |
| [`configs/ff_train_smoke.yaml`](../configs/ff_train_smoke.yaml) | SECURE-FF-TRAIN-SMOKE-v1 one-batch layer-wise update gate profile. | FF-secure | supporting | untracked | SAFE_READ_ONLY | Experimental/diagnostic profile; does not complete Stage C. |
| [`configs/mpc.yaml`](../configs/mpc.yaml) | Global MPC settings: MP-SPDZ v0.4.4 pinned commit 113c4e4..., Rep3 Ring, 3 parties, semi-honest, sfix arithmetic. | MPC | supporting | tracked | SAFE_READ_ONLY |  |

### 5.2 Core implementation

**Algorithms** (actually implement training): `src/baselines/bp.py`, `src/baselines/ff.py`, `mpc/programs/bp/bp_matched_matrix.mpc`, `mpc/programs/ff/ff_matched.mpc`. **Template/variants:** `bp_secure_template.mpc.in` → rendered variants. **Earlier-stage/diagnostic programs:** the rest. Helper libraries: `scripts/secure_bp_input.py`, `scripts/reference/*`.

| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`src/baselines/bp.py`](../src/baselines/bp.py) | Plaintext MNIST BP baseline (784-128-128-10); writes canonical results/baselines/bp.csv. | BP-plain | critical | tracked | EXPERIMENT_OR_TRAINING | Running it trains and rewrites tracked results; helpers imported by many scripts. |
| [`src/baselines/ff.py`](../src/baselines/ff.py) | Plaintext greedy Forward-Forward MNIST baseline; writes results/baselines/ff.csv (archive copy in results/archive). | FF-plain | critical | tracked | EXPERIMENT_OR_TRAINING | Imported by benchmark.py, FF scripts (as FF) and references; do not run casually. |


| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`mpc/programs/bp/bp_matched.mpc`](../mpc/programs/bp/bp_matched.mpc) | SECURE-BP-MATCHED-v1 scalar full-architecture secure BP (rendered from bp_secure_template.mpc.in). | BP-secure | critical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_matched_diagnostic.mpc`](../mpc/programs/bp/bp_matched_diagnostic.mpc) | Small full-architecture smoke-test profile of the shared template. | BP-secure | supporting | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_matched_matrix.mpc`](../mpc/programs/bp/bp_matched_matrix.mpc) | Batched-matrix SECURE-BP-MATCHED-v1 implementation (the variant executed for the Secure BP full run per docs). | BP-secure | critical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_matched_matrix_smoke.mpc`](../mpc/programs/bp/bp_matched_matrix_smoke.mpc) | Generated reduced smoke profile of bp_matched_matrix.mpc (do-not-edit; produced by scripts/generate_matrix_bp_smoke.py). | BP-secure | supporting | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_matrix_numerical_audit.mpc`](../mpc/programs/bp/bp_matrix_numerical_audit.mpc) | Isolated matrix-prototype numerical audit program. | BP-secure | historical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_matrix_prototype.mpc`](../mpc/programs/bp/bp_matrix_prototype.mpc) | Isolated batched-matrix BP prototype. | BP-secure | historical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_secure_template.mpc.in`](../mpc/programs/bp/bp_secure_template.mpc.in) | Shared compile-time-configurable template rendered by scripts/generate_secure_bp_program.py. | BP-secure | critical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_tiny.mpc`](../mpc/programs/bp/bp_tiny.mpc) | Tiny secret fixed-point BP prototype (Stage B). | BP-secure | historical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_train.mpc`](../mpc/programs/bp/bp_train.mpc) | Bounded secure 784-8-10 BP training (BP-COMP-001). | BP-secure | reference | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/bp_train_refactored.mpc`](../mpc/programs/bp/bp_train_refactored.mpc) | Template-rendered refactored bounded BP (same body as bp_matched.mpc per first 6 lines; identity not byte-verified). | BP-secure | reference | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/relu_edge.mpc`](../mpc/programs/bp/relu_edge.mpc) | Tiny inactive-ReLU branch BP test. | BP-secure | historical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/bp/relu_strict_edge.mpc`](../mpc/programs/bp/relu_strict_edge.mpc) | Strict ReLU derivative boundary diagnostic. | BP-secure | historical | tracked | SAFE_READ_ONLY | Source only; compile/run happens in MP-SPDZ (external). |
| [`mpc/programs/ff/ff_matched.mpc`](../mpc/programs/ff/ff_matched.mpc) | SECURE-FF-MATCHED-v1 full-size Secure FF training+evaluation (784-128-128, theta=2.0, 5 epochs/layer) with `mini` rehearsal profile. | FF-secure | critical | untracked | SAFE_READ_ONLY | The principal Secure FF implementation. |
| [`mpc/programs/ff/ff_prescale.mpc`](../mpc/programs/ff/ff_prescale.mpc) | SECURE-FF-PRESCALE-v1 components (norm, negative, infer, math, forward...). Source of verbatim-copied helpers used by ff_train_smoke.mpc. | FF-secure | reference | untracked | SAFE_READ_ONLY |  |
| [`mpc/programs/ff/ff_tiny.mpc`](../mpc/programs/ff/ff_tiny.mpc) | SECURE-FF-TINY-v1: tiny secure FF prototype (modes: components, train diag/prod). | FF-secure | reference | untracked | SAFE_READ_ONLY | Evidence for Tiny v1 must stay untouched (stated in header of later programs). |
| [`mpc/programs/ff/ff_train_smoke.mpc`](../mpc/programs/ff/ff_train_smoke.mpc) | SECURE-FF-TRAIN-SMOKE-v1 gate: sampler, embed, one-batch layer-wise training modes. | FF-secure | reference | untracked | SAFE_READ_ONLY | Helper bodies must stay identical to ff_prescale.mpc (asserted by tests/test_ff_train_smoke_program.py). |


| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`mpc/README.md`](../mpc/README.md) | Guide to MPC programs, run commands, interpreters (modified, uncommitted). | MPC | critical | modified | SAFE_READ_ONLY |  |

### 5.3 Scripts


| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`scripts/benchmark.py`](../scripts/benchmark.py) | Standardized plaintext BP/FF benchmark (seeds, repetitions); writes results/benchmarks/plaintext/*.csv/json. | plaintext | reference | tracked | EXPERIMENT_OR_TRAINING | Overwrites tracked benchmark CSVs if run to the default location (not verified beyond static read). Long-running training. |
| [`scripts/build_ff_comparison_manifest.py`](../scripts/build_ff_comparison_manifest.py) | Builds data_equivalence_manifest.json and comparison_manifest.json (read-only on inputs); reads Plain FF/BP datasets and ~/secure-bp-runs bundle. | FF-secure | critical | untracked | CREATES_OUTPUT | Needs torch + MNIST; reads external BP bundle. |
| [`scripts/build_secure_ff_comparison_table.py`](../scripts/build_secure_ff_comparison_table.py) | Builds Secure BP vs Secure FF comparison_table.md from measured JSON + docs/experimental-results/secure-bp-full-run/results.csv. Refuses overwrite. | FF-secure | critical | untracked | CREATES_OUTPUT | Safe way to rebuild a table into a NEW path. |
| [`scripts/ff_matched_emulation_check.py`](../scripts/ff_matched_emulation_check.py) | Plaintext emulation logic check of ff_matched.mpc `mini`: scratch-copies the program into MP-SPDZ, compiles (-R 64) and runs emulate.x. | FF-secure | supporting | untracked | COMPILES_PROGRAM | Compiles and runs the emulator (emulation, not MPC). Refuses reuse of out-dir. |
| [`scripts/ff_matched_reference_check.py`](../scripts/ff_matched_reference_check.py) | Runs Plain FF baseline and the independent reference for seeds/replicates; writes plain_ff_vs_reference_seed*.json and tolerance_bands_seed*.json (plaintext only). | FF-plain | critical | untracked | EXPERIMENT_OR_TRAINING | Heavy plaintext training; new out-dir only. |
| [`scripts/ff_prescale_audit.py`](../scripts/ff_prescale_audit.py) | Width-128 activation/goodness/range audit of the PLAINTEXT FF baseline (trains plaintext FF for seeds). | FF-plain | historical | untracked | EXPERIMENT_OR_TRAINING | New --output-dir only (exist_ok=False). Needs torch + MNIST. |
| [`scripts/ff_prescale_experiment.py`](../scripts/ff_prescale_experiment.py) | Driver for the complete PRESCALE experiment set + evidence manifest (refuses reuse of root). | FF-secure | historical | untracked | LAUNCHES_MPC | Calls run_ff_prescale.sh. |
| [`scripts/ff_prescale_negative_repeat.py`](../scripts/ff_prescale_negative_repeat.py) | Repeats the secure negative-label generator N times under real MPC; summarises offsets. | FF-secure | historical | untracked | LAUNCHES_MPC | Requires precompiled schedule. |
| [`scripts/ff_tiny_experiment.py`](../scripts/ff_tiny_experiment.py) | Driver for the complete Tiny experiment: runs tests, prepare, run_ff_tiny.sh, verify; writes manifest. | FF-secure | historical | untracked | LAUNCHES_MPC | Calls run_ff_tiny.sh -> MPC. |
| [`scripts/ff_train_smoke_calibrate.py`](../scripts/ff_train_smoke_calibrate.py) | Calibrates ulp tolerances of verify_ff_train_smoke.py from existing real-MPC run directories. | FF-secure | historical | untracked | CREATES_OUTPUT | Reads saved runs; no subprocess found. |
| [`scripts/ff_train_smoke_experiment.py`](../scripts/ff_train_smoke_experiment.py) | Driver for TRAIN-SMOKE experiment set (reps) + manifest. | FF-secure | historical | untracked | LAUNCHES_MPC | Calls run_ff_train_smoke.sh. |
| [`scripts/ff_train_smoke_fixtures.py`](../scripts/ff_train_smoke_fixtures.py) | Plaintext fixtures for TRAIN-SMOKE (torch + ~/datasets/MNIST). | FF-plain | historical | untracked | CREATES_OUTPUT | exist_ok=False output dir. |
| [`scripts/ff_train_smoke_noise_study.py`](../scripts/ff_train_smoke_noise_study.py) | PLAINTEXT emulation of fixed-point update resolution (not an MPC measurement). | FF-plain | historical | untracked | EXPERIMENT_OR_TRAINING | Trains plaintext models; writes --output. |
| [`scripts/ff_train_smoke_sampler_repeat.py`](../scripts/ff_train_smoke_sampler_repeat.py) | Repeats `ff_train_smoke.mpc sampler dist 9000` N runs under real MPC; summarises. | FF-secure | historical | untracked | LAUNCHES_MPC | Requires precompiled schedule. |
| [`scripts/generate_matrix_bp_smoke.py`](../scripts/generate_matrix_bp_smoke.py) | Derives bp_matched_matrix_smoke.mpc from bp_matched_matrix.mpc. | BP-secure | supporting | tracked | MODIFIES_EXISTING_DATA | Default behaviour rewrites a tracked source file (static inference). |
| [`scripts/generate_secure_bp_program.py`](../scripts/generate_secure_bp_program.py) | Renders bp_secure_template.mpc.in for a profile into --output. | BP-secure | critical | tracked | MODIFIES_EXISTING_DATA | Can overwrite a tracked .mpc source if --output points at it. |
| [`scripts/prepare_ff_prescale.py`](../scripts/prepare_ff_prescale.py) | Isolated PRESCALE input bundles by mode (refuses overwrite). | FF-secure | reference | untracked | CREATES_OUTPUT | Reads audit model/images under results/. |
| [`scripts/prepare_ff_tiny.py`](../scripts/prepare_ff_tiny.py) | Isolated Tiny inputs (refuses overwrite). | FF-secure | reference | untracked | CREATES_OUTPUT |  |
| [`scripts/prepare_ff_train_smoke.py`](../scripts/prepare_ff_train_smoke.py) | Isolated TRAIN-SMOKE input bundles by scenario (refuses overwrite). | FF-secure | reference | untracked | CREATES_OUTPUT | Reads fixtures under results/. |
| [`scripts/prepare_mpc_data.py`](../scripts/prepare_mpc_data.py) | Deterministic stratified MNIST input bundle for BP-COMP-001 (Input-P*-0, metadata.json, initial_parameters.json). | BP-secure | reference | tracked | MODIFIES_EXISTING_DATA | mkdir exist_ok and open('w') with no overwrite guard: pointing --output-dir at an existing bundle overwrites it. |
| [`scripts/prepare_secure_bp_diagnostic.py`](../scripts/prepare_secure_bp_diagnostic.py) | Small full-architecture diagnostic input set. | BP-secure | supporting | tracked | MODIFIES_EXISTING_DATA | No non-empty-dir guard. |
| [`scripts/prepare_secure_bp_matched.py`](../scripts/prepare_secure_bp_matched.py) | Immutable input bundle for SECURE-BP-MATCHED-v1 (refuses non-empty output dir). | BP-secure | critical | tracked | CREATES_OUTPUT | Calls git (read-only) to record source commit/dirty flag. |
| [`scripts/prepare_secure_bp_matrix_prototype.py`](../scripts/prepare_secure_bp_matrix_prototype.py) | Isolated inputs for the batched-matrix prototype. | BP-secure | historical | tracked | MODIFIES_EXISTING_DATA | No non-empty-dir guard. |
| [`scripts/prepare_secure_bp_matrix_smoke.py`](../scripts/prepare_secure_bp_matrix_smoke.py) | Inputs + Python reference numbers for reduced matrix smoke profile (refuses non-empty dir). | BP-secure | supporting | tracked | CREATES_OUTPUT |  |
| [`scripts/prepare_secure_ff_matched.py`](../scripts/prepare_secure_ff_matched.py) | Immutable SECURE-FF-MATCHED-v1 input bundle (Input-P*-0, metadata.json, parameters.json, data_order.json, ownership_plan.csv). Does not run MPC; refuses non-empty dir. | FF-secure | critical | untracked | CREATES_OUTPUT | Needs torch + ~/datasets/MNIST (download=False); reads git state. |
| [`scripts/protected_inputs_manifest.py`](../scripts/protected_inputs_manifest.py) | os.stat-only snapshot (existence/size/mtime) of Player-Data/Input-P{0,1,2}-0 to JSON (H13 check). | MPC | supporting | untracked | CREATES_OUTPUT | Never reads file contents. |
| [`scripts/reference/__init__.py`](../scripts/reference/__init__.py) | Package marker with one-line docstring. | reference | low | tracked | SAFE_READ_ONLY |  |
| [`scripts/reference/bp_matched_diagnostic_reference.py`](../scripts/reference/bp_matched_diagnostic_reference.py) | Independent FP64 reference for the full-architecture smoke test (writes --output). | reference | supporting | tracked | CREATES_OUTPUT | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/reference/bp_training_reference.py`](../scripts/reference/bp_training_reference.py) | FP64 reference and shared data policy for BP-COMP-001. | reference | supporting | tracked | SAFE_READ_ONLY | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/reference/ff_matched_reference.py`](../scripts/reference/ff_matched_reference.py) | Independent SECURE-FF-MATCHED-v1 reference/emulator (Benchmark-v1 Plain FF procedure); imported by prepare/verify/manifest/tests. | reference | critical | untracked | SAFE_READ_ONLY | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/reference/ff_prescale_reference.py`](../scripts/reference/ff_prescale_reference.py) | Independent PRESCALE references (normalisation, negatives, inference). | reference | supporting | untracked | SAFE_READ_ONLY | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/reference/ff_tiny_reference.py`](../scripts/reference/ff_tiny_reference.py) | Independent Tiny plaintext reference (has a __main__). | reference | supporting | untracked | SAFE_READ_ONLY | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/reference/ff_train_smoke_reference.py`](../scripts/reference/ff_train_smoke_reference.py) | Independent TRAIN-SMOKE references (sampler, embedding, one training step). | reference | supporting | untracked | SAFE_READ_ONLY | Library module; importing is read-only; functions read MNIST/fixtures when called. |
| [`scripts/run_ff_prescale.sh`](../scripts/run_ff_prescale.sh) | Compile + run one ff_prescale mode; records compile time, RSS; refuses existing out-dir. | FF-secure | reference | untracked | LAUNCHES_MPC | COMPILES_PROGRAM + LAUNCHES_MPC. |
| [`scripts/run_ff_tiny.sh`](../scripts/run_ff_tiny.sh) | Compile + run ff_tiny under Rep3 Ring using -IF isolated inputs; refuses existing out-dir. | FF-secure | reference | untracked | LAUNCHES_MPC | COMPILES_PROGRAM + LAUNCHES_MPC; writes into MP-SPDZ Programs/ and logs/. |
| [`scripts/run_ff_train_smoke.sh`](../scripts/run_ff_train_smoke.sh) | Compile + run one ff_train_smoke mode. | FF-secure | reference | untracked | LAUNCHES_MPC | COMPILES_PROGRAM + LAUNCHES_MPC. |
| [`scripts/run_mpc.sh`](../scripts/run_mpc.sh) | Legacy BP wrapper: copies a BP .mpc into MP-SPDZ Programs/Source and runs Scripts/compile-run.py -M -E ring; tee-writes results/mpc/bp/<prog>.log. | BP-secure | reference | tracked | LAUNCHES_MPC | COMPILES_PROGRAM + LAUNCHES_MPC; uses Player-Data inputs; default log path can overwrite tracked evidence logs. |
| [`scripts/run_secure_ff_matched.sh`](../scripts/run_secure_ff_matched.sh) | Runner with subcommands: preflight (checks only), compile (compile only), run (3 MPC parties; refuses unless SECURE_FF_CONFIRM_RUN=yes). | FF-secure | critical | untracked | LAUNCHES_MPC | Only `run` launches MPC; `compile` COMPILES_PROGRAM; `preflight` reads/stat only. Guarded against reuse of out-dir; Player-Data not written. |
| [`scripts/secure_bp_input.py`](../scripts/secure_bp_input.py) | Shared input-stream primitives (14 lines) for secure BP/FF input generators. | utility | supporting | tracked | SAFE_READ_ONLY | Imported by most prepare_* scripts. |
| [`scripts/verify/compare_matrix_numerical_audit.py`](../scripts/verify/compare_matrix_numerical_audit.py) | Compares audit log vs FP64 reference; defaults read /tmp paths. | BP-secure | historical | tracked | CREATES_OUTPUT | --output optionally writes. |
| [`scripts/verify/matrix_bp_reference.py`](../scripts/verify/matrix_bp_reference.py) | Offline Python reference for bp_matched_matrix.mpc (library). | BP-secure | supporting | tracked | SAFE_READ_ONLY |  |
| [`scripts/verify/run_matrix_numerical_audit.py`](../scripts/verify/run_matrix_numerical_audit.py) | Executes the isolated matrix numerical audit by invoking scripts/run_mpc.sh. | BP-secure | historical | tracked | LAUNCHES_MPC | COMPILES_PROGRAM + LAUNCHES_MPC via run_mpc.sh. |
| [`scripts/verify/run_matrix_reference.py`](../scripts/verify/run_matrix_reference.py) | Compares matrix-program float64/fixed-point reference; writes --output. | BP-secure | historical | tracked | CREATES_OUTPUT |  |
| [`scripts/verify/verify_bp.py`](../scripts/verify/verify_bp.py) | Plaintext reference and MPC-output checker for tiny BP. | BP-secure | historical | tracked | SAFE_READ_ONLY | Not deeply traced. |
| [`scripts/verify/verify_bp_training.py`](../scripts/verify/verify_bp_training.py) | Checks aggregate-only diagnostics of bounded secure BP. | BP-secure | historical | tracked | SAFE_READ_ONLY |  |
| [`scripts/verify/verify_ff_prescale.py`](../scripts/verify/verify_ff_prescale.py) | Verifies PRESCALE logs against references. | FF-secure | historical | untracked | SAFE_READ_ONLY | --json-out optionally writes a file. |
| [`scripts/verify/verify_ff_tiny.py`](../scripts/verify/verify_ff_tiny.py) | Verifies Tiny logs against the independent reference. | FF-secure | historical | untracked | SAFE_READ_ONLY | --json-out optionally writes a file. |
| [`scripts/verify/verify_ff_train_smoke.py`](../scripts/verify/verify_ff_train_smoke.py) | Verifies TRAIN-SMOKE logs against references. | FF-secure | historical | untracked | SAFE_READ_ONLY | --json-out optionally writes a file. |
| [`scripts/verify/verify_matrix_smoke_inputs.py`](../scripts/verify/verify_matrix_smoke_inputs.py) | Read-only verification of matrix smoke inputs. | BP-secure | historical | tracked | SAFE_READ_ONLY | --output optionally writes. |
| [`scripts/verify/verify_relu.py`](../scripts/verify/verify_relu.py) | Verifier for inactive-ReLU tiny BP test. | BP-secure | historical | tracked | SAFE_READ_ONLY |  |
| [`scripts/verify/verify_relu_strict.py`](../scripts/verify/verify_relu_strict.py) | Verifier for strict ReLU boundary diagnostic. | BP-secure | historical | tracked | SAFE_READ_ONLY |  |
| [`scripts/verify/verify_secure_bp_inputs.py`](../scripts/verify/verify_secure_bp_inputs.py) | Read-only verification of SECURE-BP-MATCHED-v1 input bundle. | BP-secure | supporting | tracked | SAFE_READ_ONLY | --write-summary writes into the bundle. |
| [`scripts/verify/verify_secure_ff_matched.py`](../scripts/verify/verify_secure_ff_matched.py) | Post-run verifier of a SECURE-FF-MATCHED-v1 run dir (hard + pre-registered band checks); derives secure_ff_measured.json. | FF-secure | critical | untracked | MODIFIES_EXISTING_DATA | DEFAULT out-dir = run-dir: overwrites verification.txt/json and secure_ff_measured.json in an existing run. Always pass --out-dir <new dir> when inspecting saved evidence. |
| [`scripts/verify/verify_secure_ff_matched_inputs.py`](../scripts/verify/verify_secure_ff_matched_inputs.py) | Read-only verification of an FF input bundle (15 checks). | FF-secure | critical | untracked | SAFE_READ_ONLY | --write-summary writes verification_summary.json into the bundle (then CREATES_OUTPUT). |

### 5.4 Tests


| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`tests/test_benchmark.py`](../tests/test_benchmark.py) | benchmark.py delegation, FF inference profile, targets, CSV export (isolated). | plaintext | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_bp.py`](../tests/test_bp.py) | verify_bp checker on synthetic MPC output. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_bp_comparison.py`](../tests/test_bp_comparison.py) | bp_training_reference: ordering, ownership/class balance, split sizes, initialization. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_bp_diagnostic.py`](../tests/test_bp_diagnostic.py) | Full-architecture smoke profile and distinct diagnostic source. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_bp_matched.py`](../tests/test_bp_matched.py) | Matched BP architecture, init reproducibility, softmax CE reference, strict ReLU. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_bp_training.py`](../tests/test_bp_training.py) | Aggregate-only parser rejects per-example output. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_matched_inputs.py`](../tests/test_ff_matched_inputs.py) | prepare_secure_ff_matched + verify_secure_ff_matched_inputs (temp bundles; reads seed42 bundle). | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_matched_program.py`](../tests/test_ff_matched_program.py) | ff_matched static/safety checks, bash -n of runner; compile test only if MP_SPDZ_ROOT set; emulation only if FF_MATCHED_EMULATION=1. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | With MP_SPDZ_ROOT set it COMPILES (copies source into MP-SPDZ Programs/Source and runs compile.py) -> becomes COMPILES_PROGRAM. MP_SPDZ_ROOT is currently unset in the inspected shell. |
| [`tests/test_ff_matched_reference.py`](../tests/test_ff_matched_reference.py) | ff_matched_reference (needs numpy+torch+local MNIST). | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_matched_verification.py`](../tests/test_ff_matched_verification.py) | verify_secure_ff_matched on synthetic run dirs; also reads saved seed-42 measured JSON and bands. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_persistence.py`](../tests/test_ff_persistence.py) | Baseline CSV output-path/persistence logic of src/baselines (temp files). | FF-plain | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_prescale_program.py`](../tests/test_ff_prescale_program.py) | PRESCALE static, input-generation, optional compile tests. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | With MP_SPDZ_ROOT set it COMPILES (copies source into MP-SPDZ Programs/Source and runs compile.py) -> becomes COMPILES_PROGRAM. MP_SPDZ_ROOT is currently unset in the inspected shell. |
| [`tests/test_ff_prescale_ranges.py`](../tests/test_ff_prescale_ranges.py) | Width-128 range assertions from saved audit_summary.json. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_prescale_reference.py`](../tests/test_ff_prescale_reference.py) | PRESCALE references (normalisation, negatives, inference); reads saved audit fixtures. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_prescale_verification.py`](../tests/test_ff_prescale_verification.py) | verify_ff_prescale on synthetic run dirs. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_tiny_program.py`](../tests/test_ff_tiny_program.py) | Tiny: static, input-generation (subprocess prepare), optional compile test when MP_SPDZ_ROOT set. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | With MP_SPDZ_ROOT set it COMPILES (copies source into MP-SPDZ Programs/Source and runs compile.py) -> becomes COMPILES_PROGRAM. MP_SPDZ_ROOT is currently unset in the inspected shell. |
| [`tests/test_ff_tiny_reference.py`](../tests/test_ff_tiny_reference.py) | Tiny independent reference; config agreement. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_tiny_verification.py`](../tests/test_ff_tiny_verification.py) | verify_ff_tiny on synthetic MPC-style logs. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_train_smoke_program.py`](../tests/test_ff_train_smoke_program.py) | TRAIN-SMOKE static, input-generation, optional compile tests; helper bodies identical to ff_prescale.mpc. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | With MP_SPDZ_ROOT set it COMPILES (copies source into MP-SPDZ Programs/Source and runs compile.py) -> becomes COMPILES_PROGRAM. MP_SPDZ_ROOT is currently unset in the inspected shell. |
| [`tests/test_ff_train_smoke_reference.py`](../tests/test_ff_train_smoke_reference.py) | TRAIN-SMOKE references; reads saved fixtures. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_ff_train_smoke_verification.py`](../tests/test_ff_train_smoke_verification.py) | verify_ff_train_smoke on synthetic logs. | FF-secure | supporting | untracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_secure_bp_matched_inputs.py`](../tests/test_secure_bp_matched_inputs.py) | Reproducibility of SECURE-BP-MATCHED-v1 input generation. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_secure_bp_matrix_layout.py`](../tests/test_secure_bp_matrix_layout.py) | Weight transpose/layout for matrix implementation. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_secure_bp_matrix_matched.py`](../tests/test_secure_bp_matrix_matched.py) | Offline tests of batched-matrix matched implementation (no MPC). | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_secure_bp_matrix_prototype.py`](../tests/test_secure_bp_matrix_prototype.py) | Batched vs scalar forward, gradient reduction, batch averaging, stable CE. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |
| [`tests/test_secure_bp_program.py`](../tests/test_secure_bp_program.py) | Template rendering: profiles, shared operations, runtime loops. | BP-secure | supporting | tracked | SAFE_TEST_ONLY | Reads saved results as fixtures where noted; writes only temp dirs (static read). |

### 5.5 Documentation


| Path | Purpose | Area | Importance | Git | Safety | Notes |
|---|---|---|---|---|---|---|
| [`docs/PROJECT_FILE_MAP.md`](../docs/PROJECT_FILE_MAP.md) | Main navigation guide: structure, catalogue, dependencies, safety matrix, protected files. | docs | critical | untracked | SAFE_READ_ONLY | Generated by the Project File Map task (untracked). |
| [`docs/decisions.md`](../docs/decisions.md) | Research decisions log (modified, uncommitted). | docs | critical | modified | SAFE_READ_ONLY |  |
| [`docs/design.md`](../docs/design.md) | Technical design document (modified, uncommitted). | docs | critical | modified | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/OPEN_ISSUES.md`](../docs/experimental-results/secure-bp-full-run/OPEN_ISSUES.md) | Open issues of the Secure BP full run. | docs | supporting | tracked | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/README.md`](../docs/experimental-results/secure-bp-full-run/README.md) | Index for the copied Secure BP full-run evidence package. | docs | supporting | tracked | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md`](../docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md) | Secure BP matched matrix full-run report (the executed BP baseline). | docs | critical | tracked | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/THESIS_INSERTION.md`](../docs/experimental-results/secure-bp-full-run/THESIS_INSERTION.md) | Text prepared for insertion into the thesis for the Secure BP full run. | docs | supporting | tracked | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/integrity_manifest.txt`](../docs/experimental-results/secure-bp-full-run/integrity_manifest.txt) | Integrity (hash) manifest of the Secure BP full-run package. Text file; contents not described further. | docs | critical | tracked | SAFE_READ_ONLY |  |
| [`docs/experimental-results/secure-bp-full-run/results.csv`](../docs/experimental-results/secure-bp-full-run/results.csv) | Measured Secure BP full-run results; read by scripts/build_secure_ff_comparison_table.py as the Secure BP column. | docs | critical | tracked | SAFE_READ_ONLY |  |
| [`docs/proposal.pdf`](../docs/proposal.pdf) | Thesis proposal PDF (binary; contents not inspected). | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/benchmark.md`](../docs/reports/benchmark.md) | Standardized plaintext BP--FF benchmark report. | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/bp_comparison_readiness.md`](../docs/reports/bp_comparison_readiness.md) | BP comparison readiness (BP-COMP-001). | docs | historical | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/bp_mpc.md`](../docs/reports/bp_mpc.md) | Bounded secure BP report. | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/bp_mpc_post_execution_audit.md`](../docs/reports/bp_mpc_post_execution_audit.md) | Secure BP post-execution scientific audit (531 lines). | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/bp_validation.md`](../docs/reports/bp_validation.md) | Tiny secure BP prototype validation (Stage B). | docs | historical | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/feasibility.md`](../docs/reports/feasibility.md) | Stage A feasibility report (MP-SPDZ protocol selection). | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/feasibility_audit_2026-10-27.md`](../docs/reports/feasibility_audit_2026-10-27.md) | Stage A audit of 2026-10-27. | docs | historical | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/progress.md`](../docs/reports/progress.md) | Project progress log (modified, uncommitted). | docs | critical | modified | SAFE_READ_ONLY |  |
| [`docs/reports/project_file_inventory.csv`](../docs/reports/project_file_inventory.csv) | Machine-readable inventory of every project-owned file (this inventory). | docs | critical | untracked | SAFE_READ_ONLY | Generated by the Project File Map task (untracked). |
| [`docs/reports/project_file_map_audit.md`](../docs/reports/project_file_map_audit.md) | Counts, method and limitations of the inventory. | docs | critical | untracked | SAFE_READ_ONLY | Generated by the Project File Map task (untracked). |
| [`docs/reports/readme_audit.md`](../docs/reports/readme_audit.md) | Audit of project READMEs against final project state (2026-11-24). | docs | supporting | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/script_execution_safety.md`](../docs/reports/script_execution_safety.md) | Static-analysis safety classification of scripts and tests. | docs | critical | untracked | SAFE_READ_ONLY | Generated by the Project File Map task (untracked). |
| [`docs/reports/secure_bp_matched_matrix_v1.md`](../docs/reports/secure_bp_matched_matrix_v1.md) | SECURE-BP-MATCHED-v1 batched-matrix implementation pre-run report. | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_bp_matched_v1.md`](../docs/reports/secure_bp_matched_v1.md) | SECURE-BP-MATCHED-v1 report (scalar variant). | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_bp_matrix_numerical_audit.md`](../docs/reports/secure_bp_matrix_numerical_audit.md) | Secure BP matrix prototype numerical verification report. | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_bp_matrix_prototype.md`](../docs/reports/secure_bp_matrix_prototype.md) | Secure BP matrix prototype report. | docs | historical | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_bp_matrix_smoke_preflight_audit.md`](../docs/reports/secure_bp_matrix_smoke_preflight_audit.md) | Pre-smoke safety audit for SECURE-BP-MATCHED-MATRIX-v1. | docs | historical | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_bp_refactoring.md`](../docs/reports/secure_bp_refactoring.md) | Audit of the secure BP template refactoring. | docs | reference | tracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_comparison_plan.md`](../docs/reports/secure_ff_comparison_plan.md) | Fair-comparison plan and reporting rules for Secure FF vs Secure BP. | docs | critical | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_implementation_readiness.md`](../docs/reports/secure_ff_implementation_readiness.md) | Readiness report: what is implemented/verified/measured for Secure FF (2026-11-24). | docs | critical | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_manual_run.md`](../docs/reports/secure_ff_manual_run.md) | Owner manual-execution guide for SECURE-FF-MATCHED-v1 (commands to run MPC). | docs | critical | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_matched_design.md`](../docs/reports/secure_ff_matched_design.md) | SECURE-FF-MATCHED-v1 design and preparation evidence; item/path table of the FF toolchain. | docs | critical | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_prescaling.md`](../docs/reports/secure_ff_prescaling.md) | SECURE-FF-PRESCALE-v1 pre-scaling validation report. | docs | reference | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_tiny.md`](../docs/reports/secure_ff_tiny.md) | SECURE-FF-TINY-v1 report (synthetic prototype). | docs | reference | untracked | SAFE_READ_ONLY |  |
| [`docs/reports/secure_ff_train_smoke.md`](../docs/reports/secure_ff_train_smoke.md) | SECURE-FF-TRAIN-SMOKE-v1 training-integration gate report. | docs | reference | untracked | SAFE_READ_ONLY |  |
| [`docs/secure_ff_tiny_design.md`](../docs/secure_ff_tiny_design.md) | Implementation notes for Secure FF Tiny (SECURE-FF-TINY-v1). | docs | supporting | untracked | SAFE_READ_ONLY |  |

### 5.6 Inputs / outputs of the main scripts

| Script | Important arguments | Reads | Writes |
|---|---|---|---|
| `scripts/prepare_secure_ff_matched.py` | `--output-dir --seed --initialization-seed --profile {full,mini}` | reference module, torch, `~/datasets/MNIST`, git state, `configs/ff_secure_matched.yaml`, program | `Input-P{0,1,2}-0`, `metadata.json`, `parameters.json`, `data_order.json`, `ownership_plan.csv` |
| `scripts/verify/verify_secure_ff_matched_inputs.py` | `BUNDLE [--write-summary]` | bundle, reference module | (opt.) `verification_summary.json` inside the bundle |
| `scripts/run_secure_ff_matched.sh` | `preflight|compile|run <bundle|out-dir> [full|mini]`; env `MP_SPDZ_ROOT`, `SECURE_FF_CONFIRM_RUN=yes` | bundle, MP-SPDZ (pinned commit check), Player-Data (stat/ls only) | out-dir: `command.txt`, `compile_*`, `run_*`, `party{0,1,2}.log`, `rss_kb.txt`, `run_time.txt`, `player_data_manifest_{before,after}.txt`; also copies source into MP-SPDZ `Programs/Source` |
| `scripts/verify/verify_secure_ff_matched.py` | `--run-dir --bundle --bands --profile --out-dir` | run dir logs, bundle, bands JSON | `verification.txt/json`, `secure_ff_measured.json` in `--out-dir` (**defaults to the run dir**) |
| `scripts/build_secure_ff_comparison_table.py` | `--measured --out --bp-log --bp-report` | measured JSON, `docs/experimental-results/secure-bp-full-run/results.csv` | `comparison_table.md` (refuses overwrite) |
| `scripts/build_ff_comparison_manifest.py` | `--ff-bundle --bp-bundle --out-dir --measured-run` | FF bundle, `~/secure-bp-runs/...` BP bundle, MNIST | `data_equivalence_manifest.json`, `comparison_manifest.json` |
| `scripts/ff_matched_reference_check.py` | `--seeds --replicates --out-dir` | `src/baselines/ff.py`, reference, MNIST | `plain_ff_vs_reference_seed*.json`, `tolerance_bands_seed*.json` |
| `scripts/ff_matched_emulation_check.py` | `--bundle --out-dir --profile mini` | mini bundle, MP-SPDZ `emulate.x` | `emulation_summary.json`, emulator logs, scratch `emu_cwd/` |
| `scripts/protected_inputs_manifest.py` | `<Player-Data dir> <out.json>` | `os.stat` of `Input-P{0,1,2}-0` | JSON snapshot |
| `scripts/prepare_ff_tiny.py / prepare_ff_prescale.py / prepare_ff_train_smoke.py` | `--output-dir --mode ...` | their reference module, fixtures/audit under `results/` | isolated `Input-P*-0` bundles (refuse overwrite) |
| `scripts/run_ff_tiny.sh / run_ff_prescale.sh / run_ff_train_smoke.sh` | `<input-dir> <out-dir> <program-args>` | isolated bundle, MP-SPDZ | per-run dir with `command.txt`, compile/run logs, `party*.log`, timing |
| `scripts/ff_*_experiment.py (tiny, prescale, train_smoke)` | `--run-id --root --skip-tests --report-only ...` | all of the above + unit tests | evidence tree under `results/mpc/ff/<stage>/...` + `manifest.json` |
| `scripts/prepare_secure_bp_matched.py` | `--output-dir --seed --initialization-seed` | MNIST, `secure_bp_input.py`, git | BP input bundle (refuses non-empty dir) |
| `scripts/run_mpc.sh` | `<source.mpc basename> [log]` | `mpc/programs/bp/*`, MP-SPDZ, **Player-Data inputs** | `results/mpc/bp/<prog>.log` (default), compiled program in MP-SPDZ |
| `scripts/benchmark.py / src/baselines/{bp,ff}.py` | `--method --seeds --repetitions --quick` | MNIST | `results/benchmarks/plaintext/*`, `results/baselines/{bp,ff}.csv` |

### 5.7 Results and experimental evidence

`results/` holds 2695 files (2626 of them untracked FF evidence). They are **grouped** below; every individual path is in the CSV (`category` starts with `results/`).

| Location | What it is | Executed in MPC? | Kind |
|---|---|---|---|
| `results/archive/` | Stage A historical baseline CSVs and `evidence/` logs (MP-SPDZ primitives, quickstart, reference logs) | partly (Stage A logs) | historical |
| `results/baselines/{bp,ff}.csv` | Canonical plaintext baseline results | no (plaintext) | derived, critical |
| `results/benchmarks/plaintext/` | Plaintext benchmark CSVs, `metadata.json`, 4 figures | no | derived |
| `results/mpc/bp/*.log`, `matrix_*`, `training/`, `diagnostic_fullarch_seed42_20261113/` | Secure BP stage logs/diagnostics (Stage B-C) | yes (logs of actual runs) | raw evidence |
| `results/mpc/bp/comparison_baseline/BP-COMP-001*` | BP-COMP-001 bundle (Input-P*), `runtime.log`, references; `.zip` = archived copy | yes | critical evidence |
| `results/mpc/bp/matrix_matched_v1_preflight/` | Compile-only/preflight artefacts of matrix-matched BP | **no** (compile/preflight only) | preparation |
| `results/mpc/ff/tiny/SECURE-FF-TINY-v1/` | Tiny: `calibration/` (c*,p*,t*), `official_*`, `reverify_*`, `observations/` | yes (3-party) | diagnostic evidence |
| `results/mpc/ff/pre_scaling/SECURE-FF-PRESCALE-v1/` | `audit/` (plaintext), 10 `calibration/calib_*`, `official/`, `observations/` | yes, except `audit/` | diagnostic evidence |
| `results/mpc/ff/training_smoke/SECURE-FF-TRAIN-SMOKE-v1/` | `fixtures/` (plaintext), `noise_study/` (plaintext emulation), `calibration/`, `official/`, `observations/` | yes, except fixtures/noise_study | diagnostic evidence |
| `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42/` | **Prepared input bundle** (Input-P*, metadata, parameters, data order, ownership plan, verification summary) | n/a (input) | critical input |
| `.../seed42_run_20261122_212319/` (+`.console.log`) | **The full seed-42 MPC run** and its derived verification/measured/comparison files | **yes (owner, manual)** | critical evidence |
| `.../rehearsal_mini_seed42/`, `rehearsal_mini_run_20261122_212103/` | mini bundle and the mini rehearsal run | yes | rehearsal |
| `.../compile_only_full/`, `compile_only_mini_rehearsal/` | compile-only outputs | **no** | compile evidence |
| `.../emulation_mini_seed42/` | `emulate.x` plaintext emulation of the mini profile (+ symlink `emu_cwd/Programs` → external MP-SPDZ) | **no (emulator, not MPC)** | logic check |
| `.../reference/` | Plain-FF-vs-reference results and pre-registered tolerance bands, seeds 42-46 | no (plaintext) | reference |
| `.../comparison/`, `comparison_post_run/` | Data-equivalence / comparison manifests (pre-run and post-run) | no | derived |
| `.../audit_trail/2026-11-24_h13_and_selected_checkpoint_fix/` | `original/` (pre-correction verification files), `corrected/`, SHA-256 lists, `AUDIT.md` | no | audit trail |
| `.../SOURCE_AND_INPUT_SHA256.txt` | hashes of sources and inputs | no | integrity |

**A prepared bundle is not an executed experiment; an emulator result is not an MPC result; existence of a file does not make a number final.** Only `seed42_run_20261122_212319` and `rehearsal_mini_run_20261122_212103` are executed Secure FF matched runs, and both are single-seed.

**Anatomy of one run directory** (only files that exist in `.../seed42_run_20261122_212319/`):

| File | Role |
|---|---|
| `command.txt` | exact compile/run commands, source and input SHA-256, exit statuses |
| `compile_stdout.log`, `compile_stderr.log`, `compile_time.txt` | MP-SPDZ compile output; wall time and peak RSS |
| `run_stdout.log`, `run_stderr.log`, `run_time.txt` | protocol output (opened values), errors, 3-party wall time |
| `party0.log`, `party1.log`, `party2.log` | raw per-party logs (source of all measured values) |
| `rss_kb.txt` | peak RSS per party |
| `player_data_manifest_before.txt`, `_after.txt` | informational listing of MP-SPDZ `Player-Data` around the run (H13 context; not used for pass/fail) |
| `verification.txt`, `verification.json` | post-run checks (hard checks and pre-registered band checks); **corrected by the 2026-11-24 H13 fix, originals in `audit_trail/.../original/`** |
| `secure_ff_measured.json` | metrics extracted by `verify_secure_ff_matched.py` (input to the table) |
| `comparison_table.md` | Secure BP vs Secure FF table built by `build_secure_ff_comparison_table.py` |

The Tiny/Pre-Scaling/Train-Smoke `official*`/`calibration*` trees repeat the same pattern (`inputs/`, `runs/<mode>/` with `command.txt`, `compile_*`, `run_*`, `party*.log`, `rss_kb.txt`, `run_time.txt`; `verification/`; `manifest.json`; `tests/` unit-test logs) plus `rep_N.log` files for repeated components and `DONE` markers.


## 6. Relationships and dependency map

### 6.1 Verified pipeline (completed vs postponed)

```mermaid
flowchart TD
    DS["MNIST copy (external, ~/datasets/MNIST)"]
    subgraph Plain["Plaintext baselines - done"]
        PB["src/baselines/bp.py"]
        PF["src/baselines/ff.py"]
        BM["scripts/benchmark.py"]
    end
    subgraph Ref["Independent references - done"]
        RF["scripts/reference/*"]
        RC["scripts/ff_matched_reference_check.py"]
    end
    subgraph Prep["Input preparation - done"]
        CFG["configs/*.yaml"]
        PREP["scripts/prepare_*.py"]
        VIN["scripts/verify/verify_*_inputs.py"]
        BUN["results/mpc/ff/matched/.../seed42 bundle"]
    end
    subgraph Prog["Secure programs - done"]
        MBP["mpc/programs/bp/*"]
        MFF["mpc/programs/ff/ff_matched.mpc"]
        TST["tests/*"]
    end
    subgraph Exec["Executed once by owner (seed 42)"]
        RUN["scripts/run_secure_ff_matched.sh run"]
        EVD["seed42_run_20261122_212319 + mini rehearsal"]
    end
    subgraph Post["Post-run - done for seed 42"]
        VER["scripts/verify/verify_secure_ff_matched.py"]
        MEAS["secure_ff_measured.json"]
        CT["build_secure_ff_comparison_table.py"]
        TAB["comparison_table.md"]
        MAN["build_ff_comparison_manifest.py"]
    end
    subgraph Docs["Reports - done"]
        RDY["secure_ff_implementation_readiness.md"]
    end
    subgraph Future["POSTPONED research / experiment phase"]
        MS["seeds 43-46 runs"]
        REP["repeated timing, statistics"]
        LIT["literature research, Stage D profiling"]
    end
    DS --> PB
    DS --> PF
    PF --> RC
    RF --> RC
    DS --> PREP
    CFG --> PREP
    RF --> PREP
    PREP --> BUN
    BUN --> VIN
    MFF --> RUN
    BUN --> RUN
    RUN --> EVD
    EVD --> VER
    RC -->|tolerance bands| VER
    VER --> MEAS
    MEAS --> CT
    CT --> TAB
    PREP --> MAN
    MAN --> RDY
    TAB --> RDY
    TST -. guards .-> MFF
    TST -. guards .-> VER
    MBP --> CT
    RDY -.-> MS
    MS --> REP
    REP --> LIT
```

Secure BP column in the table comes from `docs/experimental-results/secure-bp-full-run/results.csv` (the edge `MBP --> CT` summarises that: BP evidence feeds the table builder). Dotted arrows are guards/hand-offs, not data flow.

### 6.2 Script-to-script dependencies (static, from imports/calls)

| Caller | Calls / imports |
|---|---|
| `scripts/ff_{tiny,prescale,train_smoke}_experiment.py` | **call:** `prepare_ff_*`, `run_ff_*.sh`, `verify_ff_*`, and unit tests (per file mentions); **consume/hash only** (do not call): plaintext fixtures/audit outputs and the helper scripts `ff_prescale_audit.py`, `ff_train_smoke_{fixtures,noise_study,sampler_repeat}.py` (SHA-256 recorded in the manifest). `ff_prescale_negative_repeat.py` and `ff_train_smoke_calibrate.py` are standalone (mentioned only in reports) |
| `scripts/run_ff_{tiny,prescale,train_smoke}.sh`, `run_secure_ff_matched.sh` | MP-SPDZ `compile.py`/`Scripts/ring.sh`/`compile-run.py`; `run_secure_ff_matched.sh` also `scripts/protected_inputs_manifest.py` and inline Python reading the bundle |
| `scripts/prepare_secure_ff_matched.py` | `scripts/reference/ff_matched_reference.py` (which puts `src/` on `sys.path` for the baselines), git |
| `scripts/verify/verify_secure_ff_matched_inputs.py` | `ff_matched_reference.py` |
| `scripts/verify/verify_secure_ff_matched.py` | `protected_inputs_manifest` semantics (H13), bundle files, bands JSON |
| `scripts/build_ff_comparison_manifest.py` | `ff_matched_reference.py`, `verify_secure_ff_matched_inputs.py` |
| `scripts/ff_matched_reference_check.py` | `src/baselines/ff.py`, `ff_matched_reference.py` |
| `scripts/prepare_ff_*.py`, `prepare_mpc_data.py`, `prepare_secure_bp_*.py` | `scripts/secure_bp_input.py` and their reference module; the `bp_*` variants chain via `prepare_secure_bp_matched.py` |
| `scripts/generate_secure_bp_program.py` | `mpc/programs/bp/bp_secure_template.mpc.in` → `bp_matched.mpc`, `bp_matched_diagnostic.mpc`, `bp_train_refactored.mpc` |
| `scripts/verify/run_matrix_numerical_audit.py` | `scripts/run_mpc.sh` |

### 6.3 Test-to-implementation coverage

| Tests | Cover |
|---|---|
| `test_ff_matched_{reference,inputs,program,verification}.py` | `scripts/reference/ff_matched_reference.py`; `prepare_secure_ff_matched.py` + `verify_secure_ff_matched_inputs.py`; `ff_matched.mpc` + `run_secure_ff_matched.sh` (+ optional compile/emulation); `verify_secure_ff_matched.py`, `build_secure_ff_comparison_table.py`, `protected_inputs_manifest.py` |
| `test_ff_prescale_*`, `test_ff_tiny_*`, `test_ff_train_smoke_*` | respective programs, references, verifiers, input preparation |
| `test_bp*.py`, `test_secure_bp_*.py` | BP references/inputs, matrix prototype/layout/matched, template rendering |
| `test_benchmark.py`, `test_ff_persistence.py` | `scripts/benchmark.py`, `src/baselines/*` CSV persistence |

### 6.4 Configuration → consumer

`ff_secure_matched.yaml` → `prepare_secure_ff_matched.py` (hash recorded in bundle `metadata.json`); `ff_tiny.yaml`, `ff_prescale.yaml`, `ff_train_smoke.yaml` → matching `ff_*_experiment.py` (hashed into manifests) and reports; `mpc.yaml`/`ff.yaml` → hashed by all FF experiment drivers; `bp_comparison.yaml`/`bp_mpc.yaml` → `prepare_mpc_data.py`; `bp_matched.yaml` → referenced by README/BP evidence integrity manifest. Taken from the `referenced_by` column (textual evidence).

### 6.5 Which result came from which step

`seed42/` bundle ← `prepare_secure_ff_matched.py` (+ `verify_..._inputs.py --write-summary` for `verification_summary.json`). `seed42_run_.../{command.txt, compile_*, run_*, party*.log, rss_kb.txt, run_time.txt, player_data_manifest_*}` ← `run_secure_ff_matched.sh run` (owner). `verification.*`, `secure_ff_measured.json` ← `verify_secure_ff_matched.py`. `comparison_table.md` ← `build_secure_ff_comparison_table.py`. `reference/*` ← `ff_matched_reference_check.py`. `comparison*/` ← `build_ff_comparison_manifest.py`. `emulation_mini_seed42/` ← `ff_matched_emulation_check.py`. `compile_only_*` ← `run_secure_ff_matched.sh compile`.

## 7. Script execution safety matrix

Full matrix (every script and test, with the can-modify/can-compile/can-launch-MPC columns) is in [`reports/script_execution_safety.md`](reports/script_execution_safety.md). Summary:

| Class | Scripts |
|---|---|
| `LAUNCHES_MPC` | `run_mpc.sh`, `run_ff_tiny.sh`, `run_ff_prescale.sh`, `run_ff_train_smoke.sh`, `run_secure_ff_matched.sh` (`run` subcommand only; needs `SECURE_FF_CONFIRM_RUN=yes`), `ff_{tiny,prescale,train_smoke}_experiment.py`, `ff_prescale_negative_repeat.py`, `ff_train_smoke_sampler_repeat.py`, `verify/run_matrix_numerical_audit.py` |
| `COMPILES_PROGRAM` | `ff_matched_emulation_check.py` (compile + emulator), `run_secure_ff_matched.sh compile`; tests when `MP_SPDZ_ROOT` is set |
| `EXPERIMENT_OR_TRAINING` (plaintext) | `benchmark.py`, `src/baselines/{bp,ff}.py`, `ff_prescale_audit.py`, `ff_train_smoke_noise_study.py`, `ff_matched_reference_check.py` |
| `MODIFIES_EXISTING_DATA` | `verify/verify_secure_ff_matched.py` (default `--out-dir` = run dir), `prepare_mpc_data.py`, `prepare_secure_bp_diagnostic.py`, `prepare_secure_bp_matrix_prototype.py`, `generate_*` |
| `CREATES_OUTPUT` | other `prepare_*`, `build_*`, `protected_inputs_manifest.py`, `ff_train_smoke_fixtures.py`, `ff_train_smoke_calibrate.py`, matrix reference/compare helpers |
| `SAFE_READ_ONLY` | `verify/verify_*` (without write flags), `scripts/reference/*` libraries, `secure_bp_input.py` |
| `SAFE_TEST_ONLY` | all of `tests/` (compile tests skip unless `MP_SPDZ_ROOT` set) |

**Scripts to be used only in the future experiment phase:** every `LAUNCHES_MPC`, `COMPILES_PROGRAM` and `EXPERIMENT_OR_TRAINING` entry above.

## 8. Files You Should Not Delete or Modify Casually

| Path | Why |
|---|---|
| `results/` (all of it; especially `results/mpc/ff/**`, `results/mpc/bp/comparison_baseline/`, `results/baselines/`) | Raw evidence and reference data; much of it is **untracked**, so Git cannot restore it. **Back up before any refactor or cleanup.** |
| `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42/` (`Input-P*-0`, `metadata.json`, `parameters.json`, `data_order.json`, `ownership_plan.csv`, `verification_summary.json`) | Hash-pinned seed-42 input bundle; reproducibility of the executed run |
| `.../seed42_run_20261122_212319/`, `rehearsal_mini_run_20261122_212103/` and `.console.log` | The executed runs (party logs, timing, memory) |
| `.../secure_ff_measured.json`, `verification.*`, `comparison_table.md`, `reference/tolerance_bands_seed*.json`, `SOURCE_AND_INPUT_SHA256.txt`, `audit_trail/**` | Measured metrics, pre-registered bands, integrity hashes and the pre-correction originals |
| `docs/experimental-results/secure-bp-full-run/**` (esp. `results.csv`, `integrity_manifest.txt`) | Secure BP baseline evidence consumed by the comparison builder |
| `mpc/programs/**`, `src/baselines/**`, `scripts/reference/**`, `scripts/verify/**` | Implementations whose hashes/behaviour are recorded in evidence; tests compare helper bodies across programs |
| `configs/*.yaml` | Hashed into bundle metadata/manifests |
| `README.md`, `docs/design.md`, `docs/decisions.md`, `docs/reports/secure_ff_*.md`, `docs/reports/progress.md` | Current status and design record (some are modified but uncommitted) |
| `results/mpc/ff/.../seed42_run_.../` etc. fixtures used by tests (`fixtures/`, `audit/`, `reference/`) | Tests read them: moving them breaks tests |
| **External:** `~/secure-bp-runs/` (executed Secure BP bundles/logs and Player-Data backups), `~/MP-SPDZ/` (pinned commit), `~/datasets/MNIST` | Outside the repo; not backed up by Git |

**Sensitive locations** (contents not displayed anywhere in this map): the 370 `Input-P{0,1,2}-0` party input streams under `results/` (cleartext fixed-point inputs of each party's data; treat as private to that party), `~/MP-SPDZ/Player-Data/` (runtime secrets/shares; **never modified**, 34 entries exist), and any `.env` (none found in the repository). No private keys, certificates or credentials were found in the project-owned tree (`*.pem`, `*.key`, `*.crt`, `.env*` searched by name).

**Back up before a cleanup/refactor:** `results/`, `docs/experimental-results/`, `~/secure-bp-runs/`, and the untracked source files listed in §2 (or commit them first on a branch).

## 9. Potential Cleanup Candidates - Review Only

Nothing here is to be deleted, moved or edited now. Nothing under `results/` is recommended for automatic cleanup.

| Path | Why it looks redundant | Superseded by / evidence | Referenced? | History value | Risk of removal | Recommended action |
|---|---|---|---|---|---|---|
| `mpc/programs/bp/bp_matched.mpc`, `bp_matched_diagnostic.mpc`, `bp_train_refactored.mpc` | Three renderings of `bp_secure_template.mpc.in` that differ in ~10 lines (profile constants, checked by `diff`) | `scripts/generate_secure_bp_program.py` can regenerate them | Yes: docs, tests (`test_secure_bp_program.py`, `test_bp_diagnostic.py`) | High: executed/hashed | High | Keep; possibly archive generated copies only after dependency check |
| `mpc/programs/bp/bp_matched_matrix_smoke.mpc` | Generated, "do not edit" | `scripts/generate_matrix_bp_smoke.py` | Yes | Medium | Medium | Keep |
| `mpc/programs/bp/bp_matrix_prototype.mpc`, `bp_matrix_numerical_audit.mpc` | Prototype/audit stages preceding `bp_matched_matrix.mpc` | `bp_matched_matrix.mpc` | Yes (reports, `run_matrix_numerical_audit.py`) | High | Medium | Keep / investigate |
| `mpc/programs/bp/bp_tiny.mpc`, `relu_edge.mpc`, `relu_strict_edge.mpc`, `bp_train.mpc` | Stage B/BP-COMP-001 programs; later work uses template-based programs | `bp_matched*.mpc` | Yes (README, reports) | High (evidence logs reference them) | Medium | Keep |
| `scripts/prepare_secure_bp_diagnostic.py`, `scripts/reference/bp_matched_diagnostic_reference.py`, `scripts/verify/verify_relu.py`, `scripts/verify/compare_matrix_numerical_audit.py`, `scripts/verify/run_matrix_numerical_audit.py` | No textual reference anywhere in the repo | May be run manually or by commands in the (historic) reports; **not established as unused** | No | Possibly (produced existing evidence) | Medium | Investigate |
| `scripts/prepare_secure_bp_matrix_prototype.py`, `prepare_secure_bp_matrix_smoke.py`, `verify/verify_matrix_smoke_inputs.py`, `verify/verify_secure_bp_inputs.py` | Referenced only from reports | Matrix-matched BP stage is complete | Docs only | High | Medium | Keep |
| `scripts/ff_{tiny,prescale,train_smoke}_experiment.py`, `ff_prescale_negative_repeat.py`, `ff_train_smoke_calibrate.py`, `ff_matched_reference_check.py` | Stage drivers; superseded for the benchmark by `run_secure_ff_matched.sh` | `run_secure_ff_matched.sh` + `verify_secure_ff_matched.py` | Docs only | High: they generated the stage evidence | Medium | Keep |
| `docs/reports/bp_validation.md`, `bp_comparison_readiness.md`, `feasibility_audit_2026-10-27.md`, `secure_bp_matrix_prototype.md`, `secure_bp_matrix_smoke_preflight_audit.md` | Stage-specific reports for finished stages | Later reports (`secure_bp_matched*.md`, readiness) | Some | High | Low | Archive in a future approved cleanup |
| `docs/secure_ff_tiny_design.md` vs `docs/reports/secure_ff_tiny.md` | Two documents on Tiny | not determined | Partly | Medium | Low | Investigate (is one a duplicate?) |
| `results/mpc/bp/comparison_baseline/BP-COMP-001.zip` | Likely a copy of the sibling directory | `BP-COMP-001/` | Not referenced by code | High | Low | Keep (not byte-compared) |
| `results/mpc/ff/matched/.../rehearsal_mini_*`, `comparison_post_run/`, `audit_trail/**/original/` | Appear parallel to other dirs | Intentional per `AUDIT.md`/readiness report | Yes | Essential | High | Keep |
| `results/archive/*.csv` (`bp_results1.csv`, `ff_results1.csv`, ...) | Stage A historical results | `results/baselines/*.csv` | Used by `src/baselines/ff.py` (`ff_baseline_before_threshold_diagnostics.csv`) | High | High | Keep |

## 10. How to Navigate This Project

| Question | Answer |
|---|---|
| Where to start? | `README.md`, then `mpc/README.md`, then `docs/reports/secure_ff_implementation_readiness.md` |
| Main BP implementation | Plain: `src/baselines/bp.py`. Secure: `mpc/programs/bp/bp_matched_matrix.mpc` (+ template `bp_secure_template.mpc.in`) |
| Main FF implementation | Plain: `src/baselines/ff.py`. Secure: `mpc/programs/ff/ff_matched.mpc` |
| MPC-specific code | `mpc/programs/`, `scripts/run_*.sh`, `scripts/secure_bp_input.py` (input stream format) |
| Where inputs are prepared | `scripts/prepare_*.py`, verified by `scripts/verify/verify_*_inputs.py`; bundles in `results/mpc/**` |
| Tests | `tests/` (26 modules, `unittest`) |
| Actual run results | `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/`; Secure BP: `docs/experimental-results/secure-bp-full-run/` and `~/secure-bp-runs/` |
| Where comparison metrics are produced | `scripts/verify/verify_secure_ff_matched.py` → `secure_ff_measured.json`; `scripts/build_secure_ff_comparison_table.py` |
| Technical decisions | `docs/decisions.md`, `docs/design.md` |
| Status and readiness | `docs/reports/progress.md`, `docs/reports/secure_ff_implementation_readiness.md`, `README.md` |

### 10.1 Files to read first (recommended order)

1. `README.md` - four-track status and qualifications.
2. `mpc/README.md` - how programs, interpreters and runs fit together.
3. `docs/reports/secure_ff_implementation_readiness.md` - exactly what is implemented/verified/measured/postponed.
4. `docs/decisions.md` - decisions and their rationale.
5. `docs/design.md` - overall technical design.
6. `docs/reports/secure_ff_comparison_plan.md` - fair-comparison rules (what may and may not be claimed).
7. `docs/reports/secure_ff_matched_design.md` - the FF toolchain item/path table.
8. `docs/reports/secure_ff_manual_run.md` - what the owner ran and how.
9. `mpc/programs/ff/ff_matched.mpc` - the Secure FF algorithm.
10. `src/baselines/ff.py` - the plaintext FF it mirrors.
11. `scripts/reference/ff_matched_reference.py` - independent reference used for verification.
12. `scripts/run_secure_ff_matched.sh` - the guarded runner (preflight/compile/run).
13. `scripts/verify/verify_secure_ff_matched.py` - hard and band checks; note the default output location.
14. `docs/reports/readme_audit.md` and `docs/reports/script_execution_safety.md` - what changed recently and what is safe to run.
15. `docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md` - the Secure BP counterpart.

### 10.2 Files you normally do not open

`results/**/party*.log`, `run_stdout.log`, `run_stderr.log`, `compile_*.log`, `rep_*.log`, `Input-P*-0`, `Memory-*`, `rss_kb.txt`, `player_data_manifest_*.txt`, `__pycache__/`, `.venv/`. They are machine output, normally inspected only when debugging a specific run, and are not edited by hand (they are evidence, not scratch files).

### 10.3 Common workflows (file relationships; commands only where statically reviewed)

| Workflow | Files involved |
|---|---|
| Understand Secure FF | `ff_matched.mpc` ↔ `src/baselines/ff.py` ↔ `scripts/reference/ff_matched_reference.py` ↔ `configs/ff_secure_matched.yaml` ↔ `secure_ff_matched_design.md` |
| Prepare inputs | `prepare_secure_ff_matched.py` (needs torch interpreter + MNIST; refuses non-empty out dir) → `verify_secure_ff_matched_inputs.py <bundle>` (read-only without `--write-summary`) |
| Run safe verification | read-only verifiers on saved bundles; for post-run checks use `verify_secure_ff_matched.py ... --out-dir <NEW dir>` only (default would overwrite saved files) |
| Understand an existing MPC run | `command.txt` → `compile_*` → `party*.log` → `verification.txt` → `secure_ff_measured.json`; context in `audit_trail/**/AUDIT.md` |
| Rebuild a comparison table | `build_secure_ff_comparison_table.py --measured <saved secure_ff_measured.json> --out <new path>` (refuses overwrite; reads `secure-bp-full-run/results.csv`) |
| Review research readiness | `secure_ff_implementation_readiness.md` §A (status table) and "Not evaluated" list |
| Begin the future experiment phase | `secure_ff_manual_run.md`; `scripts/run_secure_ff_matched.sh preflight|compile|run`; `build_ff_comparison_manifest.py`; seeds 43-46 reference bands already exist in `reference/` |

## 11. External dependencies and local paths

Existence checked with `ls`/`test -e` only on 2026-11-24.

| Path | Role | Confirmed present? |
|---|---|---|
| `~/MP-SPDZ` (v0.4.4, pinned commit `113c4e47...`) | MPC framework, compiler, `replicated-ring-party.x`, `Scripts/ring.sh`, `Programs/`, `Player-Data/` (34 entries) | **yes** (binary and script present; commit not re-checked here) |
| `~/MP-SPDZ/Player-Data/Input-P*-0` | Protected default inputs; never modified by the FF runners (they use `-IF`) | exists (not read) |
| `~/datasets/MNIST` | MNIST raw files (code uses `download=False`) | **yes** |
| `~/venvs/mp-spdz-ml` | Interpreter with torch/numpy for preparation/verification/reference | **yes** |
| `.venv/` (in repo) | Local Python 3.14 virtualenv; git-ignored | yes |
| `~/secure-bp-runs/` | Executed Secure BP bundles, logs, Player-Data backups | **yes** (7 entries) |
| Environment: `MP_SPDZ_ROOT`, `MP_SPDZ_PYTHON`, `SECURE_FF_CONFIRM_RUN`, `FF_MATCHED_EMULATION` | Control runners/tests | `MP_SPDZ_ROOT` **unset** in the inspected shell |
| Python packages | `requirements.txt`: torch 2.14.1+cpu, torchvision 0.29.1+cpu, matplotlib | not verified |

Documented-but-unverified: pinned MP-SPDZ commit equality, `emulate.x` presence, packages in `~/venvs/mp-spdz-ml`.

## 12. Known uncertainties and undocumented files

See [`reports/project_file_map_audit.md`](reports/project_file_map_audit.md) for the full list. Highlights: undocumented BP helper scripts (five with no textual reference); possible overlap between `docs/secure_ff_tiny_design.md` and `docs/reports/secure_ff_tiny.md`; the symlink inside `emulation_mini_seed42/emu_cwd/`; `docs/proposal.pdf` and figures not read.

**Documentation vs code discrepancies noted:** none material found. Small observations: (a) `.gitignore` states "Local runtime logs outside preserved research evidence" but does not ignore `results/`, so all evidence is committable (intended); (b) `docs/reports/readme_audit.md` says "No other project-owned README exists", consistent with the inventory (the only other README-like files are `docs/experimental-results/secure-bp-full-run/README.md` and the emulation `README.txt`, both listed there).

## 13. Links to important existing documentation

[`README.md`](../README.md) · [`mpc/README.md`](../mpc/README.md) · [`decisions.md`](decisions.md) · [`design.md`](design.md) · [`reports/progress.md`](reports/progress.md) · [`reports/secure_ff_implementation_readiness.md`](reports/secure_ff_implementation_readiness.md) · [`reports/secure_ff_comparison_plan.md`](reports/secure_ff_comparison_plan.md) · [`reports/secure_ff_matched_design.md`](reports/secure_ff_matched_design.md) · [`reports/secure_ff_manual_run.md`](reports/secure_ff_manual_run.md) · [`reports/readme_audit.md`](reports/readme_audit.md) · [`experimental-results/secure-bp-full-run/README.md`](experimental-results/secure-bp-full-run/README.md)
