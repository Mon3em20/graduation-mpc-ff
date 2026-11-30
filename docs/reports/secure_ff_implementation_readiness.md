# Secure FF implementation readiness report (SECURE-FF-MATCHED-v1)

Date: 2026-11-24. Branch `feature/secure-ff-tiny`, base commit `ef00de1`; nothing committed or pushed.

**Scope of this report.** It records what is implemented, verified and measured, and what remains for the next phase. It contains no research
conclusion. No MPC party process, MP-SPDZ compilation, emulator or experiment was started while producing this report or the fixes it describes
(§F, §G); everything below was derived from source, existing logs and saved results.

## A. Executive status

| Layer of evidence | Status |
|---|---|
| Implemented | Full-size Secure FF program `mpc/programs/ff/ff_matched.mpc` (+ `mini` rehearsal profile), input generator, independent verifiers, references, guarded runner, post-run verifier, comparison builders |
| Unit-tested | Test files `tests/test_ff_matched_{reference,inputs,program,verification}.py` (see §F/§H for exact results and what was deliberately not run) |
| Input preparation | Seed-42 bundle generated and independently verified (15/15 checks); mini bundle verified |
| Compile-only | Full and mini profiles compiled under MP-SPDZ v0.4.4 on 2026-11-22 (no party process) |
| Executed in MPC | **Mini rehearsal** (`rehearsal_mini_run_20261122_212103`) and **full seed-42 run** (`seed42_run_20261122_212319`), both run manually by the repository owner on 2026-11-22; exit status 0, `FFM.done` present |
| Post-run verification | Full run: hard checks 13/13, pre-registered band checks 17/17 (after the H13 correction, §F). Mini run: hard 13/13 |
| Not evaluated | Seeds 43–46, repeated timing measurements, statistical analysis, Secure FF vs Secure BP interpretation, Stage D profiling |

The measured Secure FF results are **one run, one seed**.

## B. Architecture and algorithm (Plain FF correspondence)

`784-128-128` (116,992 parameters), no output head; strict ReLU; goodness = Σ ReLU² before normalisation; θ = 2.0; local loss
`mean softplus(θ−g⁺) + mean softplus(g⁻−θ)`; stable max-scaled L2 normalisation between layers (`l2_normalize_rows_v1`); greedy per-layer SGD lr 0.01
(layer 1 for 5 epochs, then layer 2 for 5 epochs on frozen layer 1, no gradient across layers); batches 39×128 + 8, 200 updates per layer (400 total);
uniform incorrect-label negatives `(y+r) mod 10`, `r ∈ {1..9}`, generated inside MPC by the audited fixed-work rejection sampler, fresh per batch and per
layer-epoch; ten-candidate all-layer inference (Benchmark v1 fixes the all-layer profile; lowest index wins ties); validation after every layer-2 epoch; the
layer-2 checkpoint with the strictly best validation count is kept by secret selection and restored for the single test evaluation. The update `lr/B` is
encoded per batch size as `(dW'·0.64)·2⁻ˢ` (s = 13 for B = 128, 9 for B = 8). Details: `docs/reports/secure_ff_matched_design.md`.

Source audit performed in this phase (static, no execution): the program, the Plain FF baseline (`src/baselines/ff.py`), the independent reference
(`scripts/reference/ff_matched_reference.py`), the preparation and verification scripts and the documentation were read against each other. The 12 reused
functions are byte-identical to the validated smoke/pre-scaling versions and `train_layer` equals the smoke step minus diagnostics (tested). **No algorithmic
defect was found and no change was made to `ff_matched.mpc`** (SHA-256 `d087d4ac…e368b4`, identical to the hash recorded in the bundle and in both run
directories). The reference reproduces Plain FF seeds 42–46 (loss deviation ≤ 4.2·10⁻⁸; identical validation/test counts and selected epoch).

## C. MPC configuration

MP-SPDZ v0.4.4, commit `113c4e47dd94bca9ecab029d2f0abe649bea5c52`; Rep3 Ring, 3 parties, semi-honest, honest majority, 64-bit ring, `sfix(16,31)`,
default probabilistic truncation; compile flags `-M -E ring` (Secure FF: `compile.py`; localhost execution through `Scripts/ring.sh` with `-IF`). The Secure BP
run was compiled through `compile-run.py -l -M -E ring` (its log); `-l` (flow optimisation) was not used for Secure FF and its effect on Secure BP's loops
has not been isolated.

## D. Data and input reproducibility

* Split: `src.baselines.bp.datasets_and_indices` = `src.baselines.ff.get_data`; 5,000/1,000/1,000, split seed 42; test = official-test permutation positions
  1000–1999. Hash-level proof that Plain BP, Plain FF, the executed Secure BP bundle and the Secure FF bundle hold the same samples:
  `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/comparison_post_run/data_equivalence_manifest.json` (all checks pass; identical to the pre-run
  `comparison/` copy).
* Order: one DataLoader (seed 42) iterated ten times, state continues into layer 2; Secure BP epochs 1–5 and Secure FF layer-1 epochs 1–5 coincide (hash equality).
* Ownership: position mod 3, re-input per layer-epoch (the project convention also used by Secure BP).
* Initialisation: `FF(128,2)`; for seeds 42–46 the two hidden layers equal those of the BP model (tensor equality); BP additionally has the 1,290-parameter head.
* Bundle `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42/`: `Input-P0-0` `6ccb9088…`, `Input-P1-0` `4083024b…`, `Input-P2-0` `95890e66…`; 13,727,322 /
  13,608,760 / 13,600,910 tokens; independent verification `verification_summary.json` (`all_pass`). Seeds 43–46 are supported by the generator but their
  bundles were not generated.
* `Player-Data/Input-P{0,1,2}-0` were never read or modified by these runs (H13, §F).

## E. Existing execution evidence (measured values only)

Full run (`seed42_run_20261122_212319`; source `d087d4ac…`, inputs as above):

| Item | Measured value |
|---|---|
| Opened losses (per sample, layer 1 epochs 1–5) | 1.4550, 1.4043, 1.3760, 1.3516, 1.3302 (Plain FF: 1.4545, 1.4039, 1.3753, 1.3508, 1.3299) |
| Opened losses (per sample, layer 2 epochs 1–5) | 1.9466, 1.5699, 1.4046, 1.3939, 1.3932 (Plain FF: 1.9474, 1.5704, 1.4046, 1.3941, 1.3933) |
| Validation correct per layer-2 epoch | 608, 590, 580, 580, 581 (of 1000) |
| Selected checkpoint (`FFM.best`) | layer-2 epoch 1, 608/1000 = **60.8 %** (last-epoch value 581/1000 = 58.1 %, informational) |
| Test (selected checkpoint) | 609/1000 = **60.9 %** |
| Plain FF seed 42 (recorded baseline) | selected epoch 1, validation 620 (62.0 %), test 627 (62.7 %) |
| Sampler failures | 0 |
| MP-SPDZ `Time` (includes preprocessing per the log) | 253.451 s |
| External wall-clock of `ring.sh` / compile | 254.07 s / 18.76 s (compile peak RSS 744,704 KB) |
| Party-0 data sent / runtime rounds | 4,501 MB / ~1,799,138 |
| Global data sent (all parties) | 14,748.1 MB |
| Per-party peak RSS | 239.8, 240.0, 240.3 MB |
| Phase deltas (party 0) | layer-1 epochs 71.392 s / 1241.10 MB; layer-2 epochs 100.117 s / 1699.00 MB; validation 68.114 s / 1295.93 MB (5 evaluations); test 13.424 s / 259.19 MB |

Mini rehearsal (`rehearsal_mini_run_20261122_212103`, 20/10/10): `Time` 1.90464 s, party-0 data 35.0012 MB (~14,344 rounds), global 121.934 MB, per-party peak
RSS 119.1/119.1/119.9 MB, validation 2/10 at both epochs, selected epoch 1, test 2/10, failures 0.

The opened full-run values lie inside the bands pre-registered from 20 plaintext emulator replicates (`reference/tolerance_bands_seed42.json`; e.g.
validation epoch 1 band 568–677, test 578–670). Secure FF is 12 validation counts and 18 test counts below the single recorded Plain FF seed-42 run (60.9 % vs
62.7 % test); with one run each this is a measured difference, not a finding about the method or the protocol.

## F. Verification status — H13

**Original result.** Full run: hard 12/13 (H13 FAIL), bands 17/17. **Root cause.** The legacy manifests are `ls -la` listings, whose size column is right-aligned
to the widest entry. In the full run `Memory-RR-P*` grew from 7 to 8 digits, adding one padding space to every line of the after-listing; the check compared
whole lines, so all 37 lines (including the three untouched inputs) "changed". The three files are in fact identical before/after: `Input-P0-0` 2,534,764 B /
`Input-P1-0` 24,920 B / `Input-P2-0` 27,540 B with mtimes `2026-11-13 12:01:36.327219785 / .335219782 / .343219780 +0100`. **Correction.**
`scripts/verify/verify_secure_ff_matched.py` now parses manifests field by field and decides H13 only from existence, size and mtime of the three protected files
(missing or changed ⇒ FAIL; runtime dumps, directory totals and padding cannot matter); future runs also write a structured
`protected_inputs_{before,after}.json` (`scripts/protected_inputs_manifest.py`, `os.stat` only). **Re-evaluation of the saved runs** (read-only; no re-run): full run
hard **13/13**, bands 17/17; mini run hard 13/13. Only the H13 verdict changed. Original reports, hashes and the full root-cause write-up are preserved in
`results/mpc/ff/matched/SECURE-FF-MATCHED-v1/audit_trail/2026-11-24_h13_and_selected_checkpoint_fix/`. **Remaining limitation:** existence/size/mtime evidence only (no
content hash; file contents are never read); the legacy manifests cannot provide more.

Other verification limits: H10 checks the opened selected epoch/count against the strict rule on the opened counts, but the identity of the restored layer-2 weights
is not directly observable under MPC; the reduced per-epoch openings do not reveal per-sample correctness.

## G. Comparison status

The table `seed42_run_20261122_212319/comparison_table.md` was regenerated with the corrected builder. The original displayed the **last-epoch** validation
accuracy (58.1 %) for Secure FF; it now shows the **selected-checkpoint** value (60.8 %, 608/1000, `FFM.best`) and lists the last epoch (58.1 %) separately.

| Quantity | Secure BP (single run) | Secure FF (single run) | Source |
|---|---:|---:|---|
| MP-SPDZ `Time` (s) | 933.263 | 253.451 | BP `full.log` + report; FF `run_stdout.log` |
| Party-0 data sent (MB) | 1497.67 | 4501 | same |
| Global data sent (MB) | 5224.49 | 14748.1 | same |
| Peak RSS (MB) | 750.2 (whole `compile-run.py` command tree) | 240.3 (max per-party peak; compile excluded) | scopes differ |
| Selected-checkpoint validation (%) | 76.7 (final-epoch model) | 60.8 | BP `results.csv`; FF `FFM.best` |
| Test (%) | 77.2 | 60.9 | same |

Qualifications that must accompany every use of this table: (1) single run per method, one seed, no variance, no significance claim; (2) different learning
rules, budgets and workloads — not an equal-work comparison; (3) party-0 and global communication are separate counters (global is not party-0 × 3);
(4) compiler-estimated rounds are not runtime rounds; (5) wall-clock scopes differ (BP: whole compile-run command; FF: `ring.sh` only); (6) peak-RSS scopes differ
(BP value may reflect the compile step); (7) compile flags differ (`-l` for BP only); (8) phase deltas exclude input loading and must not be subtracted from `Time`.
The confirmed sources of each value are listed in the table's provenance section. The builder cross-checks the BP log against the repository report and refuses
inconsistent inputs.

## H. Known limitations

* One Secure FF run (seed 42); no repetitions, no multi-seed utility, no confidence intervals.
* Secure FF accuracy is below the recorded Plain FF seed-42 run; its cause (fixed-point noise, negative stream, checkpoint) has not been analysed.
* Aggregate openings (per-epoch loss, validation counts) are a deliberate documented disclosure; public MNIST, so no evidence of protection for private data.
* No malicious security, no formal proof, no zero-leakage claim for probabilistic truncation. **Both** the Secure BP log and the Secure FF full-run log (`run_stdout.log`, line 63) print "The computation domain is too small for low-round truncation; it would need to have at least 103 bits"; both runs exit 0, and the effect of this warning on numerical reliability and on the security statement has not been analysed.
* The ten-candidate inference, secret checkpoint selection and multi-batch loops are now exercised by one mini and one full MPC run, but only on seed 42.
* The plaintext-emulator bands model update rounding only (not forward/truncation noise); they detect gross failures only and must not be widened after a run.
* H13 evidence is metadata-based (§F). Legacy `ls` manifests of the two saved runs cannot be upgraded.
* Wall-clock/RSS/compile-flag scope differences with the Secure BP run (§G).

## I. Remaining tasks (future experimental phase — not started)

- [ ] Generate and verify bundles for seeds 43–46 (`scripts/prepare_secure_ff_matched.py --seed S`, then `scripts/verify/verify_secure_ff_matched_inputs.py`). *Done when:* `all_pass` for every bundle.
- [ ] Run Secure FF for seeds 43–46 manually (`docs/reports/secure_ff_manual_run.md` §E), verify each with the post-run verifier and the matching `tolerance_bands_seed<S>.json` (hard 13/13). *Done when:* all hard checks pass; band failures investigated, never widened.
- [ ] Secure BP runs for seeds 43–46 (inputs via `scripts/prepare_secure_bp_matched.py`; not part of this repository work so far).
- [ ] Repeated timing measurements (≥ 3 repetitions of the seed-42 runs under identical conditions); record host load; keep scope definitions of `docs/reports/secure_ff_comparison_plan.md`.
- [ ] Compile-flag parity check for BP vs FF (`-l`), RSS measured per party for BP, compile time recorded separately for BP.
- [ ] Plain BP / Plain FF / Secure BP / Secure FF comparison tables over five seeds with variance; matched-accuracy-target analysis only if both curves reach it.
- [ ] Stage D per-operation profiling; literature research; statistical analysis and thesis interpretation.
- [ ] Optional: dedicated check that the restored layer-2 weights equal the selected checkpoint (a design change; not needed for the existing evidence).

Exact future commands: `docs/reports/secure_ff_manual_run.md`; expected outputs per run: `command.txt`, `compile_*.log`, `run_stdout.log`, `run_stderr.log`, `party{0,1,2}.log`,
`rss_kb.txt`, `run_time.txt`, `compile_time.txt`, `player_data_manifest_{before,after}.txt`, `protected_inputs_{before,after}.json`, then `verification.{txt,json}`,
`secure_ff_measured.json`, `comparison_table.md`.

## J. Testing and static checks performed in this phase

Before running anything, every test module was classified. Tests that could compile MP-SPDZ (`CompileTests`/`CompileOnlyTests` in the Tiny, pre-scaling, smoke and matched
program tests) are gated on `MP_SPDZ_ROOT`; the plaintext-emulation test is gated on `FF_MATCHED_EMULATION=1`. The suite was therefore run with both variables unset
(`env -u MP_SPDZ_ROOT -u FF_MATCHED_EMULATION ~/venvs/mp-spdz-ml/bin/python -m unittest discover -s tests`). Other subprocess uses are Python input generators and `bash -n` syntax
checks. No test starts a party process.

| Category | Result |
|---|---|
| Safe and executed | **299 tests, OK, 6 skipped, 54.4 s** (new H13/table regression tests included; the four `test_ff_matched_*` modules alone: 88 tests, OK, 2 skipped) |
| Intentionally skipped (unsafe: could compile) | `ff_matched` mini compile, `ff_prescale`/`ff_tiny`/`ff_train_smoke` compile tests (4 tests; `MP_SPDZ_ROOT` unset) |
| Intentionally skipped (unsafe: emulator) | `PlaintextEmulationLogicTests` (1 test; `FF_MATCHED_EMULATION` unset) |
| Skipped for environment | `test_ff_tiny_reference.test_config_matches_fixture` (PyYAML not installed in the venv) |
| Pending (requires an actual MPC run) | any new MPC evidence: other seeds, repetitions, restored-weights identity check |
| Static checks | `py_compile` of the changed Python files, `bash -n scripts/run_secure_ff_matched.sh`, relative-link check of the READMEs and reports (§ readme_audit), source-hash comparison (program `d087d4ac…`, generator, reference and config hashes still equal those recorded in the seed-42 bundle); `pyflakes` is not installed and was not run |
| Re-verification of saved runs | `verify_secure_ff_matched.py` on the saved full and mini run directories (read-only): full hard 13/13 + bands 17/17, mini hard 13/13 |
| Regression coverage added | H13: unchanged / size change / mtime change / missing file / runtime-dump growth that re-pads every `ls` line / unrelated entries and totals / legacy parser / structured manifest / mixed or missing manifests / the two real saved runs; table: selected epoch ≠ last epoch, selected = last, ties, values taken from the measured file, BP values parsed from a log and cross-checked with the report, refusal of measured files without or with contradictory selected-checkpoint fields, regeneration from the saved seed-42 measurements |

Hash snapshot of the sources and evidence as of this report: `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/audit_trail/2026-11-24_h13_and_selected_checkpoint_fix/SOURCE_SHA256_2026-11-24.txt`.
The README audit record is [`readme_audit.md`](readme_audit.md).

## Phase separation

*Current phase:* engineering, verification fixes, documentation, experiment readiness. *Future phase:* additional experiments, benchmarking, statistics,
interpretation and literature research.
