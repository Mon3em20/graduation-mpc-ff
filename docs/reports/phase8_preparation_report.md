# Phase 8 preparation report — MPC operator micro-benchmark (Seed-42 track)

Date: 2026-11-30. Written for: the thesis author. Static preparation only: **no `compile.py`, `Scripts/ring.sh`, party binary or `emulate.x` was invoked, directly or indirectly.**

## Added files (all new, untracked; nothing committed or pushed)
* `scripts/ffob_reference.py` — pure-Python references (negative one-hot rotation, numeric references, self-test data, sanity bands).
* `scripts/build_ff_opbench_v2.py` — generator (text only; `--check` mode).
* `scripts/ffob_parse_log.py` — offline log parser / null-subtraction / checks.
* `scripts/run_ffob_microbench.sh` — guarded runner (`FFOB_AUTHORIZED=yes`, new output directory; **not executed**).
* `mpc/programs/ff/opbench_v2/` — 23 isolated group programs `ffob_<group>.mpc`, `ffob_selftest.mpc`, `ffob_selftest_expected.json`.
* `tests/test_ff_opbench_v2.py` — 19 static tests.
* `docs/reports/ff_opbench_v2_design.md`, `docs/reports/ff_fixednorm_audit_and_seed42_plan.md`, this report.
* `results/codesign/phase8/protected_sha256_before.txt` (+ `…_after_verified.txt`, identical copy) — hash manifest.

## Modified files
None. (`ff_opbench.mpc`, `build_ff_opbench.py`, `test_ff_opbench.py` — the superseded v1 — are untouched. The five pre-existing tracked modifications — README.md, docs/decisions.md, docs/design.md, docs/reports/progress.md, mpc/README.md — are as before.)

## Protected files and verification
`sha256sum -c` over the manifest of **2,637 files** — all of `results/mpc/ff/**` (historical runs, input bundles `seed42/Input-P{0,1,2}-0`, logs), `mpc/programs/ff/*.mpc` (incl. `ff_matched.mpc` d087d4ac79510f41…), `configs/ff_secure_matched.yaml`, `scripts/prepare_secure_ff_matched.py`, `scripts/reference/ff_matched_reference.py`, `src/baselines/*.py` — was recorded before editing and re-checked after: **0 mismatches**. `git status` shows no tracked-file change beyond the five pre-existing ones; HEAD still `ef00de1`; no files in `results/` are newer than the manifest except `results/codesign/phase8/`. `~/MP-SPDZ/Player-Data` was neither read nor written (34 entries, unchanged count; I did hash `Input-P*-0` read-only for the record: P0 d1d058c3…, P1 5cf5580c…, P2 88453d10…; no earlier hash existed to compare, so that is a record, not a comparison).

## Tests
`env -u MP_SPDZ_ROOT -u FF_MATCHED_EMULATION … unittest discover -s tests`: **337 tests OK, 6 skipped** = the previous 318 (+6 skipped) unchanged **plus 19 new** (group isolation, label ranges, negative-one-hot transformation vs reference for all 90 (y, r), meaningful checks, parser behaviour on degenerate/corrupt values and real log format, no private-data references, runner guard, operation mapping/verbatim helpers, Fixed-Normalization algebra and diff scope, `ff_matched.mpc` hash). These are source-level tests: **they do not show that any program compiles or runs.**

## Is the benchmark ready for execution?
**Ready to be authorised, not yet known to compile.** The first execution step is the stage-1 smoke run (self-test + 3 groups, 1 repetition) in `ff_opbench_v2_design.md` §6, whose compile results are the first real evidence. Remaining uncertainty (compile errors in untested constructs, public-randomness argument for Candidate C, no preprocessing/online split, composition of costs) is in the design report §7.

## Exact next-step commands (need your explicit approval)
```bash
cd /home/abdelmonem/graduation-mpc-ff
python3 scripts/build_ff_opbench_v2.py --check
FFOB_AUTHORIZED=yes FFOB_TS=$(date +%Y%m%d_%H%M%S) FFOB_REPS=1 scripts/run_ffob_microbench.sh relu neg_onehot_public_shift l2norm_train
```
Expected: new directory `results/codesign/opbench_v2_seed42_<TS>/` with `compile/*.log`, `logs/selftest.rep1.log` (13 `FFOB.st` lines, then `FFOB.st_done`), `logs/<g>_{op,null}.rep1.log` (each with `FFOB.check`, `Time1 = …`, `Data sent`, `Global data sent`), `parsed_summary.jsonl`; est. a few minutes, < 2 GB RSS. No Secure-FF or Secure-BP program, no Seeds 43–46.

Nothing here claims Fixed Normalization is faster; the benchmark exists to find out.
