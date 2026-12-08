# SECURE-FF-MATCHED-v1 — manual execution guide (repository owner)

**The assistant has never launched the Secure FF MPC run.** The repository owner executed the mini rehearsal and the full seed-42 run manually on 2026-11-22 (`rehearsal_mini_run_20261122_212103`, `seed42_run_20261122_212319`; measured values and verification in `docs/reports/secure_ff_implementation_readiness.md`). This guide is the procedure for any further manual run (other seeds, repetitions). Steps A–D are safe preparation (no party process); D2 and E start MPC party processes and are the owner's to run. Do not quote runtime, memory or communication numbers that you did not measure.

All commands run from the repository root with:

```bash
cd ~/graduation-mpc-ff
export MP_SPDZ_ROOT=$HOME/MP-SPDZ
EV=results/mpc/ff/matched/SECURE-FF-MATCHED-v1
```

Interpreters: `~/venvs/mp-spdz-ml/bin/python` (torch, numpy) for preparation/verification of inputs and references; system `python3` for the runner's helper code and for the post-run verifier (pure Python).

## A. Environment verification

```bash
git -C $MP_SPDZ_ROOT rev-parse HEAD            # must print 113c4e47dd94bca9ecab029d2f0abe649bea5c52
ls -l $MP_SPDZ_ROOT/replicated-ring-party.x    # Rep3 Ring binary must exist
python3 --version; ls ~/datasets/MNIST/raw     # dataset (the code uses download=False)
free -g; df -h .                               # available memory / storage
ls -la --time-style=full-iso $MP_SPDZ_ROOT/Player-Data/Input-P*-0 > /tmp/player_data_inputs_before.txt
scripts/run_secure_ff_matched.sh preflight $EV/seed42 full
```

`preflight` checks: MP-SPDZ root and pinned commit, `replicated-ring-party.x`, the bundle's `verification_summary.json` (`all_pass`), the SHA-256 of all three input files against `metadata.json`, and that `ff_matched.mpc` still has the hash recorded when the inputs were generated. It compiles nothing and starts nothing. (The runner never reads or writes `Player-Data/Input-P*-0`: inputs are passed with `-IF`.)

## B. Generate inputs

The seed-42 bundle already exists (`$EV/seed42`, generated 2026-11-22). The preparation command, to regenerate (it refuses a non-empty directory) or to create other seeds:

```bash
~/venvs/mp-spdz-ml/bin/python scripts/prepare_secure_ff_matched.py --seed 42 --output-dir $EV/seed42
~/venvs/mp-spdz-ml/bin/python scripts/prepare_secure_ff_matched.py --seed 43 --output-dir $EV/seed43   # likewise 44, 45, 46
```

Options: `--profile full|mini` (default `full`), `--initialization-seed` (defaults to `--seed`, as the baseline uses one seed). Each full bundle is ≈ 280 MB: `Input-P0-0`, `Input-P1-0`, `Input-P2-0`, `metadata.json` (hashes, order hashes, ownership counts, git state), `ownership_plan.csv`, `data_order.json`, `parameters.json`. Do not commit the `Input-P*-0` files.

## C. Verify the bundle (independent parser)

```bash
~/venvs/mp-spdz-ml/bin/python scripts/verify/verify_secure_ff_matched_inputs.py $EV/seed42 --write-summary
```

Checks (all must be `true`, exit 0): initial parameters equal a fresh `FF(128, 2)` (transposed layout); validation, test and the ten training layer-epochs equal the **baseline's own** `DataLoader(Subset(train, tr), …)` record by record (pixels and labels, owner = position mod 3); batch sizes `[128]×39 + [8]`; epoch-order hashes; token counts `13,727,322 / 13,608,760 / 13,600,910`; every token consumed; input SHA-256; no extra input files. It takes a few minutes and writes `verification_summary.json` into the bundle.

## D. Compile-only preflight (no party process)

```bash
scripts/run_secure_ff_matched.sh compile $EV/compile_only_full_$(date +%Y%m%d_%H%M%S) full
```

Equivalent to `cd $MP_SPDZ_ROOT && python3 compile.py -M -E ring ff_matched`. Reference result of the assistant's compile-only check (not the training run): exit 0, 36.1 s, peak RSS 744,624 KB (`$EV/compile_only_full/`). Compiler "rounds" printed as `inf` are not runtime counters.

### D2. (recommended) mini rehearsal under 3-party MPC

Several code paths (§9 of `secure_ff_matched_design.md`) have only been executed in a plaintext emulator. A 20/10/10 build exercises all of them in minutes:

```bash
~/venvs/mp-spdz-ml/bin/python scripts/prepare_secure_ff_matched.py --seed 42 --profile mini --output-dir $EV/rehearsal_mini_seed42   # exists already
~/venvs/mp-spdz-ml/bin/python scripts/verify/verify_secure_ff_matched_inputs.py $EV/rehearsal_mini_seed42 --write-summary          # done already
SECURE_FF_CONFIRM_RUN=yes scripts/run_secure_ff_matched.sh run $EV/rehearsal_mini_seed42 $EV/rehearsal_mini_run_$(date +%Y%m%d_%H%M%S) mini
python3 scripts/verify/verify_secure_ff_matched.py --run-dir <that run dir> --bundle $EV/rehearsal_mini_seed42 --profile mini
```

(No `--bands` for mini; H01–H13 must pass. The mini weighted losses of the plaintext emulation were 9.73–9.78 / 7.65 / 10.33 / 10.24–10.25 — see `emulation_mini_seed42/` — for orientation only.)

## E. Manual full MPC execution

```bash
RUN=$EV/seed42_run_$(date +%Y%m%d_%H%M%S)          # unique directory; the runner refuses an existing one
SECURE_FF_CONFIRM_RUN=yes scripts/run_secure_ff_matched.sh run $EV/seed42 $RUN full 2>&1 | tee $RUN.console.log
```

(Use `nohup … &` / `tmux` if the run is long; the run duration is unknown.)

What the runner does (`command.txt` in `$RUN` records it verbatim):

* program basename `ff_matched`, full profile (no program argument);
* compile: `env -u DEBUG python3 compile.py -M -E ring ff_matched` in `$MP_SPDZ_ROOT` (timed with `/usr/bin/time`, `compile_time.txt`);
* run: `env -u DEBUG prefix='/usr/bin/time -f %M -a -o $RUN/rss_kb.txt' Scripts/ring.sh ff_matched -IF $EV/seed42/Input` — exactly the run half of `compile-run.py -M -E ring` (`Scripts/ring.sh` starts the three `replicated-ring-party.x` processes on localhost); external wall time → `run_time.txt`;
* inputs via `-IF` from the verified bundle only; `Player-Data/Input-P*-0` is untouched; manifests of `Player-Data` (names, sizes, mtimes only) before/after;
* artefacts: `command.txt` (source and input SHA-256, schedule), `compile_*.log`, `run_stdout.log` (party 0: opened values, `Stopped timer …`, `Time =`, `Data sent =`, `Global data sent =`), `run_stderr.log`, `party{0,1,2}.log`, `rss_kb.txt` (one peak-RSS line per party process), `run_time.txt`.

Expected opened lines in `run_stdout.log` (and nothing else beginning with `FFM.`): one `FFM.config` pair; ten `FFM.train layer=L epoch=E weighted_loss=…`; five `FFM.val epoch=E correct=… total=1000`; `FFM.best epoch=… val_correct=…`; `FFM.test correct=… total=1000`; `FFM.failures count=0`; **`FFM.done`** (completion marker). `weighted_loss` = Σ_b loss_b·B_b/8, so the per-sample local loss is `weighted_loss · 8 / 5000` (Plain FF seed 42 layer-1 epoch 1: local loss 1.4545 ↔ weighted_loss ≈ 909).

## F. Post-run verification and tables

```bash
python3 scripts/verify/verify_secure_ff_matched.py --run-dir $RUN --bundle $EV/seed42 \
        --bands $EV/reference/tolerance_bands_seed42.json
python3 scripts/build_secure_ff_comparison_table.py --measured $RUN/secure_ff_measured.json --out $RUN/comparison_table.md
```

* Hard checks H01–H13: exit statuses, `FFM.done`, program/input hashes of the run = bundle metadata = repository source, approved `FFM.*` vocabulary only, the ten layer-epoch lines in order, losses finite, validation lines, secret checkpoint selection = the strict-improvement rule applied to the opened counts, test size, zero sampler failures, and H13: the three protected `Player-Data/Input-P{0,1,2}-0` files exist before and after with identical size and mtime. H13 reads `protected_inputs_{before,after}.json` (written by the runner via `scripts/protected_inputs_manifest.py`; `os.stat` only) and, for older run directories, parses the legacy `player_data_manifest_*.txt` **field by field** (never as padded text lines: `ls` re-pads every line when any file gains a digit, which caused a false H13 failure of the first full run — see `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/audit_trail/`). Runtime dumps (`Memory-*`), directory totals and other entries cannot fail H13; they are listed for information. Evidence limit: existence/size/mtime, no content hash.
* Band checks: each opened loss / count against the bands pre-registered from 20 plaintext emulator replicates (`$EV/reference/tolerance_bands_seed42.json`; rule mean ± max(5 sd, floor)). A band failure is reported as FAIL for investigation; **do not widen the bands after the run**.
* `secure_ff_measured.json`: MP-SPDZ `Time` (includes preprocessing), party-0 data/rounds, global data, per-phase time/communication from cumulative timer deltas (layer-1 epochs, layer-2 epochs, validation, test), external wall time, per-party peak RSS, per-epoch losses/accuracies, `selected_checkpoint` (the `FFM.best` epoch and its validation accuracy), `last_epoch_validation` (informational) and any MP-SPDZ log warnings. The comparison table reports the **selected-checkpoint** validation accuracy, never the last epoch's. Compile time is separate. Do not multiply party-0 data by three (the global total is reported separately); compiler-estimated rounds are not runtime rounds.
* Keep the whole `$RUN` directory and `verification.txt`; add the SHA-256 of `run_stdout.log` to your notes. For the thesis comparison use `$EV/comparison/comparison_manifest.json` (Track C fields `secure_ff_measured`) and `docs/reports/secure_ff_comparison_plan.md`.

Further seeds (43–46): prepare and verify the bundle (B, C), then repeat E–F with `seed43` etc.; use `$EV/reference/tolerance_bands_seed43.json`. Fresh protocol randomness is used for the negatives in every run.


## Addendum 2026-12-01: co-design variants A and B

Variants A (`ff_codesign_base`, lr 0.03) and B (`ff_codesign_fixednorm`) have their own runner (`scripts/run_secure_ff_codesign.sh`), verifier (`scripts/verify/verify_secure_ff_codesign.py`) and bands; this document and the M0 tooling above are unchanged and still describe M0 only. Procedure, validation evidence and the manual full-run commands are in `docs/reports/secure_ff_codesign_readiness.md`.
