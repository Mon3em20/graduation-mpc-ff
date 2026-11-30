# Audit trail: H13 verifier fix and selected-checkpoint table fix (2026-11-24)

No experiment, compilation, emulation or MPC process was started for this change. Only derived artefacts of the two
saved runs were regenerated; raw logs and measurements were not touched.

## Runs concerned

* Full seed-42 run: `../../seed42_run_20261122_212319`
* Mini rehearsal run: `../../rehearsal_mini_run_20261122_212103`

## Preserved originals (`original/`, SHA-256 in `original_SHA256.txt`)

For each run: `verification.txt`, `verification.json`, `secure_ff_measured.json`, both `player_data_manifest_*.txt`;
for the full run also `comparison_table.md`. Raw evidence hashes before the change are in
`raw_evidence_SHA256_before_changes.txt`; `sha256sum -c` on it still reports OK for every file (logs, `command.txt`,
`rss_kb.txt`, `run_time.txt`, `compile_time.txt`).

## 1. H13 false failure

| | Original verifier | Corrected verifier |
|---|---|---|
| Full run | `[FAIL] H13`, hard 12/13, bands 17/17 | `[PASS] H13`, hard 13/13, bands 17/17 |
| Mini run | `[PASS] H13`, hard 13/13 | `[PASS] H13`, hard 13/13 |

**Root cause.** The legacy manifests are `ls -la --time-style=full-iso` listings. `ls` right-aligns the size column to the widest size in the
directory. During the full run `Memory-RR-P{0,1,2}` grew from 7,829,822 bytes (7 digits) to 17,301,535 bytes (8 digits), so **every line of the
after-listing gained one padding space**. The old check compared whole lines, so every line of the listing (37 of 37,
including the three untouched inputs) differed and was reported as changed (the stored `changed_entries_expected_runtime_dumps` list contained
`Input-P0-0`, `Input-P1-0`, `Input-P2-0`, `.`, `..`, `total` values and every other file). In the mini run the widest size in the directory stayed at 7 digits (`Input-P0-0` = 2,534,764; `Memory-RR` went 655,388 -> 7,829,822),
so the padding did not change and the same code passed by accident. Parsed field by field, the full-run manifests show:

| Protected file | size before = after | mtime before = after |
|---|---:|---|
| Input-P0-0 | 2,534,764 | 2026-11-13 12:01:36.327219785 +0100 |
| Input-P1-0 | 24,920 | 2026-11-13 12:01:36.335219782 +0100 |
| Input-P2-0 | 27,540 | 2026-11-13 12:01:36.343219780 +0100 |

Only `Memory-B-P{0,1,2}` and `Memory-RR-P{0,1,2}` (MP-SPDZ runtime dumps) changed. The full run's *before* manifest is byte-identical
to the mini run's *after* manifest (SHA-256 `a15971ce…`), i.e. nothing changed between the two runs.

**Fix.** `scripts/verify/verify_secure_ff_matched.py`: `parse_ls_manifest` (field-wise), `check_protected_inputs` (existence, size, mtime of the three
files only; a missing or changed file fails; other entries and directory totals are listed informationally), preference for the new structured
`protected_inputs_{before,after}.json` (`scripts/protected_inputs_manifest.py`, written by `scripts/run_secure_ff_matched.sh` for future runs).
Limitation: existence/size/mtime only, no content hash (file contents are never read).

## 2. Selected-checkpoint accuracy in the comparison table

The original table showed 58.1 % (the last layer-2 epoch, 581/1000) as Secure FF validation accuracy. The program's `FFM.best epoch=1 val_correct=608`
(verified by H10 against the opened counts) selects epoch 1: **60.8 %**, test 60.9 %. The corrected builder takes the selected checkpoint from the
verified `selected_checkpoint` field, shows the last epoch as a separate informational row, parses the Secure BP figures from their source log
instead of constants, and states scope differences (wall-clock, RSS, compile flags).

## 3. What changed in the derived data

`secure_ff_measured.json`: no existing key changed; keys added: `selected_checkpoint`, `last_epoch_validation`, `peak_rss_scope`.
`verification.*`: only the H13 verdict of the full run changed. `comparison_table.md`: regenerated. Corrected copies are in `corrected/`.
