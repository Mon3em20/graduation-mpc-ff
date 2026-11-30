# README audit (2026-11-24)

Scope: every project-owned README in the repository, reviewed against the final project state after the H13 verifier correction, the
selected-checkpoint table correction and the documentation updates. Method: `find . -type f ( -iname README -o -iname README.md -o -iname README.txt )`
(excluding `.git`, virtual environments, caches and dependencies outside the repository), then a manual review and a script that resolves every
relative Markdown link. Raw logs, input bundles and measured data were not modified.

## Discovered README files

| README | Needed update? | Outcome |
|---|---|---|
| [`README.md`](../../README.md) (root) | **Yes** | Updated (details below) |
| [`mpc/README.md`](../../mpc/README.md) | **Yes** | Updated |
| [`docs/experimental-results/secure-bp-full-run/README.md`](../experimental-results/secure-bp-full-run/README.md) | No | Reviewed, unchanged |
| `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/emulation_mini_seed42/README.txt` | No | Reviewed, unchanged (evidence directory note) |

No other project-owned README exists (checked recursively; `__pycache__` and `.git` excluded).

## Changes to the root `README.md` and why

1. **Project overview rewritten.** It still said Secure FF was future work and that the matched Secure BP execution was pending. Both statements were stale: the Secure BP
   matrix run (2026-11-15) and the Secure FF mini and full seed-42 runs (2026-11-22) exist. The new overview states that all secure results are single runs of one seed.
2. **New "four tracks" status table** (Plain BP, Plain FF, Secure BP, Secure FF) with the measured seed-42 values and links to their evidence. Values were confirmed against
   `docs/experimental-results/secure-bp-full-run/results.csv`, the Secure BP full-run log, `results/baselines/ff.csv` and `secure_ff_measured.json`; Secure FF validation accuracy is the
   **selected-checkpoint** value (60.8 %), not the last-epoch value (58.1 %). The qualification "not an equal-work comparison" is attached to the table.
3. **Secure BP bullet corrected** (`bp_matched.mpc` scalar program is verified but too slow; `bp_matched_matrix.mpc` is the executed program) instead of "execution and
   measurement remain pending".
4. **Secure FF section** changed from "prepared, NOT yet run" to the actual status ladder: implemented, input-verified, compile-checked, unit-tested, executed manually in MPC
   (mini and full, seed 42), post-run verification (hard 13/13, bands 17/17), the H13 false failure and its correction, measured values with single-run qualifications, and an explicit
   "Not done" list.
5. **Experimental outputs / repository layout / safe-command sections added**, separating commands that start nothing (tests with `MP_SPDZ_ROOT` unset, input preparation and
   verification, post-run verification of saved runs) from the deliberate manual MPC steps.
6. **Stage C status** reworded: single-seed full run done; seeds 43–46, repetitions and BP-versus-FF analysis outstanding, so Stage C is not declared complete.
7. **Known limitations and postponed work** section added (single run, scope/compile-flag differences between the Secure BP and Secure FF runs, MP-SPDZ truncation-domain warning in both logs,
   metadata-only H13 evidence, postponed research phase).

## Change to `mpc/README.md`

Added the executed `bp_matched_matrix.mpc` and clarified `bp_matched.mpc`; added a "Secure Forward-Forward programs" section listing the four FF stages, the `full`/`mini` profiles of
`ff_matched.mpc`, its disclosure policy and the runner/preparation scripts. Previously the file described no FF program.

## Reviewed and left unchanged

* `docs/experimental-results/secure-bp-full-run/README.md`: an accurate evidence record of the Secure BP run (what was verified, what is not established, how to reproduce); it makes no Secure FF claim and
  its statements agree with the readiness report and with the comparison table's Secure BP column.
* `emulation_mini_seed42/README.txt`: states that the emulation was a plaintext logic check, not an MPC run; it is part of raw evidence and must not be edited.

## Related documents updated for consistency (not READMEs)

`docs/design.md` (Stage C paragraph said "Secure FF is not implemented"), `docs/decisions.md` (Secure FF row updated; Secure BP matched row added), `docs/reports/progress.md`
(historical 2026-11-03 snapshot kept verbatim, with a superseded-by notice), `docs/reports/secure_ff_matched_design.md`, `docs/reports/secure_ff_manual_run.md`,
`docs/reports/secure_ff_comparison_plan.md`. New: `docs/reports/secure_ff_implementation_readiness.md` (the consolidated status; all README status statements were written to agree with it).

## Link check

Executed with a small script that resolves every relative Markdown link (external URLs not fetched):

* the three Markdown READMEs (root, `mpc/`, Secure BP evidence) plus every `docs/reports/*.md`, `docs/design.md`, `docs/decisions.md` and `docs/secure_ff_tiny_design.md`:
  64 relative links in 28 files;
* the only link broken by this work was `README.md -> docs/reports/readme_audit.md` before this file existed; it now resolves;
* two **pre-existing** broken links remain in the historical `docs/reports/feasibility_audit_2026-10-27.md` (`../src/baselines/ff.py` and `../tests/test_ff_persistence.py`: wrong relative depth, and the
  second file does not exist). They were not caused by this work, belong to a dated audit record, and were left unchanged.

## Consistency check

`grep` for stale phrases (`not yet run`, `not been executed`, `none exist`, `pending until`, `not implemented`, `future work`) in the READMEs, `docs/*.md`, `docs/reports/*.md` and the config, restricted to
Secure FF / matched context: the only remaining hit outside this audit is `docs/reports/progress.md` line 73 ("Secure FF remains future work"), which is part of the 2026-11-03 historical snapshot and now carries
a superseded-by notice at the top. The pre-run `comparison/` machine-readable manifests still say `not_measured`; they are the pre-run design record, and the post-run `comparison_post_run/` manifests
reference the measured run (documented in the readiness report). The Secure FF Tiny / pre-scaling / smoke reports describe earlier stages and were not modified.

Number consistency (checked by `grep`): wherever a figure appears in more than one place, it agrees — selected validation 60.8 % (608/1000) with the last-epoch 58.1 % (581/1000) shown only as informational,
test 60.9 %, `Time` 253.451 s, global data 14,748.1 MB, per-party peak RSS 240.3 MB; Secure BP 933.263 s, 1,497.67 MB, 5,224.49 MB, 750.2 MB, validation 76.7 %, test 77.2 % — across the root README, `docs/decisions.md`,
the readiness report and the regenerated `comparison_table.md` (the README and decision log quote subsets).
