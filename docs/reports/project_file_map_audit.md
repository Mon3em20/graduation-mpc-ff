# Project File Map — inventory audit summary

Produced by static inspection (file system walk, `git ls-files`, `git status`, source reading). No MPC, compile, emulation, training or test run was started.

## Counts (derived from the generated inventory and git, not estimated)

| Quantity | Value |
|---|---|
| Project-owned files in `project_file_inventory.csv` (incl. 1 symlink) | **2844** |
| Project-owned directories (excluding `.git`, `.venv`, `__pycache__`) | 473 |
| `git ls-files` (tracked, whole repo) | 151 |
| Of inventory: tracked unmodified | 146 |
| Of inventory: tracked and modified (uncommitted) | 5 |
| Of inventory: untracked (not ignored) | 2692 |
| Of inventory: git-ignored | 1 (`.vscode/settings.json`) |
| Ignored/excluded and **not** in inventory: `.venv/` files | 25565 |
| Excluded: `__pycache__` `.pyc` files | 58 (dirs `scripts/`, `scripts/reference`, `scripts/verify`, `src/baselines`, `tests`) |
| Excluded: `.git/` internals | 921 files |
| Files excluded from detailed inspection (venv + pycache + .git) | 26544 |
| Files flagged sensitive by path/metadata (party input streams `Input-P*-0`) | 370 |
| Scripts classified (`scripts/`, incl. `reference/`, `verify/`) | 54 |
| Test modules classified | 26 |
| Source files catalogued individually: core (`mpc/programs`, `src`) | 18 |
| Config files | 13 (incl. `.gitignore`, `requirements.txt`, `.vscode/settings.json`) |
| Documentation files | 38 (incl. the 4 new map deliverables) |
| Result/evidence files (grouped by rule, one CSV row each) | 2695 |

Result files by evidence kind:

| Kind | Files |
|---|---|
| raw MPC log | 985 |
| measurement | 482 |
| input bundle | 376 |
| compile output | 325 |
| run provenance | 226 |
| input bundle metadata | 124 |
| BP/baseline artefact | 58 |
| verification | 44 |
| experiment manifest | 16 |
| reference | 10 |
| unit-test log | 9 |
| plaintext fixture | 7 |
| measured metrics | 6 |
| derived analysis | 6 |
| integrity hashes | 4 |
| derived comparison manifest | 4 |
| derived comparison table | 3 |
| emulation output | 3 |
| emulator artefact | 2 |
| input verification | 2 |
| audit documentation | 1 |
| evidence note | 1 |
| symlink | 1 |

Sum of tracked + untracked + ignored inventory rows equals total; `git ls-files` (151) = tracked (146) + modified (5) in the inventory.

## Method

- **Enumeration:** `os.walk` (symlinks not followed) over the repository root; `.git/`, `.venv/` and `__pycache__/` excluded and counted separately. `git ls-files`, `git ls-files --others --exclude-standard`, `git status --short` supply git status; anything else is `ignored`.
- **Purposes of source/config/test/doc files:** written from file headers/docstrings, `argparse` definitions, imports, `subprocess` call sites, and (for documents) their H1 titles. Where evidence was thin the text says so.
- **Relationships (`referenced_by`/`references`):** textual mention (full path, or a unique basename ≥ 8 characters, or an `import` of a module name) among non-result text files. This finds shell/doc/config invocation that import analysis would miss, but it also counts documentation mentions, so it over-approximates *use*.
- **Safety classes:** from reading each script and its helper calls (see `script_execution_safety.md`).
- **Results rows:** classified by file name and directory pattern; individual raw files were **not opened** except small provenance/audit documents (`AUDIT.md`, `README.txt`, `command.txt` names). Input streams were never read.
- **External paths** were checked with `test -e`/`ls` only (existence), never by reading contents.

## Limitations

- Results purposes are rule-based; two files in different stages with the same name receive the same description, and the `stage=` note is derived from path substrings.
- `referenced_by` is textual; a script reachable only through a manual command typed from a document shows up as documentation-referenced.
- Binary artefacts (`docs/proposal.pdf`, PNG figures, `BP-COMP-001.zip`) were catalogued by metadata; the zip's member list was read (it contains a copy of the BP-COMP-001 bundle); the PDF was not read.
- Python import-time behaviour of library modules was not exhaustively verified.
- `.vscode/settings.json` is git-ignored and editor-local; included for completeness.
- The inventory CSV records its own size at generation time; the CSV file itself is listed as a row, so its `size_bytes` may be slightly stale.

## Unknown or ambiguous items requiring owner review

1. `mpc/programs/bp/bp_train_refactored.mpc`, `bp_matched.mpc`, `bp_matched_diagnostic.mpc` and `bp_secure_template.mpc.in` are 154-line variants of one template (they differ in ~10 lines: profile constants). Which are *authoritative* versus *generated* is documented in `docs/reports/secure_bp_refactoring.md` (not re-verified here).
2. `scripts/prepare_secure_bp_diagnostic.py`, `scripts/reference/bp_matched_diagnostic_reference.py`, `scripts/verify/verify_relu.py`, `scripts/verify/compare_matrix_numerical_audit.py`, `scripts/verify/run_matrix_numerical_audit.py` have no textual reference anywhere in the repository (candidates for owner review, not for removal).
3. `results/mpc/bp/comparison_baseline/BP-COMP-001.zip` holds a copy of the `BP-COMP-001/` directory next to it; whether the zip is identical to the directory was not byte-compared.
4. The docs describe the executed Secure BP bundle and runs under `~/secure-bp-runs/` (outside the repo, exists); the repository holds only the copied evidence package `docs/experimental-results/secure-bp-full-run/`.
5. `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/emulation_mini_seed42/emu_cwd/Programs` is a symlink to `/home/abdelmonem/MP-SPDZ/Programs`; it makes tools that follow symlinks traverse the external MP-SPDZ tree.
6. Several dirs that look like duplicate evidence (`rehearsal_mini_run_*` vs `rehearsal_mini_seed42`, `comparison` vs `comparison_post_run`, `audit_trail/.../original` vs the live run dirs) are intentional per `AUDIT.md`/readiness report, but their relation was only partly verified here.
