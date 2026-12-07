# Comparison limitations and open issues

Date: 2026-12-01 · Written for: the thesis author; section 4 is the list to disclose at the seminar. Companion to `secure_bp_vs_ff_comparison.md` and `forward_forward_experimental_progression.md`. The implementation, configuration, input bundles and historical results are frozen and were not changed.

## 1. Valid vs descriptive comparisons

| Comparison | Valid? | Why |
|---|---|---|
| Original FF → Higher-LR FF | **Valid** for the secure FF line (single run each) | same program except step-size constants; same bundle; bytes/rounds identical; plaintext 5-seed result agrees in sign and size. Runtime not usable (+14.6 % for identical work) |
| Higher-LR FF → Public-Scaling FF | **Valid with qualifications** | differ only by the normalisation and its required reparametrisation; bytes and rounds are deterministic; accuracy difference not significant; time uncertain; it is a different model, not an equivalent implementation |
| Original FF → Public-Scaling FF | **Descriptive** (two changes at once) | no attribution possible |
| Secure BP vs any Secure FF | **Descriptive only** | different workload (200 vs 400 updates; 25,000 vs 100,000 presentations; FF also runs ten-candidate validation sweeps), learning rates, heads, compiler flags (`-l`), input bundles, dates; one run each |
| Secure vs plaintext | Accuracy: valid within sampling noise (seed 42). Cost "overhead": **not valid** (different timing boundaries, preprocessing, runtimes) |
| Any statement of statistical significance | **Not available** | one seed (42) and one run per configuration |

## 2. Measurement limitations

* **Memory is not comparable between BP and FF.** BP: 768,248 KB = the maximum resident set over the children of the `compile-run.py` wrapper (`/usr/bin/time -v` around the wrapper; includes the compiler and one party process at most at a time, not a per-party figure). FF: `/usr/bin/time` per party process (`rss_kb.txt`, three values per run). A sum or maximum of different quantities is not a common metric, and no synchronised aggregate over the three parties was recorded for any run. Between the three FF runs the instrumentation is identical, so FF–FF memory comparison is valid (≈240 MiB vs ≈195.5 MiB per party). No new instrumentation was added.
* **Wall time.** BP wall (948.4 s) includes compilation; FF wall (254.07 / 296.56 / 202.29 s) is the run only. Compile time is not separately recorded for BP.
* **"MP-SPDZ time"** is party-0's program timer and includes live preprocessing; it is not an online-only time (preprocessing cannot be separated for Rep3 Ring in this build).
* **Timing variance.** The only direct estimate is Original FF vs Higher-LR FF: +14.6 % at identical communication and rounds. Time ratios from single runs should be read with at least that uncertainty. Bytes and rounds are protocol-determined and do not have this problem.
* **All runs are local:** three processes on one WSL2 host (loopback). No LAN/WAN run exists, so nothing here says how bytes vs rounds trade off on a real network.

## 3. Evidence limitations

* Secure BP's raw log and input bundle live outside the repository (`~/secure-bp-runs/…`); the repository holds a transcribed record (`docs/experimental-results/secure-bp-full-run/`). The raw log was read for this report and every BP number above matches it.
* The BP and FF input bundles are different files built from the same split; equivalence is checked by `data_equivalence_manifest.json` (`all_pass: true`), not by identical bytes.
* The plaintext Benchmark-v1 metadata records source hashes (`bp.py 69efb600…`, `ff.py ba6dad28…`, `benchmark.py f4a87f88…`) that differ from the current sources; the stored plaintext results are therefore not verified as reproducible from the current code (not re-run).
* The Public-Scaling FF run directory is untracked in git (nothing was committed in this task).
* The OPBENCH-v2 operator benchmark uses synthetic data; it supports the attribution of the savings but is not an MNIST training result.
* Statistics: one seed, one run per configuration; no repeated secure runs.

## 4. Open issues to disclose at the seminar

1. **Truncation warning — unresolved validation issue.** Every secure run (BP, Original, Higher-LR, Public-Scaling FF) prints "The computation domain is too small for low-round truncation; it would need to have at least 103 bits." The implementation (64-bit ring, `sfix(16,31)`, default probabilistic truncation) was left unchanged. The small synthetic tests in `truncation_domain_investigation.md` show that the truncation can fail catastrophically with a probability that grows with the truncated value, and that its numerical error is ≈1 ulp or less in the tested ranges. The per-run failure estimate given there (≈0.1–5 % for one FF run) rests on unvalidated assumptions (an empirical failure model tested at two magnitudes; unprofiled magnitudes for about a third of the truncations) and **must not be quoted as a project result.** Consequently the secure results cannot be described as fully numerically validated; no claim of correctness beyond "the runs completed, losses were finite and accuracies agree with plaintext within noise" is made.
2. **Truncation leakage question.** The MP-SPDZ compiler can print a second notice that probabilistic truncation "leaks some information" (citing eprint 2024/1127); it does not appear in the existing compile logs, and the cited paper's abstract states that the authors prove such truncation secure in the stand-alone model. The body of the paper was not read, so no leakage statement is made either way.
3. **Single seed, single run.** No variance, no confidence intervals, no significance.
4. **BP and FF are not matched** (workload, learning rate, flags, evaluation). No efficiency ranking of BP and FF can be derived.
5. **Public scaling is a different model**, not a cheaper way of computing the same normalisation; its accuracy equivalence is not demonstrated beyond "no loss observed".
6. **Security scope:** semi-honest, honest-majority, three parties on one host; not malicious security, not WAN, not side-channel resistant. The opened aggregates (per-epoch loss sums, validation counts, selected epoch, test count, sampler-failure count) are an experimental-protocol choice whose cumulative leakage is not formally bounded.
7. **Scope of the project description.** Only BP and FF are implemented; SNNs, STDP, gating/attention and predictive coding are not (future work).
8. **Evidence-hygiene items:** the plaintext hash drift, the external BP log, and the untracked Public-Scaling run directory (above).
9. **A statement in the earlier audit report** (`complete_project_audit_and_results.md`) gives the `sfix(16,31)` representable range as ±2¹⁵; the compiler's own check shows [−2¹⁴, 2¹⁴) (`Compiler/types.py`), and the OPBENCH `goodness_dots` NaN is a reveal/print effect on an out-of-range check value, not an operator error. That file was left unchanged under the freeze; this note supersedes it.

## 5. Not done, by design (frozen scope)

No existing `.mpc` source, configuration, input bundle or result was modified; no full-size run, extra seed, recompilation of existing programs, protocol/ring/precision change, `round_nearest`, or memory-instrumentation change in the main runner was made; nothing was committed or pushed. (The earlier Stage-B truncation study added only new synthetic test programs, scripts and result directories under `mpc/programs/validation/`, `scripts/validation/`, `results/validation/`.)
