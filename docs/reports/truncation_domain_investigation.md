# Truncation-domain investigation (Stage B)

Date: 2026-12-01 · Branch `experiment/secure-validation-and-fairness` · Written for: the thesis author.
Scope: source analysis of the pinned MP-SPDZ (v0.4.4, commit `113c4e47dd94bca9ecab029d2f0abe649bea5c52`), plus small SYNTHETIC numerical MPC tests (Rep3 Ring, 3 local parties, `-M -E ring`, `sfix(16,31)`). No MNIST data, no input bundle, no `Player-Data`, no full-size run, no existing file modified. **Status: MITIGATED-BUT-REQUIRES-QUALIFICATION is not yet justified; see §8 — the issue is understood and quantified, not resolved.**

## 1. The two warnings (exact text and origin)

| | Text | Origin (pinned source) |
|---|---|---|
| W1 | "The computation domain is too small for low-round truncation; it would need to have at least 103 bits." | `Processor/Machine.hpp:791` (`suggest_optimizations`, **run time**, stderr of party 0). Condition: `sint::clear::n_bits() (64) < max_trunc_size`. `max_trunc_size` is raised by `Machine::gap_warning(k)` (`Machine.hpp:821`), called from `TruncPrTupleWithGap` (`Processor/TruncPrTuple.h:115`) with `min_size = k + trunc_error` (default `trunc_error` = 40, the statistical security parameter) whenever `min_size > 64` ("small gap"). Not printed at compile time. |
| W2 | "WARNING: Probabilistic truncation leaks some information, see https://eprint.iacr.org/2024/1127 for discussion. Use 'sfix.round_nearest = True' to deactivate this for fixed-point operations." | `Compiler/program.py:726` (`trunc_pr_warning`), **compile time**, emitted when the ring-protocol probabilistic-truncation path `TruncPrRing` (`Compiler/floatingpoint.py`) is used. **I did not find W2 in the existing M0/A/B compile logs** (grep of `compile_stdout.log`: no "leaks"); whether our compile path triggers it needs a direct check (§7). |

Which truncations: the compiler (`Compiler/non_linear.py:trunc_pr`, `compilerLib.py:375`) sets `use_trunc_pr = True` for `-E ring`, so all `sfix` products use the `TRUNC_PR` instruction; Rep3 executes it in `Protocols/Replicated.hpp:trunc_pr` (code comment: "use https://eprint.iacr.org/2018/403"). With k + 40 > 64 every one of our truncations takes the **small-gap branch** (the big-gap branch needs k ≤ 24).

## 2. Where the 103 comes from (compile probe, E-T1)

`scripts/validation/trunc_compile_probe.py` compiles a program with the unchanged pinned compiler while counting every `TRUNC_PR (k, m)` (`results/validation/truncation/TRUNC-INV-v1_compile_probe_20261201_163207/probe_*.json`, flags `-M -E ring`):

| Operation | TRUNC_PR (k,m) emitted | max k | k + 40 |
|---|---|---:|---:|
| `*`, dot, matmul, public-constant product, ReLU mask | (47,16) only | 47 | **87** |
| `1/x` | (47,16) (62,32) (63,16) (63,30) (63,32) | 63 | **103** |
| `sqrt`, `rsqrt_newton`, `log`, `softplus`, softmax | adds (46,15) (32,1) (45,14) (33,16) | 63 | 103 |
| `exp2` | (33,16) (47,16) (60,29) (62,13) | 62 | 102 |

So W1's "103" is produced by the **division** (and sqrt/log) building blocks; even a program with only multiplications would warn (87 bits). No operation has k ≤ 24, i.e. **no truncation in our programs uses the cheap big-gap protocol**.

## 3. Empirical behaviour of the truncation (E-T2: `TRUNC-INV-v1_numeric_default_20261201_163835`, `…_rn_20261201_164247`)

Program `mpc/programs/validation/trunc_numeric.mpc` (sha256 `5bb7104f…`), deterministic synthetic inputs `scripts/validation/trunc_vectors.py` (seed 20261201), results revealed as raw integers and compared with exact references (`trunc_analyze.py`, JSON in each run dir). Compile 252 s / 4.1 GB (default), 335 s (rn); run 0.8 s / 2.1 s.

* **In-range accuracy (default probabilistic truncation):** products max |error| 0.97 ulp (ulp = 2^-16), mean error −0.02 ulp (unbiased), repeated identical product 0.579 ulp, half-ulp case rounds up/down ≈ 50/50, sub-ulp product → 0. Dot products and a 16×64×16 matmul ≤ 0.9 ulp. Goodness-like sum of squares of 128 values up to 22 (result 18,425, above the nominal range) 0.12 ulp. 200-step multiplication chains drift by up to 17.7 ulp (relative 4·10⁻⁵). Non-linear blocks (absolute error): `1/x` ≤ 1.9 ulp, `rsqrt_newton` ≤ 1.1 ulp, `exp(−x)` ≤ 1.4 ulp, softplus ≤ 3.6 ulp, `l2_normalize_rows_v1` ≤ 1.8 ulp; the **built-in `sqrt` is poor** (relative error up to 12 % on [0.08, 88]; ≤ 0.27 % on [1,130]) — the programs use it only through `rsqrt_newton`, whose result is accurate (1.2·10⁻⁴).
* **Range:** MP-SPDZ rejects constants outside **[−16384, 16384) = ±2¹⁴** at compile time (`Compiler/types.py`, `int_rep`: "Value out of fixed-point range"). Results of products/sums above 2¹⁴ are still computed correctly in the ring until the pre-truncation value reaches the ring boundary, but the *reveal/print* of such values gives `NaN` (this is the `goodness_dots` NaN of OPBENCH: the check value Σg² ≈ 4.7·10⁵ was out of the representable range; **the operator was fine** — so my audit report's "2¹⁵" should read **2¹⁴**, and the mechanism is the reveal conversion, not an arithmetic failure).
* **Catastrophic failures exist and are probabilistic.** Same large product repeated 4096× (2048 positive, 2048 negative):

| value of product | pre-truncation raw ≈ | failures observed | predicted by P = \|raw\|/2⁶⁴ |
|---|---|---:|---:|
| 10², 10⁴, 10⁶ | 2³⁹ … 2⁵² | 0 / 4096 each | 0.0000 … 0.4 expected at 10⁶ ≈ 1 (observed 0) |
| 10⁸ | 2⁵⁸·⁶ | **95 / 4096** | 95.4 |
| 2.68·10⁸ | 2⁵⁹·⁹ | **239 / 4096** | ≈ 256 (σ ≈ 15) |

Each failure has an error of exactly **+2³² in real value** (2⁴⁸ ulp) — a wrap-around, not noise. A dot product with true value 2.2·10⁹ failed in one run (P≈0.51) and passed in another; 4·10⁹ and 10¹⁰ failed. **Model (empirical, two magnitudes + ring tests, consistent with the standard analysis of probabilistic truncation): failure probability per truncation ≈ |value|·2³²/2⁶⁴ = |value|/2³².** I did not derive this from the protocol text.
* **`sfix.round_nearest = True`:** in range no failure and error ≤ 0.5 ulp (more accurate); but the exact truncation has a **hard range limit**: all negative products ≥ 10⁶ (|raw| > 2⁴⁷) failed deterministically (2048/4096). Values ≤ 10⁴ were exact. Cost per multiplication batch (same program, timers): **4.4× bytes and 5.7× rounds** (e.g. 0.0082 → 0.0363 MB, 3 → 17 rounds); non-linear blocks 2.0–3.6× bytes, 2.7–4.9× rounds. Stress mix (below): 2.17× bytes, 3.4× rounds, 2.05× time.
* **Stress test, non-linear blocks (E-T3):** `mpc/programs/validation/trunc_stress.mpc` (sha `f3bff767…`; helpers executed from `ff_matched.mpc` text), 11 operations × 16,384 uniformly random secret inputs each (≈180 k samples), default `…_stress_default_N16384_20261201_164856` and rn `…_stress_rn_N16384_20261201_165109`: **0 failures in both**; worst absolute errors: `rsqrt_small` 6.8·10⁻⁴, built-in `sqrt` 0.042, all others ≤ 7.2·10⁻⁵. This bounds the per-sample failure probability of these blocks at about 2·10⁻⁵ (95 %, rule of three) — it does **not** show it is zero.

## 4. Real value ranges in the training workloads (E-T4, plaintext only)

`scripts/validation/trunc_range_profile.py` replays variant B (folded, seed 42, full profile) in float with hooks on the reference's layer forward and gradient functions (`results/validation/truncation/TRUNC-INV-v1_range_profile/profile_B.json`; plaintext, not MPC): layer pre-activations z: n = 34,560,000, mean |z| = **0.128**, max **1.23**; local dW: mean 0.0012, max 0.18; goodness: mean 1.98, max 5.7. Compile summary of the B full run: **122,240,784 probabilistic truncations per run**; (A, M0: the compile summary prints `inf`, count not available; Secure BP: not profiled here). The analytic count of forward + gradient products (≈ 34.6 M + 2 × 23.3 M) accounts for ≈ 81 M of the 122 M.

Expected number of catastrophic truncation failures in one full B run ≈ Σ|value| / 2³²:
* forward activations + weight-update products (profiled): (34.56 M × 0.128 + 46.7 M × 0.0012) / 4.295·10⁹ = **1.0·10⁻³**;
* remaining ≈ 41 M truncations (norm-free scalings, one-hots, goodness, softplus/sigmoid, inference arithmetic; magnitudes NOT profiled): ≤ 0.012 if |v| ≤ 1.23, ≤ 0.054 if |v| ≤ 5.7.

→ **≈ 0.1 % to ≈ 5 % probability of at least one wrap-around error per full run (B)** under the empirical model. A single wrap-around changes one value by 2³² = 4.3·10⁹ and would typically show as a non-finite or exploding loss; the verifier's finite-loss and band checks passed in all of M0, A, B, and the Seed-42 Secure BP run had sane losses, which is consistent with, but does not prove, that none occurred (those logs do not reveal individual values). This is also why the 2⁻⁴⁰ target of the warning matters: reaching ≤ 2⁻⁴⁰ per truncation would need |raw| ≤ 2²⁴, i.e. |value| ≤ 2⁻⁸ — our typical values (0.13) give ≈ 2⁻³⁵ per truncation.

## 5. Separation of questions

1. **Numerical accuracy:** in range, products/dots ≤ 1 ulp, unbiased; non-linear blocks ≤ ~4 ulp absolute; chain drift small. **Fine** (with the weak built-in `sqrt` only used inside `rsqrt_newton`).
2. **Correctness under overflow:** values beyond ±2¹⁴ cannot be constructed or printed; sums beyond ring bounds wrap; no overflow detected in profiled FF values (max 5.7).
3. **Statistical failure:** real, proportional to magnitude (§3), small for our magnitudes but **not** at the 2⁻⁴⁰ level the warning refers to.
4. **Protocol security:** W1 is about correctness probability, not about leakage. W2 (leakage): the cited paper is eprint 2024/1127, "Curl: Private LLMs through Wavelet-Encoded Look-Up Tables" (Santos et al.); its abstract (the only part I read, via a web fetch) states that the authors **prove the security of widely used probabilistic truncation protocols in the stand-alone model**; it does not describe a leak in the abstract. The compiler's wording ("leaks some information", "see … for discussion") therefore refers to something in the paper body (likely composition/leakage subtleties) that I have **not** read. **Unresolved; I make no security statement about it beyond "semi-honest Rep3 with probabilistic truncation, leakage question open".**
5. **Cost:** exact (round-nearest) truncation 4.4× bytes / 5.7× rounds per multiplication; too expensive to apply to the main programs as is.

## 6. Candidate solutions

| Option | Source change | Numerics | Protocol/security | Compiler support | Cost | Rep3 Ring |
|---|---|---|---|---|---|---|
| Keep default, document | none | as §3 | semi-honest, statistical wrap-around ≈ 0.1–5 %/run (B), leakage question open | — | baseline | yes |
| `sfix.round_nearest = True` | one line | ≤ 0.5 ulp, but hard range |raw| < 2⁴⁷ (value < 2¹⁵) | exact truncation; removes the compiler's W2 trigger | yes | **×4.4 bytes, ×5.7 rounds** per multiplication (measured); ~×2 on mixed non-linear stress | yes |
| Smaller value range / more fractional margin (reduce k) | restructure | lower k reduces nothing: failure ∝ |value|, not k | — | partial | — | yes; helps only by keeping |value| small (already ≈ 0.13) |
| Wider ring (e.g. 128-bit) | `-R 128`, rebuild VM | removes the issue (k + 40 ≤ 128) | same protocol, larger ring | Rep3 ring supports 64/72/128 (check build `replicated-ring-party.x` vs `replicated-rep3-ring-128`) — **not tested** | communication ≈ ×2 | needs a rebuilt/other binary |
| Prime-field Rep3 / other protocol | redesign | — | different protocol | — | — | out of scope |

## 7. Not done / open

* No direct check of whether our compile path emits W2 (it did not appear in the existing logs); a one-line check on the probe programs would settle it.
* eprint 2024/1127 body not read (only the abstract); the leakage statement is therefore not assessed.
* Failure probability model not derived from the protocol; validated at two magnitudes (95/95.4, 239/≈256) and by ring-boundary tests.
* Magnitudes of ≈ 41 M of B's 122 M truncations and of A/M0/BP truncations are not profiled; A/M0 counts unavailable (`inf`).
* No larger stress runs than 16,384 samples per op; no test of the exact divisor/norm paths at the extreme of the program ranges.
* No mini/smoke pipeline test was needed for this stage and none was run.

## 8. Status and recommendation

**Status: understood and quantified, NOT resolved.** The warning reflects a real, quantifiable statistical-correctness risk of the probabilistic truncation (failure ∝ |value|/2³²), which is small but not negligible per full run for our value magnitudes; it is not a statement about confidentiality. Recommendation (no change to the main implementation proposed or made): (1) report results as "Rep3 Ring, 64-bit, probabilistic truncation, expected wrap-around probability ≈ 0.1–5 % per run (empirical model)"; (2) before any claim of numerical validation, read the paper body for W2 and profile the remaining truncations (BP included); (3) decide with the author whether a bounded experiment with a 128-bit ring or `round_nearest` on a *mini* program is wanted — `round_nearest` is not recommended for the main programs on cost grounds.

## 9. Evidence and reproduction

| ID | Path | Contents |
|---|---|---|
| T1 | `results/validation/truncation/TRUNC-INV-v1_compile_probe_20261201_163207/` | `probe_<op>.json`, compile logs |
| T2 | `…_numeric_default_20261201_163835/`, `…_numeric_rn_20261201_164247/` | `command.txt` (hashes, flags), logs, `analysis.json` |
| T2-prelim | `…_numeric_*_1633…`–`…_1637…`, `…_163541` | preliminary/superseded runs (smaller vector set; `…163541` failed to compile because a constant exceeded ±2¹⁴ — kept as evidence of the range rule) |
| T3 | `…_stress_default_N16384_20261201_164856/`, `…_stress_rn_N16384_20261201_165109/` | stress logs, `analysis.json` |
| T4 | `…_range_profile/` | `profile_A.json`(A run also executed), `profile_B.json` |

Source hashes (sha256 prefixes): `trunc_numeric.mpc 5bb7104f`, `trunc_probe.mpc 9b36c327`, `trunc_stress.mpc f3bff767`, `trunc_vectors.py f6dd7eb8`, `trunc_analyze.py 2adc26de`, `trunc_compile_probe.py 258a5516`, `trunc_range_profile.py 6304a9ac`, `trunc_stress_analyze.py 64cee331`, `run_trunc_numeric.sh e195ace2`, `run_trunc_stress.sh 39313282`. Commands: `env -u DEBUG python3 compile.py -M -E ring trunc_numeric [rn]`; `env -u DEBUG Scripts/ring.sh trunc_numeric[-rn]`; stress: `… trunc_stress 16384 [rn]`, `Scripts/ring.sh trunc_stress-16384[-rn]`. Programs were copied into `~/MP-SPDZ/Programs/Source/` (new files only). Tests: `tests/test_trunc_validation.py` (4, pass; static).
