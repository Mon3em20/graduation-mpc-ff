# Forward-Forward experimental progression (Secure FF, seed 42)

Date: 2026-12-01 · Written for: the thesis author. Numbers come from the original run logs via `scripts/reporting/extract_comparison_table.py` (CSV: `docs/reports/secure_comparison_table.csv`); nothing was re-run.

Internal labels, for traceability: Original FF = M0 (`ff_matched.mpc`), Higher-LR FF = A (`ff_codesign_base.mpc`), Public-Scaling FF = B (`ff_codesign_fixednorm.mpc`). All three: same Seed-42 input bundle (identical input hashes), same 5,000/1,000/1,000 split, 784-128-128, 400 updates, 100,000 presentations, `-M -E ring`, same checkpoint rule (best of 5 layer-2 epochs on validation, test scored once). MPC randomness (negative-label sampling, masks) is fresh in each run.

## Table B

| Step | Experiment | Intervention vs previous | Validation | Test | Selected epoch | Party-0 MB | Global MB | Rounds | MP-SPDZ time | Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Original FF** — LR 0.01, secret L2 normalisation | (baseline) | 608 / 1000 = 60.8 % | 609 / 1000 = **60.9 %** | 1 | 4,501.0 | 14,748.1 | 1,799,138 | 253.451 s | 254.07 s |
| 2 | **Higher-Learning-Rate FF** — LR 0.03, secret L2 normalisation | learning rate 0.01 → 0.03 only | 771 = 77.1 % | 749 = **74.9 %** | 5 | 4,501.0 | 14,748.1 | 1,799,138 | 290.444 s | 296.56 s |
| 3 | **Public-Scaling FF** — LR 0.03, public scaling | secret per-sample L2 normalisation between the layers replaced by a public constant c = 1/√2, folded into the layer-2 weights (W₂′ = c·W₂, weight step η·c² = 0.015, bias step 0.03) | 787 = 78.7 % | 769 = **76.9 %** | 2 | 2,963.91 | 9,867.69 | 1,009,220 | 201.461 s | 202.29 s |

Validation per layer-2 epoch (from the logs): Original 608, 590, 580, 580, 581 · Higher-LR 762, 762, 768, 769, 771 · Public-Scaling 785, 787, 784, 782, 778. Peak memory per party (same instrumentation in all three): 239.8–240.3 MiB, 239.9–240.3 MiB, 195.5–195.6 MiB. Compile: 18.76 s, 22.01 s, 20.75 s.
Differences between rows (arithmetic on the table): 1→2: test +14.0 pp, bytes/rounds 0 %, time +14.6 %. 2→3: test +2.0 pp, party-0 bytes −34.1 %, global bytes −33.1 %, rounds −43.9 %, time −30.6 %. 1→3 (both interventions): test +16.0 pp, bytes −34.1 %, rounds −43.9 %, time −20.5 %.

## What each step shows, and its limits

**Step 1 → 2 (learning rate).** Communication and rounds are identical to the last digit, confirming that the two programs do the same secure work and differ only in step-size constants; the accuracy gain (+14.0 pp test, +16.3 pp validation) is therefore attributable to the learning rate within this run pair. The plaintext five-seed study recorded in `results/codesign/finalists_report.md` found the same direction and size (+14.12 pp, 95 % interval [+11.41, +16.83], 5/5 seeds; test scored once at the validation-selected checkpoint). The statement supported is "in the benchmark configuration the 0.01 step size was a main limiting factor" — not a universal claim. **Runtime is not comparable at this precision:** step 2 took 14.6 % longer than step 1 for byte-for-byte identical work, which is a direct measure of uncontrolled timing variation between single runs on this host.

**Step 2 → 3 (public scaling).** The savings are deterministic protocol properties (bytes and rounds are fixed by the program) and sit where the secret normalisation was removed: layer-2 training and inference (validation inference −53.9 % bytes, −67.8 % rounds; layer-1 training unchanged). The runtime reduction is directionally consistent but its size is uncertain (single runs; the variation measured above is of similar size to part of the effect), so **quote bytes and rounds, not the time ratio.** Public scaling is **not** the same function as the per-sample L2 normalisation: layer 2 now receives layer-1 activations scaled by a constant, i.e. it also sees their magnitude, and the layer-2 step is halved to keep the folded update equivalent to the unfolded one. The +2.0 pp test difference is within the run-to-run spread seen in the pre-registered emulator replicates (σ ≈ 12 correct predictions per run, taken from the earlier-phase reference bands; not re-derived here) and the plaintext five-seed paired difference for the same change is −0.16 pp [−0.45, +0.13]. Defensible wording: "no accuracy loss was observed", not "accuracy improved".

## Plaintext reference points (not MPC; for context only)

Seed-42 plaintext test accuracy of the same FF procedure: LR 0.01 — 62.7 % (Benchmark v1, `results/benchmarks/plaintext/`); LR 0.03 with L2 normalisation — 75.1 % and with public scale 74.8 % (`results/codesign/finalists_report.md`). The secure runs (60.9 %, 74.9 %) are within about 2 pp of the corresponding plaintext values. The plaintext Benchmark-v1 metadata records source hashes that no longer match the current sources (see limitations), so these are context, not reproducibility evidence.

## Status of the progression

One run per step, one seed. The Original-to-Higher-LR step is supported by two independent kinds of evidence; the Public-Scaling step is supported for bytes and rounds (also by the operator micro-benchmark OPBENCH-v2, synthetic data, `results/codesign/phase9/opbench_v2_summary.json`, which is not an MNIST training result) and is only suggestive for accuracy-neutrality and runtime. None of the three runs is a statistical claim, and all three carry the unresolved truncation warning (`comparison_limitations_and_open_issues.md`).
