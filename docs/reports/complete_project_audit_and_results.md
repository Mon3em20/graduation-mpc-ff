# Complete Project Audit and Results

**Biologically Plausible Secure Multi-Party Computation (MPC) for Efficient Privacy-Preserving AI Training I** — IT Security

| | |
|---|---|
| Document type | Independent, read-only technical audit and central results record |
| State audited | 1 December 2026 (repository branch `feature/secure-ff-tiny`, HEAD `0ead335` "Add tests for secure co-design runner and verifier", 2026-12-01 13:14 +0100) |
| Written for | The thesis author (supervisors, thesis update, seminars, defence) |
| Method | Every number below was re-derived from raw logs, CSV/JSON artifacts or source files in this repository. Previous summaries were used only as pointers. Where a value could not be traced it is marked `NOT MEASURED`, `NOT AVAILABLE` or `NOT VERIFIED`. |
| Constraints observed | No code, input, result or historical report was modified; no experiment was started, compiled or re-run; this file is the only artifact created by the audit. (Scratch files were written under the session scratchpad outside the repository.) |

Repository state at audit time: `git status` shows exactly one untracked path, `results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/seed42_B_full_20261201_131445/` — **the completed full B run is not yet committed**; everything else (including the A full run) is tracked and the working tree has no tracked modification.

## Table of contents
1. [Executive summary](#1-executive-summary)
2. [Official project title and description](#2-official-project-title-and-description)
3. [Research question and hypothesis](#3-research-question-and-hypothesis)
4. [Technical background](#4-technical-background)
5. [Project architecture and environment](#5-project-architecture-and-environment)
6. [Security model](#6-security-model)
7. [Dataset and methodology](#7-dataset-and-methodology)
8. [Implementation inventory](#8-implementation-inventory)
9. [Research and experiment timeline](#9-research-and-experiment-timeline)
10. [Plain BP and Plain FF results](#10-plain-bp-and-plain-ff-results)
11. [Secure BP](#11-secure-bp)
12. [Secure FF M0](#12-secure-ff-m0)
13. [Co-design: motivation, Variant A, Variant B](#13-co-design-motivation-variant-a-variant-b)
14. [OPBENCH-v2](#14-opbench-v2)
15. [Consolidated results tables](#15-consolidated-results-tables)
16. [Numerical and performance analysis](#16-numerical-and-performance-analysis)
17. [Scientific fairness of the comparisons](#17-scientific-fairness-of-the-comparisons)
18. [Security assessment](#18-security-assessment)
19. [Verification and reproducibility](#19-verification-and-reproducibility)
20. [What was demonstrated; claims by evidence level](#20-what-was-demonstrated-claims-by-evidence-level)
21. [Limitations](#21-limitations)
22. [Gap analysis against the official description](#22-gap-analysis-against-the-official-description)
23. [Independent research recommendation and future work](#23-independent-research-recommendation-and-future-work)
24. [Thesis update plan](#24-thesis-update-plan)
25. [Presentation narrative](#25-presentation-narrative)
26. [Final research assessment](#26-final-research-assessment)
27. [Appendix: evidence register, hashes, commands](#27-appendix)

---

## 1. Executive summary

**What exists and is verified.** A complete, reproducible Secure-MPC training stack for MNIST on MP-SPDZ v0.4.4 (Rep3 Ring, 3 local parties, semi-honest honest majority, 64-bit ring, `sfix(16,31)`): plaintext BP/FF baselines; a full Secure BP run (seed 42); a full Secure Forward-Forward run (M0, seed 42); and two completed full Secure-FF co-design runs (A: learning rate 0.03; B: learning rate 0.03 plus public-scale instead of secret L2 normalisation), all on the same Seed-42 5,000/1,000/1,000 benchmark bundle, plus a verified 23-group operator micro-benchmark (OPBENCH-v2).

**Headline measurements (Seed 42, one full run each; MP-SPDZ `Time` includes preprocessing):**

| | Test acc. | Party-0 MB | Global MB | Runtime rounds | MP-SPDZ time |
|---|---:|---:|---:|---:|---:|
| Secure BP | 77.2 % (772/1000) | 1,497.67 | 5,224.49 | 8,928,348 | 933.3 s |
| Secure FF M0 (lr 0.01, secret L2 norm) | 60.9 % (609) | 4,501.0 | 14,748.1 | 1,799,138 | 253.5 s |
| Secure FF A (lr 0.03, secret L2 norm) | 74.9 % (749) | 4,501.0 | 14,748.1 | 1,799,138 | 290.4 s |
| Secure FF B (lr 0.03, public scale) | 76.9 % (769) | 2,963.91 | 9,867.69 | 1,009,220 | 201.5 s |

**Findings, in order of strength:**
1. *Learning rate, not the secure implementation, was the main reason M0 had low accuracy.* A reaches 74.9 % vs 60.9 % with byte-for-byte identical communication (4,501.0 MB / 1,799,138 rounds). The same effect was measured in plaintext over five seeds (+14.1 pp, 5/5 seeds). Direction and size are consistent; the secure number is one run.
2. *Public scaling (B) reduces full-run secure communication deterministically*: −34.1 % party-0 bytes, −33.1 % global bytes, −43.9 % rounds relative to A (and to M0). Bytes and rounds are protocol-determined (identical in repeated mini runs and identical between M0 and A), so a single run suffices for them. The reduction is concentrated in layer-2 training (−41 % bytes, −48 % rounds) and inference (−54 % bytes, −68 % rounds) and agrees with the independently measured operator-level forward-pass reductions.
3. *Time:* B is 1.44× faster than A in MP-SPDZ time (−30.6 %) and 1.26× faster than M0 (−20.5 %). **Caution:** A took +14.6 % longer than M0 with identical bytes and rounds, so single-run wall-time differences carry at least ~±15 % uncontrolled variation. Time is the weakest of the four efficiency metrics here.
4. *Accuracy of B vs A:* +2.0 pp test (769 vs 749), +1.6 pp validation. This is **not** a demonstrated improvement: the run-to-run standard deviation of a count is ≈12 (emulator), the difference is ≈1.2 σ, and the five-seed plaintext paired difference for the same change is −0.16 pp (95 % interval −0.45…+0.13). The defensible statement is "B preserved accuracy".
5. *Secure BP vs Secure FF is not a controlled efficiency comparison* (different workloads, program engineering, compile flags, dates); it shows only that the two secure programs have very different cost profiles (FF: more bytes, far fewer rounds).

**What is NOT demonstrated:** the broader research vision (SNNs, STDP, gating, attention, selective activation, predictive coding, WAN/multi-machine deployment, significance across seeds, formal security analysis of the truncation-domain warning). Those are unimplemented or outside the measured scope (§22).

**Verdict.** The implemented FF/MPC contribution — a measured, verified, controlled study of an MPC-aware modification of Forward-Forward with a clear negative-result discipline — supports a coherent and defensible Bachelor-level thesis contribution aligned with the proposal's own mandatory Stages A–E. It does not support the strong claims in the broad project description (§26).

---

## 2. Official project title and description

**Title:** Biologically Plausible Secure Multi-Party Computation (MPC) for Efficient Privacy-Preserving AI Training I. **Major:** IT Security. (The proposal PDF `docs/proposal.pdf`, dated October 2026, German International University, lists supervisors Dr. Nada Sharaf (Egypt) and Dr. Mayar Elfares (Germany).)

**Official description (supplied by the project; typography only adjusted).**

> Current secure multi-party computation (MPC) protocols [1] provide strong cryptographic guarantees for collaborative AI training and inference but often incur substantial communication and computational overhead, limiting their scalability to large neural networks and real-world AI applications. Existing privacy-preserving deep learning approaches typically rely on backpropagation and repeated interactive cryptographic operations, resulting in significant latency, energy consumption, and deployment costs. This project investigates whether biologically inspired learning mechanisms can fundamentally reduce these costs while preserving strong privacy guarantees.
>
> The central hypothesis is that privacy-preserving AI should not merely integrate existing cryptographic mechanisms into conventional neural networks, but instead co-design both the learning algorithm and the privacy mechanism simultaneously. Drawing inspiration from the remarkable efficiency of biological intelligence, we propose to develop a new generation of biologically plausible secure MPC training algorithms based on the [1] Forward-Forward (FF) algorithm and [2] Spiking Neural Networks (SNNs).
>
> Unlike backpropagation, the Forward-Forward algorithm [2] learns through local layer-wise objectives using only forward passes, eliminating the need to propagate gradients through the entire network. This local learning paradigm naturally aligns with distributed computation and has the potential to significantly reduce the communication complexity of secure MPC protocols, where gradient computation and exchange represent a major performance bottleneck.
>
> Inspired by mechanisms observed in the human brain, including sparse representations, selective information processing, predictive coding, and local synaptic plasticity, the project will investigate biologically inspired gating, attention, and selective activation mechanisms that dynamically determine which neurons, parameters, or model updates participate in secure computation. This selective processing is expected to substantially improve the privacy–utility–efficiency trade-off while maintaining rigorous cryptographic security.
>
> Ultimately, this project seeks to establish a new paradigm for privacy-preserving AI by bridging neuroscience, machine learning, and cryptography. Rather than viewing privacy as an external constraint imposed on existing AI systems, we propose to develop biologically plausible learning algorithms whose computational principles naturally complement secure multi-party computation. By co-designing learning dynamics and cryptographic protocols, the project aims to demonstrate that strong privacy guarantees and computational efficiency need not be competing objectives, providing a foundation for the next generation of scalable, secure-by-design AI systems.

**References as supplied:** [1] M. Keller, *MP-SPDZ: A Versatile Framework for Multi-Party Computation*, 2020. [2] G. Hinton, *The Forward-Forward Algorithm: Some Preliminary*, 2022. [3] G. Sales, *Spiking Neural Networks: The Future of Brain-Inspired Computing*, 2025.

**Reference audit (no bibliography file exists in the repository besides the proposal PDF; I extracted its text).**
* The repository's only bibliography is the proposal's 20+ item list (E001). It gives: Keller, MP-SPDZ, ACM CCS '20, pp. 1575–1590, doi 10.1145/3372297.3417872 (its number **[2]**); Hinton, *The Forward-Forward algorithm: Some preliminary investigations*, arXiv:2212.13345, 2022 (**[16]**); and, for SNNs, **S. G. Aribe Jr.**, *Spiking neural networks: The future of brain-inspired computing*, Int. J. Engineering Trends and Technology 73(10), 32–48, 2025, doi 10.14445/22315381/IJETT-V73I10P104 (**[21]**).
* **Inconsistencies to fix before submission:** (i) the supplied description's third reference names "G. Sales" while the proposal names "S. G. Aribe Jr." for the same title — the author needs verification; (ii) the supplied description's numbering (MP-SPDZ [1], Hinton [2]) differs from the proposal's ([2], [16]) and its in-text brackets attach FF to [1] and [2] ambiguously; (iii) Hinton's title is truncated in the supplied list ("Some Preliminary") vs "Some preliminary investigations" in the proposal. I did not verify any DOI or bibliographic detail externally and have not added any.

## 3. Research question and hypothesis

*Central hypothesis (official):* algorithm and privacy mechanism should be co-designed; local, forward-only learning (FF) and biologically inspired selective processing may reduce MPC cost at preserved utility and privacy.

*Operationalised in the proposal (`docs/proposal.pdf` §1.2, E001):* "Under a fixed MPC protocol and threat model, how does Forward-Forward training compare with conventional backpropagation-based training in computation cost, communication cost, and model utility, and can an MPC-aware modification of FF reduce its dominant secure-computation cost at acceptable utility?" — with RQ1 (secure FF vs secure BP at matched settings), RQ2 (which secure operations dominate), RQ3 (does a bottleneck-motivated FF modification reduce cost, at what utility cost). The proposal explicitly treats efficiency benefits as hypotheses, treats "FF gives no advantage" as a valid outcome, and treats SNNs/gating as an optional exploratory Stage F **after** the mandatory Stages A–E. Its staged plan (A: environment/plaintext feasibility; B: bounded secure BP; C: secure FF; D: profiling; E: co-design modification and ablation; F: optional SNN/gating) is the proper yardstick for completion.

## 4. Technical background

**4.1 MPC for ML.** In Rep3 (replicated 3-party secret sharing over the ring Z_{2^64}) each value x is split into three random shares with x = x₁+x₂+x₃; each party holds two. Addition and multiplication by public constants are local. A secret×secret multiplication requires each party to send one ring element (resharing after a local product, using correlated randomness), i.e. one communication round. Comparisons, ReLU masks, `max`, equality tests and any bit-level function require bit decomposition or equivalent protocols, i.e. many more bytes and rounds. Non-linear functions (exp, log, division, square root) are computed by iterative approximations built from multiplications and comparisons. Real numbers use fixed point: `sfix(16,31)` stores x·2¹⁶ in a 64-bit ring with 31 significant bits; every product of two fixed-point values carries 32 fractional bits and must be **truncated** by 16 bits; MP-SPDZ uses *probabilistic truncation* (result off by at most one unit in the last place, with a failure probability that depends on the value range relative to the ring — the origin of the "computation domain is too small for low-round truncation" notice, see §6, §21). Training under MPC differs from inference in that gradients, loss functions and weight updates are also secret, and cost is dominated by interaction (rounds × latency) and volume (bytes), not local arithmetic. Costs here are *protocol-determined* (bytes, rounds) or *machine-dependent* (seconds).

**4.2 Backpropagation.** Forward pass computes activations; the loss at the output yields an error signal that is propagated backwards through every layer by the chain rule (δ_{l} = (W_{l+1}ᵀ δ_{l+1}) ⊙ φ′(z_l)); every layer's gradient ∇W_l = a_{l−1}ᵀ δ_l; parameters are updated after each minibatch. Under MPC the backward pass costs roughly the same number of secure matrix products as the forward pass plus ReLU-derivative masks and a softmax/cross-entropy at the output (here "stable softmax" with exp and division), and layers are strictly sequentially dependent — the secure BP program needed 8.9 million runtime rounds for 200 updates (E004).

**4.3 Forward-Forward as implemented here** (`src/baselines/ff.py`; secure: `ff_matched.mpc` and derivatives; model 784-128-128, 116,992 parameters, no output layer):
* *Positive/negative data:* the first ten input features are replaced by the one-hot label (positive: true label; negative: a uniformly random *incorrect* label (y + r) mod 10, r∈{1..9}). In MPC the label, the offset r (fixed-work rejection sampling from 10×8 secret random bits, probability of failure 8.7·10⁻¹⁹ per label) and the one-hot vectors stay secret.
* *Layer:* z = xW + b, h = ReLU(z) (strict >0). *Goodness* g = Σ_j h_j² computed **before** normalisation. *Threshold* θ = 2.0.
* *Local loss:* L = mean softplus(θ − g⁺) + mean softplus(g⁻ − θ).
* *Gradients (local):* dZ = 2·h·∂L/∂g, dW = xᵀ dZ, db = Σ dZ — computed **inside each layer only**, no error signal crosses layers.
* *Update:* W ← W − (lr/B) dW', realised in MPC as ((dW'·a)·2^−s) with a∈[0.5,1) public, because lr/B (e.g. 0.01/128 = 5.12 ulp) would otherwise be coarsely rounded.
* *Between layers:* h is L2-normalised (M0, A) — in MPC a secret max-tree (|·| select plus a 127-comparison tree per row), reciprocal, dot product, `1/sqrt` (Newton) and multiplications; or multiplied by the public constant c = θ^−1/2 (B).
* *Schedule:* layer 1 for 5 epochs, then layer 2 for 5 epochs on frozen layer 1; batches 39×128 + 8; 400 updates total.
* *Inference:* ten-candidate: for every candidate label c, embed c, compute S(c,x) = g₁+g₂ (all layers); prediction = argmax with lowest index on ties. *Checkpoint:* after each layer-2 epoch, validation correct count; the epoch with the strictly highest count is kept (first epoch always); the selected checkpoint is restored and the test set scored once.

**Forward-Forward is not gradient-free.** It avoids *global* backpropagation (no cross-layer error propagation, no dependency chain through depth) but every layer still computes gradients of its local objective (dZ, dW, db above) and applies gradient-descent updates. Moreover it adds work BP does not have: two passes per sample (positive + negative), secure negative-label generation, a non-linear local loss (softplus: exp and log, or equivalent), per-layer normalisation, and a ten-candidate inference. This is exactly the position taken in the proposal, and the data confirm it: in the Secure FF run, layer-2 training is *more expensive than layer-1 training* (1,699 vs 1,241 MB, 788,738 vs 405,140 rounds in M0) mainly because of the secret L2 normalisation, and 34.6 % of M0's communication is inference.

**4.4 Biological plausibility — what is and is not justified.** Genuinely FF-inspired and present: *layer-local learning signals* (no non-local error transport; the weight-transport and update-locking problems of BP are avoided), *two phases with contrastive positive/negative data*, and a *goodness objective on activity*. Only conceptually inspired: Hinton's own motivation (waking/sleeping, Boltzmann machines). Not present: spiking dynamics, STDP or any timing-dependent plasticity, neuromodulatory gating, predictive coding, sparse/event-driven activity, local recurrent circuits. The learning rule is still SGD on a gradient of a loss with a *global* label embedded at the input and uses batch normalisation-like L2 rescaling; ReLU units with real-valued activations and exact gradients are not biologically realistic. "Biologically plausible" should therefore be written as "biologically inspired layer-local learning", not as a demonstrated property.

**4.5 SNNs and selective processing — repository inventory.** A text search of `src/`, `mpc/`, `scripts/`, `configs/` for *spiking, STDP, surrogate, predictive coding, attention* returned **no source files**; mentions exist only in planning/literature reports (`docs/proposal.pdf`, `codesign_literature_matrix.md`, `progress.md`, `ff_codesign_final.md`).

| Concept | Status | Evidence / note |
|---|---|---|
| Spiking neural networks, event-driven computation | **Not implemented** (theoretical proposal) | no code; proposal §1.2 lists as exploratory Stage F; MPC issue: threshold comparison per neuron per time step, cost grows with simulated steps (SpyKing [22] is cited as an HE example) |
| STDP / local synaptic plasticity (beyond FF's local gradient) | **Not implemented** | FF's local gradient update is the only local plasticity |
| Surrogate gradients | **Not implemented** | |
| Sparse activation | **ReLU zeros exist but are not exploited**; secret-masked dense computation | Operator profile (`ff_operator_profile.md`) found a secret mask/top-k keeps shapes; no saving; secret-dependent skipping would leak access patterns — **rejected without implementation** |
| Gating / selective activation / attention | **Theoretical proposal**; one evaluated cousin: hard-negative selection in plaintext (not useful) | `ff_codesign_experiments.md` |
| Predictive coding | **Not implemented** | |
Each would add MPC complications: oblivious selection (a secret-index access needs ORAM/linear scans or masking over all candidates), comparisons for every gate decision, event/routing leakage if skipped work is observable, and secure routing for sparse tensors.

## 5. Project architecture and environment

Verified from run records (`command.txt`), the pinned installation and configs:

| Item | Value | Source |
|---|---|---|
| OS / kernel | Linux 6.6.87.2-microsoft-standard-WSL2 x86_64 | `command.txt` `host:` (A, B) |
| CPU / RAM | Intel Core i5-11320H @ 3.20 GHz, 8 logical CPUs; ~11 GB RAM (8 GB available at audit) | `lscpu`, `free` (audit time) |
| Python / PyTorch | 3.14.4 / 2.14.1+cpu, torchvision 0.29.1+cpu (plaintext benchmark) | `results/benchmarks/plaintext/metadata.json` |
| MP-SPDZ | v0.4.4, commit `113c4e47dd94bca9ecab029d2f0abe649bea5c52` | `command.txt` (`mp_spdz_commit`), `configs/*.yaml`, `git -C ~/MP-SPDZ rev-parse` in every run |
| Protocol | Rep3 Ring, 3 parties, semi-honest honest majority, 64-bit ring | `configs/ff_secure_matched.yaml`, `bp_matched.yaml` |
| Fixed point | `sfix(16,31)`, default probabilistic truncation | same |
| Compile flags | FF (M0, A, B, OPBENCH): `-M -E ring`; Secure BP: `compile-run.py -l -M -E ring` (extra `-l`) | `command.txt`; `docs/experimental-results/secure-bp-full-run/` |
| Deployment | **Three parties as three processes on one host (localhost, `-h localhost`)** | `run_stderr.log` of every run |

*This is a local three-process experiment. It is not a distributed, multi-machine, LAN or WAN evaluation; the measured communication volumes and rounds are protocol properties, but all latency/wall-time numbers are loopback numbers.*

Models: **BP** 784-128-128-10 ReLU, cross-entropy, 118,282 parameters. **FF** 784-128-128 (two local ReLU layers), 116,992 parameters (−1,290, −1.09 % vs BP). Parameter initialisation: PyTorch default init after `torch.manual_seed(42)` (`FF(128,2)` after `random.seed(seed); torch.manual_seed(seed)`), written by party 0, exported as `[input,output]` row-major.

## 6. Security model

*Protocol guarantee:* Rep3 over Z_{2^64} with three parties tolerates **one passively (semi-honest) corrupted party** (honest majority); it provides *no* security against malicious deviation (no MACs; the project did not use the malicious-security variants), no guaranteed output delivery, no fairness. *Inputs:* each training/validation/test record (784 pixels + label) is owned by one party (owner = position mod 3 in the epoch's order); the initial model (W1,b1,W2,b2) is input by party 0, hence party 0 knows the *initial* weights (they derive from public seed 42) — subsequent updates are secret-shared. Labels, one-hot vectors, offsets, negative labels, activations, goodness, candidate scores, gradients, updated parameters stay secret-shared.

*Values intentionally opened (M0 program header; A and B inherit unchanged — verified by the verifier's `FFM`-line vocabulary check H07):* one weighted batch-loss sum per layer-epoch (10 values), one validation correct count per layer-2 epoch (5), the selected checkpoint epoch and its count, one test correct count, the total sampler-failure count. No per-sample prediction, no weights, no activations. Checkpoint selection is done over *secret* weights (`if_else` on secret comparison of counts) and only the opened counts determine the revealed epoch.

*Assumptions the implementation relies on, not guaranteed by the protocol:* (a) probabilistic truncation correct with overwhelming probability **only if** values stay far inside the ring — MP-SPDZ prints "*The computation domain is too small for low-round truncation; it would need to have at least 103 bits*" in every full run (Secure BP, M0, A, B); its numerical and security implications are **unanalysed** (open issue #1 of the Secure BP evidence record); (b) sampler bias ≤ 7.7·10⁻¹⁹ and failure probability 8.7·10⁻¹⁹ per label (fixed-work rejection sampling; failures counted and opened: 0 in all runs); (c) the aggregate disclosures above reveal limited information about the training data and are a design choice, not a proof of zero leakage; (d) MPC does not protect against leakage through the released model or outputs (the proposal states this itself).

*Not tested by local execution:* adversarial networking, party isolation (all processes share one OS and filesystem; the protected `Player-Data/Input-P*-0` files are checked unchanged by the verifier), WAN latency, operational security. TLS certificates for the local parties are regenerated by `Scripts/setup-ssl.sh 3` (an earlier OPBENCH attempt failed with a handshake error until this was done, E011).

*Data-dependent operations:* the FF program contains no secret-dependent branching or indexing; all comparisons are executed obliviously on all elements (`if_else`), and sampler tries always run (fixed work). The public scale c in B is data-independent, so Variant B adds no leakage channel relative to A. Selective/sparse processing (proposal Stage F) would require a fresh leakage analysis (§4.5).

---

## 7. Dataset and methodology

**Official benchmark (verified from `seed42/metadata.json`, `configs/ff_secure_matched.yaml`, `results/benchmarks/plaintext/metadata.json`):**

| Split | Samples | Source |
|---|---:|---|
| Training | 5,000 | official MNIST training set, seeded subset |
| Validation | 1,000 | official MNIST training set (disjoint from training) |
| Test | 1,000 | official MNIST **test** set, seeded permutation positions 1000:2000 (positions 0:1000 were exposed by legacy experiments and are excluded) |
| Total | 7,000 | the project's full benchmark — **not** the 70,000-image MNIST |

Split implementation: `src.baselines.bp.datasets_and_indices` (identical to `src.baselines.ff.get_data`), split seed 42. Primary comparison seed: **42**. Plaintext multi-seed experiments use utility seeds 42–46; only seed 42 was run under MPC. `comparison_post_run/data_equivalence_manifest.json` (all_pass: true) asserts: plain BP indices = plain FF indices = Secure-FF bundle; train/validation/test disjoint with the stated sizes; Secure-BP and Secure-FF bundle records equal the dataset; Secure-BP epochs 1–5 order hashes equal Secure-FF layer-1 epochs 1–5 order hashes; parameter counts 118,282 / 116,992 (Δ 1,290); raw MNIST file hashes (`train-images-idx3-ubyte` `ba891046…`, `t10k-images-idx3-ubyte` `0fa7898d…`, …).

**Seed-42 Secure-FF bundle** `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42/` (created 2026-11-22 20:46, profile `full`, `utility_seed = initialization_seed = split_seed = 42`, 400 updates, 40 batches per layer-epoch (39×128 + 8), 10 layer-epoch order hashes recorded). Input hashes (identical in the `command.txt` of M0, A and B, and re-verified by the verifier against the files on disk):

| File | SHA-256 | Tokens |
|---|---|---:|
| `Input-P0-0` | `6ccb9088e85a6eb5defdbc4f3cc77f47072aeb6ff78ba5544d78113226dce24e` | 13,727,322 |
| `Input-P1-0` | `4083024b3c3e4e45236c510c0a2f331451a9c8bfe436cf022064fdba2e333277` | 13,608,760 |
| `Input-P2-0` | `95890e66ad45f496a7b66b3232d06faa5f4fd594b1f9476ed3feea771133c24c` | 13,600,910 |

**What is and is not "the same" across experiments (these are distinct notions):**

| Notion | BP vs FF (plain) | Plain FF vs M0/A/B | M0 vs A vs B |
|---|---|---|---|
| Same dataset & split indices | yes (manifest) | yes | yes (same bundle bytes) |
| Same sample order | BP epochs 1–5 = FF layer-1 epochs 1–5 (hash-equal); FF layer 2 continues the generator | yes (loader construction equal; verified for M0) | yes (same bundle) |
| Same initialisation | same seed, **different models** (BP has an output layer): NOT VERIFIED that shared layers coincide | yes (FF(128,2), seed 42; tensor hashes in metadata) | yes |
| Same training budget | **no**: BP 200 updates / 25,000 presentations; FF 400 / 100,000 | yes | yes (400 / 100,000) |
| Same learning rate | **no**: BP 0.05, FF baseline 0.01 | M0 = baseline 0.01; A/B 0.03 | M0 0.01; A 0.03; B 0.03 (+0.015 on W2′) |
| Same negative-label random stream | n/a | **no**: plain uses torch generator (seed+1000); MPC draws fresh secret random bits | **no**: fresh MPC randomness each run (same law) |
| Same MPC cryptographic randomness | n/a | n/a | **no** (by design: fresh masks/preprocessing every run) |
| Same arithmetic | float32/64 vs fixed point | no | yes |

Remaining stochastic differences between any two MPC runs: the negative offsets (uniform on 1..9), probabilistic-truncation rounding, and share randomness. Model/data are reproducible, MPC runs are deliberately not bit-identical: all three MPC runs produce different loss values and different counts even where bytes and rounds are identical.

**Statistical protocol of the plaintext co-design studies:** seeds 42–46, paired differences with t-intervals (df = 4), validation-only selection, test used once per finalist, no tuning on test.

## 8. Implementation inventory

| Component | Path | Status |
|---|---|---|
| Plain BP / Plain FF | `src/baselines/bp.py`, `src/baselines/ff.py` (sha now `e58a8675…` / `54dbd56d…`) | implemented, tested, results in `results/baselines/*.csv` and `results/benchmarks/plaintext/` |
| Standardised plaintext benchmark | `scripts/benchmark.py` | run 2026-10-30; **recorded source hashes in `metadata.json` (`bp.py 69efb600…`, `ff.py ba6dad28…`, `benchmark.py f4a87f88…`) differ from the current files** (`metadata.json` was written 17:12 CET; the sources were committed in `32d7358` at 17:30 CET, so they changed after the run) → *NOT VERIFIED* that the committed sources reproduce the stored results (not re-run in this read-only audit) |
| Secure BP (matrix) | `mpc/programs/bp/bp_matched_matrix.mpc` (sha `8134dd8d…`), `configs/bp_matched.yaml`, generator/verifiers `scripts/prepare_secure_bp_matched.py`, `scripts/verify/verify_secure_bp_inputs.py` | full run 2026-11-15/16; scalar variant `bp_matched.mpc` judged infeasible (≈2.0·10¹⁰ VM rounds) |
| Secure FF M0 | `mpc/programs/ff/ff_matched.mpc` (sha `d087d4ac…`), `configs/ff_secure_matched.yaml`, `scripts/prepare_secure_ff_matched.py`, `scripts/run_secure_ff_matched.sh`, `scripts/verify/verify_secure_ff_matched{,_inputs}.py`, `scripts/reference/ff_matched_reference.py` | full run 2026-11-22 |
| Secure FF prototypes (history) | `ff_tiny.mpc`, `ff_prescale.mpc`, `ff_train_smoke.mpc` | tiny/prescale/smoke validations 2026-11-22 (`docs/reports/secure_ff_{tiny,prescaling,train_smoke}.md`) |
| Secure FF A | `mpc/programs/ff/ff_codesign_base.mpc` (sha `73417a2b…`), generated by `scripts/build_ff_codesign_programs.py --lr 0.03` | full run 2026-12-01 |
| Secure FF B | `mpc/programs/ff/ff_codesign_fixednorm.mpc` (sha `29ab8a27…`), same generator | full run 2026-12-01 |
| A/B runner, verifier, references | `scripts/run_secure_ff_codesign.sh`, `scripts/verify/verify_secure_ff_codesign.py`, `scripts/reference/ff_codesign_reference.py`, `scripts/ff_codesign_reference_check.py` | validated by mini runs and 36 tests |
| Plaintext co-design lab | `experiments/ff_codesign/` (`ff_lab.py`, `run_matrix.py`, …) | results `results/codesign/` |
| OPBENCH-v2 | `scripts/build_ff_opbench_v2.py`, `mpc/programs/ff/opbench_v2/ffob_*.mpc` (23 groups + self-test), `scripts/run_ffob_microbench.sh`, `scripts/ffob_parse_log.py`, `scripts/ffob_summarize.py` | run 2026-12-01; v1 `ff_opbench.mpc` superseded, never run |
| Tests | `tests/` | 373 passed, 6 skipped at the last full run (2026-12-01, before this audit; not re-run here) |

## 9. Research and experiment timeline

Dates from git (`git log`), result-directory timestamps and run records. "Authoritative" marks the artifact used in this report.

| Date | Milestone | What was learned | Artifact |
|---|---|---|---|
| 2026-10-19/25 | Initial plain BP/FF smoke tests; proposal dated Oct 2026 | project framed as staged plan A–F | git; `docs/proposal.pdf` (E001) |
| 2026-10-27–30 | Plain FF MNIST baseline; standardised plaintext benchmark | BP 75.96 ± 2.89 % vs FF 59.76 ± 3.18 % (5 seeds, config-confounded, §10) | E002, E003 |
| 2026-11-02 | Stage A closed (feasibility, Rep3 Ring selected) | MP-SPDZ feasible for the workload | `docs/reports/feasibility.md` |
| 2026-11-03/04 | Stage B bounded Secure BP (784-8-10, 90 samples), BP-COMP-001 | secure vs FP64 aggregates agree; bounded evidence only | E018 |
| 2026-11-15/16 | Full Secure BP (matrix program) seed 42 | 77.2 % test; 933 s; 5.2 GB global; truncation warning | E004 |
| 2026-11-22 | Secure FF stages: tiny, pre-scaling, training smoke → full bundle → **M0 full run** | working Secure FF; 60.9 % test; verified 13/13 hard, 17/17 band | E005, E017 |
| 2026-11-24 | M0 audit: verifier false-fail (H13) and selected-vs-last-epoch table error corrected; originals preserved | evidence hygiene | `…/audit_trail/2026-11-24_h13_and_selected_checkpoint_fix/AUDIT.md` |
| 2026-11-30 | Plaintext FF co-design investigation (diagnosis, ablations, finalists, operator count model) | low FF accuracy = under-training (lr); public scale ≈ accuracy-neutral | E007; `ff_accuracy_root_cause.md`, `ff_codesign_final.md` |
| 2026-11-30 22:00 | First OPBENCH-v2 full attempt | **failed**: SSL handshake error until certificates regenerated | `opbench_v2_seed42_20261130_220010` (E011) |
| 2026-12-01 10:48 | OPBENCH attempt (7 logs) | partial (6 completed) | `…_20261201_104857` (E011) |
| 2026-12-01 11:51 | OPBENCH full run (139 logs) | complete, identical source to the next run; reason it was repeated is *NOT RECORDED* | `…_20261201_115154` (E010) |
| 2026-12-01 12:07 | **OPBENCH-v2 authoritative full run** | 138 op/null logs + self-test 13/13 | `…_20261201_120744` (E008) |
| 2026-12-01 12:47 | `goodness_dots` follow-up (checksum NaN fix) | check overflow, operator valid | `…_goodness_dots_fix` (E009) |
| 2026-12-01 12:50–12:53 | A/B mini runs (×2), compile-only full | pipelines verified 19/19, bands 8/8 | E014 |
| 2026-12-01 13:06 | **Secure FF A full run** | 74.9 % test; cost = M0 | E012 |
| 2026-12-01 13:14 | **Secure FF B full run** | 76.9 % test; −34 % bytes, −44 % rounds | E013 |

(Run timestamps: the run directory names use local time; `command.txt` uses UTC, e.g. A: `2026-12-01T12:06:43Z` ↔ directory `…130643`.)

## 10. Plain BP and Plain FF results

**10.1 Standardised plaintext benchmark v1** (E002: `results/benchmarks/plaintext/{runs.csv, summary.csv, metadata.json}`, `docs/reports/benchmark.md`). Environment: CPU, 4 threads, Python 3.14.4, PyTorch 2.14.1; 5 seeds (42–46) × 3 timing repetitions.

| | BP | FF |
|---|---|---|
| Model | 784-128-128-10 ReLU, cross-entropy | 784-128-128, local softplus goodness loss, θ = 2.0 |
| Parameters | 118,282 | 116,992 |
| Optimiser | SGD **lr 0.05**, batch 128, 5 epochs | per-layer SGD **lr 0.01**, batch 128, 5 epochs per layer |
| Updates / presentations | 200 / 25,000 | 400 / 100,000 (50,000 positive + 50,000 negative) |
| Seed-42 test accuracy (1,000 samples) | **77.2 %** (val 76.6 %, checkpoint epoch 5) | **62.7 %** (checkpoint "2:1" = layer-2 epoch 1) |
| 5-seed test accuracy | 75.96 ± 2.89 % (71.7–78.4) | 59.76 ± 3.18 % (55.5–62.9) |
| Per-seed test (42…46) | 77.2, 74.3, 71.7, 78.2, 78.4 | 62.7, 55.5, 59.9, 57.8, 62.9 |
| Mean training time (training only) | 1.47 s | 3.12 s |

Recomputed from `runs.csv` (means over seeds, SD with n−1): agrees with `benchmark.md`. Timing repetitions are not independent samples (all runs of one seed give identical accuracies). Peak RSS was not usable (cumulative high-water mark) → `NOT AVAILABLE`.

**10.2 Is BP-vs-FF controlled?** *No — partially confounded.* Learning rates differ by 5× (0.05 vs 0.01), update counts differ by 2×, presentations by 4×, FF has no output head and uses ten-candidate scoring. The plaintext co-design study (§13) shows the 0.01 FF learning rate was far from the FF optimum: with lr 0.03 FF reaches 73.9 ± 1.8 % (test, 5 seeds) at the same epochs; with lr 0.05 78.3 ± 1.3 %; with 60 epochs at lr 0.01 89 % (validation). Hence the 15–16 pp BP–FF gap in the benchmark is largely an *under-training / step-size* gap of the specified FF configuration, not an intrinsic one.

## 11. Secure BP

Evidence E004: `docs/experimental-results/secure-bp-full-run/` (README, report, integrity manifest, open issues, `results.csv`), log `~/secure-bp-runs/SECURE-BP-MATCHED-MATRIX-v1_full_seed42_run_20261115_234946/full.log` (read), input bundle `~/secure-bp-runs/SECURE-BP-MATCHED-v1_seed42_corrected/`. Program `mpc/programs/bp/bp_matched_matrix.mpc`, sha256 `8134dd8d17e4338cab489c79823d1b9138487e7aab599c3c637dd6ee505583fd`; inputs `fde787c8…`, `acc6fed9…`, `c201ace1…` (manifest: verified). Configuration `configs/bp_matched.yaml`: 784-128-128-10, 118,282 parameters, lr 0.05, batch 128, 5 epochs, seed 42, same split policy; training order as the plaintext DataLoader (a first-generation order mismatch was found and corrected on 2026-11-15 before the run).

Measured (from `full.log`; exit status 0): training loss 2.27463, 2.16141, 1.84132, 1.30545, 0.908951; validation 767/1000 (loss 0.787674); **test 772/1000 = 77.2 % (loss 0.77771)**; `Time = 933.263 s` (including preprocessing); party-0 data 1,497.67 MB in ~8,928,348 rounds; global 5,224.49 MB; wall (compile+run wrapper, `/usr/bin/time`) 15:48.40 = 948.4 s; max RSS 768,248 KB (the largest single process under the `compile-run.py` wrapper — not directly comparable with FF's per-party values); warning: "computation domain is too small for low-round truncation; it would need at least 103 bits". Plain BP seed 42: epoch-5 test 772/1000, validation 766 (76.6 %), epoch-5 loss 0.909157 vs secure 0.908951; the final test count is identical (772). Verification status: source/input hashes and log metrics verified by an integrity audit (2026-11-16), **not** by an automated run verifier of the FF kind; single run, single seed; evaluation reported for the epoch-5 model only.

## 12. Secure FF M0

Evidence E005: `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/` (read: `command.txt`, `secure_ff_measured.json`, `verification.{json,txt}`, `run_stdout.log`, `run_stderr.log`, `party{0,1,2}.log`, `compile_*`, `run_time.txt`, `rss_kb.txt`). Source `ff_matched.mpc` sha `d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4`; bundle as in §7; command `compile.py -M -E ring ff_matched`, `Scripts/ring.sh ff_matched -IF …/seed42/Input`; compile 18.76 s / 744,704 KB.

| Quantity (all from the run logs) | Value |
|---|---|
| Weighted losses (sum of batch-mean losses × B/8), layer 1 epochs 1–5 | 909.34, 877.70, 860.02, 844.73, 831.40 |
| Weighted losses, layer 2 epochs 1–5 | 1216.65, 981.20, 877.88, 871.21, 870.76 |
| Validation correct counts per layer-2 epoch | 608, 590, 580, 580, 581 (of 1,000) |
| Selected checkpoint | epoch 1, 608 (60.8 %) |
| **Test** | **609/1000 = 60.9 %** |
| Sampler failures | 0 |
| MP-SPDZ `Time` | 253.451 s (includes preprocessing) |
| External wall (`run_time.txt`) | 254.07 s |
| Party-0 data / rounds | 4,501.0 MB / ~1,799,138 |
| Global data | 14,748.1 MB |
| Peak RSS per party | 239.8 / 240.0 / 240.3 MB |
| Phase timers (party 0) | L1 training 71.4 s, 1,241.1 MB, 405,140 rounds · L2 training 100.1 s, 1,699.0 MB, 788,738 · validation inference (5×1,000) 68.1 s, 1,295.9 MB, 502,000 · test inference 13.4 s, 259.2 MB, 100,400 |
| Verification | hard 13/13, band 17/17 (original verifier, H13 corrected 2026-11-24; the pre-correction false failure and original files are preserved in `audit_trail/`) |
| Warning | low-round truncation notice (present) |

Observations: validation accuracy *declined* after epoch 1 (608 → 581) — the checkpoint rule matters; inference (validation + test) is 34.6 % of party-0 bytes; layer 2 costs 1.37× layer 1 in bytes and 1.95× in rounds although its matrix product is 6× smaller (secret normalisation). The M0 test accuracy (60.9 %) is consistent with plain FF seed 42 (62.7 %); both belong to the same under-trained regime.


---

## 13. Co-design: motivation, Variant A, Variant B

### 13.1 Why Secure FF was modified (plaintext evidence, E007)
Source artifacts: `results/codesign/{tables.md, finalists_report.md, summary_per_seed.csv, finalists_report.json}`, lab `experiments/ff_codesign/`, reports `ff_accuracy_root_cause.md`, `ff_codesign_experiments.md`, `ff_codesign_final.md` (the reports were written by the project's earlier assistant sessions; numbers below were re-read from the CSV/Markdown result tables, not from the reports). All plaintext, float, MNIST seeds 42–46, validation-only selection.

| Config (5 epochs per layer unless stated) | Validation % (all layers, best L2 epoch), mean ± SD, n=5 |
|---|---:|
| SGD 0.01 (project baseline) | 61.6 ± 3.2 |
| SGD 0.02 | 71.9 ± 3.4 |
| SGD 0.03 | 76.6 ± 2.5 |
| SGD 0.05 | 80.5 ± 2.1 |
| SGD 0.07 | 11.7 ± 2.0 (collapse) |
| SGD 0.10 | 10.6 ± 1.1 (collapse) |
| lr 0.01, 10 / 20 / 40 / 60 epochs | 73.5 / 80.7 / 86.5 / 89.2 |
| Adam 0.001 | 90.8 ± 0.7 |

Paired test-accuracy differences (test used once at the validation-selected checkpoint; 95 % t-interval, df = 4; `finalists_report.md`): lr 0.03 (FIN10) − baseline (FIN0): **+14.12 pp** [+11.41, +16.83], 5/5 seeds; lr 0.05 − baseline: +18.50 pp [+14.22, +22.78], 5/5. Public scale vs L2 norm at lr 0.03 (FIN11 − FIN10): **−0.16 pp** [−0.45, +0.13] (1/5 seeds positive); at lr 0.05 +0.16 [−0.15, +0.47]; at lr 0.01 +0.40 [−0.06, +0.86]; five-seed SD of a single configuration is 1.7–1.8 pp. Plaintext seed-42 test (all-layer policy): FIN0 62.7 %, FIN10 75.1 %, FIN11 74.8 %.

*Interpretation (evidence level):* the learning-rate effect on the specified 5-epoch schedule is measured and large; the *cause* (step size too small for the schedule — more epochs or a larger step both fix it) is supported but is a hypothesis about this configuration, not a universal property. lr 0.03 was chosen as the conservative candidate because 0.05 is closer to the observed collapse region (0.07 dead in this sweep; the band between 0.05 and 0.07 was not mapped in the table audited here). The plaintext lab also found that in the baseline the layer-2-only score is at or below chance (5.2 ± 1.5 % validation), i.e. layer 2 adds essentially nothing to the all-layer score — see the root-cause report for the diagnostic analysis (not re-derived here). Hard negatives were not useful (`ff_codesign_experiments.md`, not re-derived).

### 13.2 Variant A — `ff_codesign_base.mpc` (lr 0.03, secret L2 normalisation)
Source sha256 `73417a2b72bc0baa1f8a741024d9c80622a0a3e1c96bdb971473f6722377ba5f`, generated from `ff_matched.mpc` (header records its hash `d087d4ac…`) by `build_ff_codesign_programs.py --lr 0.03`; differs from M0 only in the docstring header, `LR = 0.03` / `LR_L2 = 0.03` (lines 60–61) and a per-layer step-size line in `train_batch`; normalisation lines 309 and 359 are `l2_normalize_rows_v1` unchanged. Run: `results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/seed42_A_full_20261201_130643/` (`command.txt`: 2026-12-01T12:06:43Z, schedule `ff_codesign_base`, schedule sha `eb8f2303…`, mp_spdz_commit pinned, bundle seed42, input hashes as §7, compile and run exit 0).

Re-derived from the logs: layer-1 weighted losses 894.785, 833.721, 797.372, 764.830, 731.761; layer-2 1046.309, 871.331, 870.051, 868.730, 867.461; validation 762, 762, 768, 769, 771; **best epoch 5 (771)**; **test 749/1000 = 74.9 %**; sampler failures 0; `Time` 290.444 s; wall 296.56 s; party-0 4,501 MB / 1,799,138 rounds; global 14,748.1 MB; RSS 239.9–240.3 MB; compile 22.01 s / 743,252 KB. Verification (`codesign_verification.json`): 19 hard checks PASS (H01–H18 and H03b: exit statuses, completion, program hash == repository == generator, variant record, bundle (seed 42, all-pass, derived-from hash), input hashes, learning-rate and normalisation markers, FFM vocabulary, config, order, finite losses, validation lines, checkpoint rule, test total, sampler failures, protected inputs, compile-log random-bit count 4,000,000, NaN/error scan, three finished party logs), 17/17 pre-registered band checks PASS, 1 WARNING (low-round truncation). Position inside the pre-registered replicate distribution: test +0.28 σ, best validation +0.64 σ.

### 13.3 Variant B — `ff_codesign_fixednorm.mpc` (lr 0.03, public scale)
Source sha256 `29ab8a27998679204bbc24b3672c4aef2033f2f287a5db0ea5576d82a4c3a1e4`. **Independent derivation and source check.** Baseline layer-2 input: x = h₁/‖h₁‖. B replaces it by x = c·h₁, c = θ^(−1/2) = 2^(−1/2) (θ = 2.0, source line 58). Then z₂ = (c h₁)W₂ + b₂ = h₁(cW₂) + b₂, so defining W₂′ = cW₂ the forward pass needs no per-row secret operation. The gradient with respect to W₂′ is h₁ᵀ dZ; under the unfolded parametrisation SGD gives W₂⁺ = W₂ − η·c·h₁ᵀdZ, hence c·W₂⁺ = W₂′ − η c² h₁ᵀdZ: **the folded layer-2 weight step is η·c² = η/θ = 0.5·η = 0.015 for η = 0.03, while the bias step stays η** (b₂ is not scaled). Source lines: `LR = 0.03`, `LR_L2 = 0.015` (60–61); bias constants `A_FIX_B, S_FIX_B` from `LR/B` (256, 303); `X2 = H1` (311) and `N1 = H1` (361) — the secret normalisation is removed from training and inference; `FIXED_SCALE = 2.0 ** -0.5` and `W2.assign_vector(W2.get_vector() * cfix(FIXED_SCALE))` (388–389), executed once before layer-1 training so the best-checkpoint copy `W2_best` stores W₂′. Goodness is still computed on the un-normalised ReLU output of each layer, θ, loss, sampler, one-hots, inference (g₁+g₂) and checkpoint rule are unchanged lines (the diff between A and B is 7 hunks, 16 lines). This audit found the derivation and the source consistent; the earlier generator bug (bias step wrongly halved) was already fixed and is covered by tests.

**Plaintext equivalence is not MPC equivalence — what can differ:** (i) `cfix(c)` = 46341/65536 (relative error ≈ 1·10⁻⁶; the step constant uses exactly 0.5); (ii) `W2·cfix(c)` is one probabilistically truncated product per weight (±1 ulp, ≈ 2·10⁻⁴ relative at |W₂| ≈ 0.09, once); (iii) the layer-2 update magnitude is half of A's while rounding noise per update has the same absolute size, so the signal-to-rounding ratio of layer-2 updates is lower; (iv) removing the normalisation also removes `rsqrt_newton`/reciprocal rounding noise present in A; (v) un-normalised inputs c·h₁ have magnitude ‖c h₁‖² = g₁/θ (no overflow occurred; not proven in general). **B is also a different model, not an implementation of the same function:** layer 2 now receives layer 1's goodness (length), which L2 normalisation was designed to remove.

Run `…/seed42_B_full_20261201_131445/` (untracked in git at audit time): `command.txt` 2026-12-01T12:14:46Z, schedule sha `59573e33…`, exit 0/0. Layer-1 weighted losses 891.395, 835.421, 797.895, 764.569, 735.069; layer-2 997.725, 811.151, 805.730, 801.122, 794.965; validation 785, 787, 784, 782, 778; **best epoch 2 (787)**; **test 769/1000 = 76.9 %**; failures 0; `Time` 201.461 s; wall 202.29 s; party-0 2,963.91 MB / 1,009,220 rounds; global 9,867.69 MB; RSS 195.5–195.6 MB; compile 20.75 s / 744,276 KB. Verification: 19/19 hard PASS, 17/17 band PASS, 1 WARNING (same notice). Position in the replicate distribution of the emulator that models the folded parametrisation: layer-2 loss epoch 1 997.7 vs 995.7 ± 5.55 (+0.36 σ), epoch 5 795.0 vs 795.0 ± 0.78 (−0.08 σ) — the MPC program follows the intended folded dynamics; best validation +2.26 σ and test +1.90 σ (inside the pre-registered ±5 σ rule but on the high side; single run). B's validation count *peaks at layer-2 epoch 2 and then declines* (787 → 778), so the secret checkpoint rule selected an early epoch, as it did in M0 (epoch 1).

### 13.4 Per-phase measurements (party-0 timers; MB are party-0 counters)

| Phase | M0 s / MB / rounds | A s / MB / rounds | B s / MB / rounds | B vs A (MB, rounds) |
|---|---|---|---|---|
| Layer-1 training (5×40 batches) | 71.4 / 1,241.1 / 405,140 | 81.9 / 1,241.1 / 405,140 | 84.3 / 1,241.1 / 405,140 | 0 %, 0 % |
| Layer-2 training | 100.1 / 1,699.0 / 788,738 | 115.1 / 1,699.0 / 788,738 | 71.0 / 1,000.4 / 407,538 | −41.1 %, −48.3 % |
| Validation inference (5×1,000) | 68.1 / 1,295.9 / 502,000 | 76.8 / 1,295.9 / 502,000 | 38.3 / 597.1 / 161,400 | −53.9 %, −67.8 % |
| Test inference (1,000) | 13.4 / 259.2 / 100,400 | 16.2 / 259.2 / 100,400 | 7.4 / 119.4 / 32,280 | −53.9 %, −67.8 % |
| Total (counters) | 4,501.0 MB; 1,799,138 | 4,501.0; 1,799,138 | 2,963.91; 1,009,220 | −34.1 %, −43.9 % |

Phase *bytes and rounds* are bit-identical between M0 and A for every phase and identical in layer 1 for all three runs: they are deterministic protocol properties of the program. Phase *seconds* differ by up to ~15 % between M0 and A (identical work), quantifying uncontrolled timing variance (single runs, shared WSL host). The savings of B are exactly where the secret normalisation sits (layer-2 training and inference) and nowhere else.

---

## 14. OPBENCH-v2

**Design (E008; `ff_opbench_v2_design.md`, `scripts/build_ff_opbench_v2.py`).** 23 isolated group programs, each compiled in `op` and `null` modes (identical code, operator not executed in `null`); global cost = Global(op) − Global(null); party-0 cost from the MP-SPDZ timer around the operator only (verified against the pinned source: `START/STOP` snapshot the calling thread's own communication counter) and, independently, `Data(op) − Data(null)`; 3 repetitions; synthetic data only (no dataset, no Player-Data); sanity check (mean-square band, bit balance, exact one-hot count) plus a 13-operator correctness self-test against pure-Python references. Same flags as the training programs (`-M -E ring`, `sfix(16,31)`, Rep3 Ring, 3 local parties). Shapes mirror the full program (256×128 layer-batch, 500-row inference chunk, 784×128 layer-1 weights).

**Status of runs.** Authoritative: `opbench_v2_seed42_20261201_120744` (timestamp 2026-12-01 12:07:44; 138 op/null logs all reaching `FFOB.done`, 47 compile logs, self-test 13/13, 75/75 check items passed in 66 op logs). A second full run of the *identical* sources, `…_115154`, also completed (138 `FFOB.done`); bytes and rounds are identical group-by-group (all 23 groups), seconds differ by ≤ ~5 % for the composite groups (≥0.17 s) and up to ~30 % for sub-0.03 s groups. Incomplete earlier attempts: `…_20261130_220010` (SSL handshake failure), `…_20261201_104857` (6 completed logs). *Why `…_115154` was superseded is not recorded (NOT VERIFIED).*

**`goodness_dots` follow-up — verified.** In `…_120744` all three `goodness_dots` op logs record valid timing/communication/rounds but `FFOB.check … sumsq=NaN` (grep: 2 `NaN` occurrences in each of the three logs). Cause (derived from the logs and the generator): each row goodness ≈ 43 (sum = 10,881.46 over 256 rows is finite), so Σg² ≈ 4.7·10⁵ exceeds the `sfix(16,31)` range (|x| < 2¹⁵) — the **check** overflowed, not the operator. The fix scales the check (not the timed operator, identically in both modes) by 2⁻⁶ and the expectation band by 2⁻¹². Follow-up run `opbench_v2_seed42_20261201_goodness_dots_fix` (source `ffob_goodness_dots.mpc` sha `260dd515…`, same MP-SPDZ commit): all three op logs contain finite `sumsq` (115.775, 114.9001, 113.0659), `FFOB.done`, `Time1` 0.0759/0.0884/0.0808 s with 4.096·10⁻³ MB and 768 rounds in the timed region in each, null logs present, `parsed_summary.jsonl`: 3 sanity items passed, self-test 13/13, no failure. **Conclusion: the correction succeeded; the corrected `goodness_dots` measurements come from this separate follow-up run and are combined with the original run for the other 22 groups (merged summary `results/codesign/phase9/opbench_v2_summary.json`, produced by `scripts/ffob_summarize.py`).** Raw logs of the original run were left untouched; the original goodness_dots timings (0.08 s, 768 rounds) agree with the corrected ones.

**Results** (median of 3 repetitions; `s` = timer seconds; `p0 MB` = timer party-0 MB; `global MB` = Global(op) − Global(null); rounds = timer rounds; all sanity 3/3; units as logged):

| Group | s (min–max) | p0 MB | global MB | rounds | Real-program counterpart |
|---|---|---:|---:|---:|---|
| `cmp_gt0` (32,768 comparisons) | 0.008 (0.006–0.008) | 0.733 | 2.200 | 8 | ReLU mask |
| `relu` | 0.008 | 0.995 | 2.986 | 9 | strict ReLU |
| `mul_elementwise` | 0.003 | 0.524 | 1.835 | 3 | dZ = h·coef |
| `matmul_fwd_l1` 256×784·784×128 | 0.063 (0.056–0.102) | 0.524 | 1.835 | 3 | layer-1 forward |
| `matmul_fwd_l2` | 0.012 | 0.524 | 1.835 | 3 | layer-2 forward |
| `matmul_bwd_l1` 784×256·256×128 | 0.082 | 1.606 | 5.620 | 3 | layer-1 gradient |
| `matmul_bwd_l2` | 0.016 | 0.262 | 0.918 | 3 | layer-2 gradient |
| `weight_update_l1` | 0.021 | 1.606 | 6.423 | 4 | W − (dW·A)·S |
| `goodness_dots` (E009) | 0.081 | 0.004 | 0.014 | 768 | h·h per row |
| `softplus_sigmoid` (256) | 0.038 | 0.527 | 1.673 | 299 | baseline loss |
| `symba_sigmoid` (128) | 0.012 | 0.093 | 0.309 | 122 | *candidate (not used in A/B)* |
| `rows_max_abs` | 0.022 | 1.983 | 5.949 | 72 | max-tree inside L2 norm |
| `l2norm_train` | 0.242 (0.220–0.245) | 3.577 | 11.357 | 1,942 | L2 normalisation, 256 rows |
| `l2norm_infer` | 0.426 | 6.989 | 22.190 | 3,406 | L2 normalisation, 500 rows |
| `fixednorm_fold_w2` (once per run) | 0.001 | 0.131 | 0.524 | 2 | `W2·cfix(c)` |
| `neg_sampler` (128 labels) | 0.005 | 0.192 | 0.577 | 26 | `secure_offsets` |
| `neg_from_offset` | 0.001 | 0.001 | 0.004 | 6 | (y+r) mod 10 |
| `onehot_pos` | 0.001 | 0.013 | 0.040 | 9 | one-hot (done twice per batch) |
| `neg_onehot_public_shift` | 0.001 | 0.000 | 0.000 | 0 | *candidate C, not used in A/B* |
| `fwd_l2_train_baseline` | 0.444 (0.397–0.517) | 6.620 | 21.013 | 2,734 | L1 fwd → L2 norm → L2 fwd → goodness |
| `fwd_l2_train_fixednorm` | 0.178 (0.176–0.179) | 3.043 | 9.656 | 792 | same without normalisation |
| `fwd_l2_infer_baseline` (500 rows) | 0.842 (0.807–0.856) | 12.941 | 41.078 | 4,930 | `evaluate()` chunk |
| `fwd_l2_infer_fixednorm` | 0.367 (0.345–0.542) | 5.952 | 18.888 | 1,524 | same without normalisation |

Differences (reference = baseline): training forward −54.0 % global/party-0 bytes, −71.0 % rounds, 2.49× faster; inference chunk −54.0 % bytes, −69.1 % rounds, 2.29× faster. Operator-level costs of non-FF-specific parts are small relative to the normalisation: `l2norm_train` alone is 11.4 MB global per layer-batch.

*Interpretation limits.* These are operator-level, synthetic-data, local-host measurements. They are **consistent with** the full-run result (inference −54 % bytes/−68 % rounds in the full runs vs −54 %/−69 % at operator level), which strengthens the attribution of B's savings to the removed normalisation, but they do not by themselves establish full-training cost; the earlier "≈44 % fewer comparisons / ≈52 % fewer multiplications" (`operator_counts.json`) were counted element estimates, not measurements, and the realised full-run reductions (34 % bytes, 44 % rounds) differ from them as expected for a mixed workload. The null-subtraction assumes the check/setup cost is output-independent; preprocessing cannot be separated from online cost for Rep3 Ring in this build (`NOT MEASURED`).

---

## 15. Consolidated results tables
Experiment = run; all rows seed 42; "profile" = official 5,000/1,000/1,000 benchmark unless noted. *M* = measured, *C* = calculated from measured values. Evidence IDs in §27.

**Table A — predictive utility (1,000 test samples; checkpoint rule per experiment)**

| Experiment | Algorithm / security | Validation (checkpoint) | Test | Checkpoint | Evidence |
|---|---|---:|---:|---|---|
| Plain BP | BP, plaintext | 76.6 % | 77.2 % (772) | epoch 5 | E002, E003 |
| Plain FF (Benchmark v1) | FF lr 0.01, plaintext | not tabulated per seed here (5-seed mean 61.6 %) | 62.7 % | layer-2 epoch 1 | E002, E007 |
| Plain FF lr 0.03 (lab, FIN10) | FF, plaintext | 5-seed 76.6 ± 2.5 % | 75.1 % (seed 42); 73.9 ± 1.8 % (5 seeds) | validation-selected | E007 |
| Secure BP | BP, Rep3 | 76.7 % (767) | 77.2 % (772) | epoch 5 (fixed) | E004 |
| **Secure FF M0** | FF lr 0.01, L2 norm, Rep3 | 60.8 % (608) | 60.9 % (609) | epoch 1 | E005 |
| **Secure FF A** | FF lr 0.03, L2 norm | 77.1 % (771) | 74.9 % (749) | epoch 5 | E012 |
| **Secure FF B** | FF lr 0.03, public scale | 78.7 % (787) | 76.9 % (769) | epoch 2 | E013 |

**Table B — computation and communication (Time includes preprocessing; counters are party-0 unless "global")**

| Experiment | MP-SPDZ Time | Wall | Party-0 MB | Global MB | Rounds | Peak RSS/party | Compile (s / KB) |
|---|---:|---:|---:|---:|---:|---:|---|
| Secure BP | 933.263 s | 948.4 s† | 1,497.67 | 5,224.49 | 8,928,348 | 750 MB† (768,248 KB) | included in wall† |
| Secure FF M0 | 253.451 s | 254.07 s | 4,501.0 | 14,748.1 | 1,799,138 | 239.8–240.3 MB | 18.76 / 744,704 |
| Secure FF A | 290.444 s | 296.56 s | 4,501.0 | 14,748.1 | 1,799,138 | 239.9–240.3 MB | 22.01 / 743,252 |
| Secure FF B | 201.461 s | 202.29 s | 2,963.91 | 9,867.69 | 1,009,220 | 195.5–195.6 MB | 20.75 / 744,276 |

† BP wall time is the `compile-run.py` wrapper (compile + run) and RSS is the largest process under it; scopes differ from the FF columns. All values M from raw logs.

**Table C — workload configuration**

| Experiment | Architecture | Parameters | LR | Updates | Presentations | Batches (per epoch) | Epochs |
|---|---|---:|---|---:|---:|---|---|
| Plain/Secure BP | 784-128-128-10 | 118,282 | 0.05 | 200 | 25,000 | 40 (39×128 + 8) | 5 |
| Plain FF / M0 | 784-128-128 | 116,992 | 0.01 | 400 | 100,000 | 40 per layer-epoch | 5 per layer |
| A | same | 116,992 | 0.03 | 400 | 100,000 | same | 5 per layer |
| B | same | 116,992 | 0.03 (L1, biases); 0.015 on W2′ | 400 | 100,000 | same | 5 per layer |

**Table D — verification**

| Experiment | Compile | Hard checks | Bands | Sampler failures | Parties finished | Warnings | Status |
|---|---|---|---|---|---|---|---|
| Secure BP | exit 0 | integrity audit (hash, token, log) — different verifier | not applicable | n/a | log ends with Exit status 0 | truncation-domain (103 bits) | VERIFIED (integrity audit); not independently re-run |
| M0 | exit 0 | 13/13 (older verifier) | 17/17 | 0 | 3 | truncation | PASS |
| A | exit 0 | 19/19 | 17/17 | 0 | 3 | truncation (1) | PASS |
| B | exit 0 | 19/19 | 17/17 | 0 | 3 | truncation (1) | PASS |

M0's verifier (13 checks) and the A/B verifier (19 checks) are different programs; "13/13" and "19/19" are not comparable counts.

**Table E — co-design ablation (reference named in each row)**

| Contrast | What changes | Δ test acc. | Δ party-0 MB | Δ global MB | Δ rounds | Δ MP-SPDZ time |
|---|---|---:|---:|---:|---:|---:|
| A − M0 | learning rate 0.01 → 0.03 only | **+14.0 pp** (749 vs 609) | 0.0 % | 0.0 % | 0.0 % | +14.6 % (noise-level; identical work) |
| B − A | secret L2 norm → public scale (+ required W2′ reparametrisation) | **+2.0 pp** (769 vs 749; ≈1.2 σ_diff, not significant) | −34.1 % | −33.1 % | −43.9 % | −30.6 % (1.44×) |
| B − M0 | both | **+16.0 pp** | −34.1 % | −33.1 % | −43.9 % | −20.5 % (1.26×) |

**Table F — operator level**: see §14.

## 16. Numerical and performance analysis

**Formulas** (reference experiment named): Δacc = Acc_B − Acc_A; Reduction % = 100·(Cost_A − Cost_B)/Cost_A; Speedup = Runtime_A / Runtime_B. Applied with A (or M0) as reference.

* B vs A: party-0 bytes (4,501.0 − 2,963.91)/4,501.0 = **34.1 %**; global (14,748.1 − 9,867.69)/14,748.1 = **33.1 %**; rounds (1,799,138 − 1,009,220)/1,799,138 = **43.9 %**; time reduction (290.444 − 201.461)/290.444 = 30.6 % → speedup 1.442×; wall 296.56/202.29 = 1.466×.
* B vs M0: time 253.451/201.461 = 1.258× (−20.5 %); wall 254.07/202.29 = 1.256×.
* "Speedup" is used only for MP-SPDZ-time / wall-time ratios of the same program family on the same host; byte and round differences are reductions, not speedups.
* Secure training cost vs plaintext training (scope-qualified, indicative only): FF M0 layer-1+2 training timers 171.5 s vs plain FF training 3.12 s (≈55×); A 197.0 s (≈63×); B 155.3 s (≈50×); Secure BP total 933 s (includes ≈evaluation) vs plain BP training 1.47 s (≈630×). Differences in hardware state, live preprocessing, language runtime and the plaintext timing boundary make these order-of-magnitude figures only.

**Where the variance is.** Bytes and rounds are protocol-determined: identical across the two mini runs of each variant (35.0012/29.8065 MB, 14,344/7,194 rounds), identical between M0 and A in every phase, and identical across the two complete OPBENCH runs. Seconds vary: M0→A +14.6 % for identical work; OPBENCH composite-group times agree within ≈5 % between two identical full runs (small groups up to ≈30 %), i.e. operator benchmarks are steadier than whole training runs. Therefore the 20–31 % B time reductions are plausible and directionally supported (they accompany a 34–44 % reduction in bytes/rounds and show in every phase affected) but their magnitude is uncertain by at least ±15 %.

**Accuracy variability.** The pre-registered emulator (20 replicates, fixed data/initialisation, varying sampler and rounding) gives a standard deviation of ≈11.7 (A) and ≈12.6 (B) test-correct counts, i.e. ≈1.2 pp. The A–M0 difference (140 counts) is far outside that; the B–A difference (20 counts) is ≈1.2 σ of the difference. No hypothesis test over seeds exists for the secure runs (n = 1).

**Learning-rate effect in plaintext vs MPC.** Plaintext FIN10 seed-42 test 75.1 % vs secure A 74.9 % (Δ −0.2 pp): the secure fixed-point implementation reproduced the plaintext accuracy of the same configuration within sampling noise. For M0, plaintext 62.7 % vs secure 60.9 % (Δ −1.8 pp, within the emulator's spread).

**Secure BP vs Secure FF (ratios, same host class; workloads not matched).** M0 vs BP: party-0 bytes 3.0× more, global 2.8×, rounds 0.20× (5.0× fewer), MP-SPDZ time 0.27× (3.7× faster). B vs BP: bytes 1.98× more (party-0) / 1.89× (global), rounds 0.113× (8.8× fewer), time 0.216× (4.6× faster), test accuracy 76.9 % vs 77.2 %. Reading: FF in this implementation trades *more bytes* for *far fewer rounds*; the time advantage follows the round count on a low-latency local host and **may not hold on a WAN**, where bytes/bandwidth also matter (not measured).

## 17. Scientific fairness of the comparisons

| Comparison | Class | Reasoning |
|---|---|---|
| **A vs M0** | **Directly comparable** (for the secure FF line) | Same program except step-size constants (diff: header, LR lines, per-layer step); same bundle; same MPC protocol and flags; only MPC randomness and the 9-day gap in execution date differ. Bytes/rounds exactly equal (confirms same workload); accuracy difference isolates the learning-rate change within one run each; plaintext 5-seed pairing supports the sign and size. Time not usable (+14.6 % at identical work). |
| **B vs A** | **Comparable with qualifications** | Differ only in normalisation + its necessary reparametrisation (lr on W2′ is part of the intervention). Not "the same function": layer 2 sees layer-1 goodness. One run each → accuracy difference not significant; byte/round reductions deterministic; time reduction magnitude uncertain. Both used fresh MPC randomness and the same bundle. |
| **B vs M0** | **Partially confounded** | Combines the lr change and the normalisation change; useful as "total effect of the co-design", not for attribution. |
| **Secure FF vs Plain FF** | **Comparable with qualifications** (accuracy) / **Not suitable for a strong quantitative claim** (overhead) | Same data/order/init procedure and architecture; negative sampling streams and arithmetic differ; accuracy agreement is meaningful (M0 −1.8 pp, A −0.2 pp vs plaintext, seed 42). Time/communication "overhead" is confounded: plaintext timing excludes preprocessing, language runtime, hardware state and workload scope differ. |
| **Secure BP vs Secure FF** | **Partially confounded — not suitable for a strong efficiency claim** | Workloads differ (BP 25,000 presentations/200 updates vs FF 100,000/400 plus 5 validation sweeps with ten-candidate scoring); BP evaluates only epoch 5 once on validation and test; different MPC programs/engineering effort (matrix BP vs FF), different compile flags (`-l`), runs 1 week apart on a shared host, one seed each. Use for a descriptive profile (bytes vs rounds), not for "FF is cheaper than BP". |
| **BP vs FF (plain)** | **Partially confounded** | lr 0.05 vs 0.01, 200 vs 400 updates, different heads/inference; the FF baseline was under-trained. |
| **M0/A/B statistical status** | n = 1 each | no variance estimate across seeds or repeated runs under MPC. |

Further qualifiers: all costs are from a local 3-process host (shared WSL2 VM, 8 logical CPUs); Seed 42 only; fixed-point effects (probabilistic truncation, update rounding) are present in all MPC runs and absent from plaintext; checkpoint selection differs by design (BP: epoch 5; FF: validation-selected layer-2 epoch, whose validation scores are *also* the selection signal, so the reported FF validation accuracy is optimistic by selection — the test counts are the unbiased ones).


---

## 18. Security assessment
§6 states the protocol, the disclosed values and the assumptions. Additional audit conclusions:
* **What remains private (by construction of the programs and checked by the FFM-line vocabulary check):** labels, sample pixels, offsets, negative labels, one-hots, all activations and goodness values, candidate scores, gradients, all model parameters after input. **Intentionally revealed:** 10 per-layer-epoch weighted loss sums, 5 validation correct counts, the selected epoch, 1 test count, 1 sampler-failure count. These aggregate disclosures are an experimental-protocol decision; their cumulative leakage (e.g. the per-epoch loss and accuracy trajectory) has not been bounded by a formal analysis.
* **Variant B and security:** the public constant c depends only on the public hyper-parameter θ, so B adds no opened value, no secret-dependent control flow and no new leakage channel compared with A; it *removes* secret max/abs/sqrt/division operations. B's un-normalised activations could change the numeric range seen by truncation (§21).
* **The truncation-domain warning** is a statement about the probabilistic-truncation protocol's failure probability for this ring/precision: it is a correctness-and-possibly-security-relevant caveat that is **unresolved** (open issue #1 in the Secure BP record, carried to M0/A/B). No claim of "fully secure" training should be made; the correct statement is *semi-honest, honest-majority, three-party Rep3 execution with the stated disclosures, subject to the unanalysed truncation caveat*.
* **Local execution:** three processes on one host with shared filesystem — no adversary model for the host, network or timing side channels was tested. The verifier checks that the protected `Player-Data/Input-P*-0` files are untouched (existence/size/mtime only; contents not hashed).
* **Selective/sparse processing (not implemented):** secret-dependent skipping of neurons/updates would reveal the selection pattern through cost or memory access unless made oblivious (masking over all elements, i.e. no saving) — a design constraint that any future gating must address first.

## 19. Verification and reproducibility
* *Source/input traceability:* every run's `command.txt` records the source sha256, the bundle path, the three input hashes, compile and run commands, pinned MP-SPDZ commit and exit statuses; the A/B verifier re-hashes the inputs on disk, regenerates the program from the generator and compares (H03, H05).
* *Fresh randomness vs reproducibility:* data, order and initialisation are reproducible; MPC randomness is fresh per run; hence outputs differ run to run within the replicate distribution (demonstrated by the paired mini runs: A 10.77/9.02/10.29/10.06 vs 10.66/9.07/10.33/10.12; test 1/10 in both, validation 0,0 vs 2,2).
* *Pre-registered bands:* derived from 20 plaintext emulator replicates (A, B) before the full runs (`reference_full/`), rule mean ± max(5σ, floor), never widened; all 17 bands passed for A and B (and M0's for its own bands).
* *Tests:* 373 passed, 6 skipped at the last full run (before this audit, commit `0ead335`); this audit did not run tests or any experiment.
* *Gaps:* (i) `results/benchmarks/plaintext` was produced by source files whose current hashes differ from the recorded ones (§8); (ii) Secure BP's log lives outside the repository (`~/secure-bp-runs/…`) and its bundle too — the repository holds a transcribed evidence record and an integrity manifest, not the raw log; (iii) the B full run directory is not committed; (iv) no peak-memory measurement exists for plaintext runs; (v) OPBENCH duplicate run `…_115154` unexplained; (vi) no run repeats exist for any secure full experiment.
* *Evidence hygiene:* the M0 verifier's false failure (H13) and the selected-vs-last-epoch table error were found and corrected on 2026-11-24 with originals preserved — an example of the right practice.

## 20. What was demonstrated; claims by evidence level

| # | Question | Answer | Evidence and qualification |
|---|---|---|---|
| 1 | Secure BP implemented? | **Demonstrated by current measurements** | full seed-42 run, 77.2 % = plaintext 772/1000; one run; truncation caveat |
| 2 | Secure FF implemented? | **Demonstrated** | M0, A, B full runs, verified |
| 3 | Preserved useful predictive performance? | **Demonstrated** (seed 42) | M0 60.9 % vs plain 62.7 %; A 74.9 % vs plain lr-0.03 75.1 %; single seed |
| 4 | Did the learning-rate adjustment improve performance? | **Demonstrated for the studied configuration** | +14.0 pp secure (A vs M0), +14.1 pp plaintext over 5 seeds [11.4, 16.8]; not a universal statement |
| 5 | Did public scaling reduce operator-level cost? | **Demonstrated** | OPBENCH: −54 % bytes, −69…71 % rounds in forward composites |
| 6 | Did it reduce full-run communication? | **Demonstrated** (seed 42; deterministic quantity) | −34.1 % party-0, −33.1 % global bytes |
| 7 | Did it reduce MP-SPDZ runtime? | **Supported but not conclusively established** | −30.6 % vs A (−20.5 % vs M0) but A vs M0 timing noise +14.6 % at identical work; one run each; local host |
| 8 | Did it reduce runtime rounds? | **Demonstrated** | −43.9 % (1,799,138 → 1,009,220) |
| 9 | Did it preserve accuracy? | **Supported** (not conclusively) | 76.9 % vs 74.9 % (+2.0 pp, ≈1.2 σ); plaintext paired −0.16 pp [−0.45, +0.13]; no evidence of loss; no evidence of gain |
| 10 | Advantage over Secure BP? | **Not demonstrated** | descriptive: B has fewer rounds (÷8.8) and 4.6× lower local time but 1.9–2.0× more bytes; workloads and engineering differ |
| 11 | Biological plausibility? | **Not demonstrated** | only layer-locality; §4.4 |
| 12 | SNNs? | **Outside the current implementation scope** | none in code |
| 13 | Selective gating? | **Outside the current implementation scope** | rejected analytically (shapes fixed; leakage) |
| 14 | Scalable multi-machine MPC? | **Not measured** | local host only |
| 15 | Central co-design hypothesis? | **Partially demonstrated** | for one MPC-aware FF modification: cost ↓ ~34–44 % (bytes, rounds) at preserved accuracy on one seed; not for the biological/SNN part nor for generality |

**Claim table (for thesis and defence):**

| Potential research claim | Evidence available | Strength | Limitations | Safe thesis wording |
|---|---|---|---|---|
| "FF is cheaper than BP under MPC" | Secure FF vs Secure BP, one run each | Weak / confounded | different workloads, flags, dates; FF has more bytes | "Under the same protocol the two programs show different cost profiles: FF needs more communication volume but far fewer rounds." |
| "Forward-Forward eliminates gradients" | code | **False** | local gradients are computed | "FF avoids global backpropagation; each layer still computes local gradients." |
| "Secure FF reaches BP-level accuracy" | A 74.9 %, B 76.9 % vs BP 77.2 % (seed 42) | Moderate (single seed; lr tuned on plaintext validation) | n = 1; BP lr not tuned in same way | "With a tuned step size, Secure FF reached 74.9–76.9 % test accuracy on seed 42, comparable to the 77.2 % of the BP baseline." |
| "The low FF accuracy was due to learning rate" | plaintext sweep (5 seeds) + secure A vs M0 | Strong for this schedule | fixed 5-epoch budget; Adam/more epochs reach ~89–91 % | "In the benchmark configuration the FF step size was the main limiting factor." |
| "Public scaling reduces MPC cost" | OPBENCH + full runs | Strong for bytes/rounds (deterministic), moderate for time | one seed, local, B changes the model | "Replacing the secret L2 normalisation by a public scale reduced communication by 34 % and rounds by 44 % in the full Seed-42 run." |
| "Public scaling preserves accuracy" | plaintext 5 seeds (−0.16 pp, CI includes 0), secure +2.0 pp (≈1.2 σ) | Moderate | single secure run | "No accuracy loss was observed." |
| "B is faster by 1.44×" | MP-SPDZ time ratio | Weak | timing variance ≥ ±15 % | report only with variance caveat; prefer bytes/rounds |
| "The system is secure" | Rep3 semi-honest | Qualified | truncation warning; local; disclosures | "semi-honest honest-majority three-party execution with stated disclosures" |
| "Biologically plausible secure learning" | FF locality | Weak | no SNN/STDP/gating | "biologically inspired layer-local learning" |
| "Scales to large models/WAN" | none | None | only 117k-parameter MNIST, localhost | do not claim |

## 21. Limitations
Single seed (42) for all secure runs; no repeated secure runs; local-host three-process execution; timing variance ≥ ±15 % uncontrolled; low-round-truncation warning unanalysed; per-epoch/aggregate disclosures not formally bounded; B changes the model (layer 2 sees layer-1 goodness); lr 0.03 chosen on plaintext validation and not tuned under MPC; different workloads and engineering for BP vs FF; Secure BP evaluation = epoch 5 only; plaintext benchmark sources not hash-verified against stored results; MNIST (small, 7,000 samples, 117k parameters) only; preprocessing/online cost not separable; peak memory of plaintext not available; the B run directory is untracked; bibliography inconsistencies (§2); no thesis source in the workspace.

## 22. Gap analysis against the official description

| Objective | Status |
|---|---|
| Secure MPC for AI training | **Completed and measured** (MNIST-scale) |
| Forward-Forward learning | **Completed and measured** (plaintext + secure) |
| Local layer-wise learning | **Completed and measured** |
| Algorithm–cryptography co-design | **Partial, measured**: one modification (public scale) evaluated; hypothesis tested positively for one design on one seed |
| MPC communication reduction | **Completed and measured** for B (−34 % bytes, −44 % rounds) vs A/M0 |
| MPC computational reduction | **Implemented but incompletely evaluated** (operator level ≥2×; full-run time −20…−31 % within noise) |
| Privacy–utility–efficiency analysis | **Partial**: utility and efficiency measured; privacy analysed qualitatively only |
| Spiking Neural Networks | **Proposed but not implemented** |
| STDP / local synaptic plasticity | **Not currently supported** (only FF local gradients) |
| Biologically inspired gating | **Proposed but not implemented** |
| Selective activation | **Proposed but not implemented** (analytic argument only) |
| Attention | **Proposed but not implemented** |
| Sparse representations | **Not supported** (dense masked computation) |
| Predictive coding | **Not implemented** |
| Event-driven computation | **Not implemented** |
| Secure selective processing | **Not implemented** |
| Real-world scalability | **Not measured** (local only) |

## 23. Independent research recommendation and future work

**Opinion.** The completed work is a coherent and unusually well-instrumented answer to the proposal's mandatory RQ1–RQ3 for one design point; its weakness is *statistical* (one seed, one run) and *comparative* (BP vs FF not matched), not engineering. The honest headline is "an MPC-aware FF modification cut communication by about a third and rounds by 44 % at preserved accuracy", plus the methodological finding that most of the baseline FF deficit was a step-size artefact. I would not start SNN/STDP/attention/gating now: each is a research project of its own, and combining them without first extending the core evidence would dilute the thesis.

| Pri | Task | Why / question answered | Effort | Expected output | Needed for thesis? |
|---|---|---|---|---|---|
| **P0** | Commit B run directory; archive Secure BP raw log and bundle hashes inside the repository; re-record plaintext benchmark source hashes (or re-run it); fix bibliography (Sales vs Aribe Jr., numbering, titles) | reproducibility and correctness of the record | hours | clean evidence tree | **Yes** |
| **P0** | Analyse the low-round-truncation warning (103-bit requirement): quantify truncation failure probability for observed value ranges, or run with a larger ring/`sfix` check in a bounded experiment | affects the validity of every secure result | 1–3 days | analytic bound + small experiment | **Yes** (at least a documented analysis) |
| **P0** | Add repeated full runs (≥3) of M0/A/B or at least A and B, same seed | quantify run-to-run variance of accuracy and time; make the time claims defensible | about 5 min (A) and 3.5 min (B) of machine time per run | variance of counts and seconds | **Yes** for time claims |
| **P1** | Seeds 43–46 for A and B (inputs already prepared for M0) | statistical support for accuracy preservation (paired B−A) | generate bundles + 8 runs | paired CI across 5 seeds | Strongly recommended |
| **P1** | A matched BP: tune/choose BP and FF under equal budgets and report both at their best (e.g. Adam or equal updates), then compare secure costs | decide RQ1 properly; remove lr/budget confound | 1–2 weeks | controlled BP–FF table | Strongly recommended |
| **P1** | Per-operator profile of the real FF/BP runs (Stage D) using OPBENCH groups on BP ops | RQ2 | days | cost breakdown table | Recommended |
| **P1** | Ablation of B: scale constants other than θ^−½ (e.g. learned public scale), layer-2 lr sweep | does the optimum change; separate "normalisation removed" from "lr halved" | days | small ablation | Recommended |
| **P2** | Reduce further: sampler (public-offset negatives, needs a leakage argument), weight-update products, inference candidate pruning | next bottleneck after B (layer-1 training now dominates: 1,241 of 2,964 MB) | 1–2 weeks | extra −5…−15 % (estimate, unmeasured) | Optional |
| **P2** | Two-machine LAN/WAN run | tests the "rounds vs bytes" trade-off where latency matters | days (infra) | latency-sensitive comparison | Optional but valuable |
| **P3** | SNN/STDP, secure gating/attention, predictive coding | the broad vision; each needs a leakage analysis | months | publications / follow-up thesis | No |

Sufficiency: the FF/MPC contribution is **sufficient for a coherent Bachelor thesis** (it meets Stages A–E of the proposal, includes negative-result discipline, has strong measurement traceability) *provided* P0 items are completed and the thesis keeps its claims within §20. It would be significantly strengthened by P1 (multi-seed A/B and a matched BP comparison).

## 24. Thesis update plan
No thesis source (`.tex`, `.docx`) exists in the workspace; the only thesis-oriented text is `docs/experimental-results/secure-bp-full-run/THESIS_INSERTION.md`, which is accurate and appropriately cautious (it states single seed, scope differences, the truncation warning). `NOT AVAILABLE`: the thesis Results chapter, so statements below are an insertion plan, not a diff.

| Section | Action | Supporting artifacts |
|---|---|---|
| Introduction / project description | keep the official wording; add a scope paragraph "FF + MPC implemented; SNN/gating proposed" | §2, §22 |
| Background | add the "FF is not gradient-free" paragraph; MPC cost model (comparison vs multiplication, truncation) | §4 |
| Methodology | benchmark definition (5,000/1,000/1,000, seed 42, split policy), matching/non-matching table, fixed-point settings, disclosure policy | §7, §6 |
| Secure BP, Secure FF M0 results | tables with the measured scopes distinguished (Time vs wall vs counters) | §11, §12, E004–E005 |
| **New: Learning-rate diagnosis** | plaintext sweep and paired test; argue the baseline was under-trained | §13.1, `results/codesign/tables.md`, `finalists_report.md` |
| **New: Co-design (Public Scaling)** | derivation (W₂′ = cW₂, step ηc²), what it changes semantically, implementation lines | §13.3 |
| **New: Operator benchmark** | OPBENCH design, null subtraction, results, `goodness_dots` note | §14 |
| **New: A/B full-run comparison** | Tables A, B, E; per-phase table; variance caveats | §13, §15–16 |
| Fairness / threats to validity | the classification table; single seed; local execution; truncation warning | §17, §21 |
| Security analysis | what is opened; semi-honest honest majority; local-host caveat | §6, §18 |
| Claims to weaken | "FF eliminates gradients/backward pass" → "global backpropagation"; "biologically plausible" → "layer-local, biologically inspired"; any "FF is cheaper than BP"; any "speedup" based on one run | §20 |
| Bibliography | fix the three inconsistencies in §2; verify DOIs before submission | §2 |

## 25. Presentation narrative
1. Problem: private collaborative training; MPC protects inputs but costs communication and latency. 2. Why training under MPC is expensive (comparisons, truncation, sequential backward dependency; BP needed 8.9 M rounds). 3. Why FF is interesting (local objectives, no cross-layer backward pass) and its caveats (not gradient-free, extra passes/negatives). 4. Hypothesis: co-design algorithm and protocol. 5. Baselines on one fixed benchmark (5,000/1,000/1,000, seed 42). 6. Secure BP and Secure FF M0 (what runs, what is opened, what it costs). 7. Surprise: FF's low accuracy is a learning-rate artefact (plaintext sweep, then A). 8. Public Scaling proposal (derivation, one slide). 9. Operator evidence (OPBENCH: forward pass −54 % bytes, −70 % rounds). 10. Full A/B results (accuracy, bytes, rounds; Table E). 11. Security model and what is revealed. 12. Findings. 13. Limitations (one seed, local host, truncation warning). 14. Next steps (repetition, seeds, matched BP, truncation analysis, LAN). **Emphasise:** deterministic bytes/rounds reductions, the methodological lesson, traceability. **Be cautious with:** time speedups, B's +2 pp accuracy, FF vs BP efficiency, biological plausibility, SNN/gating (future work).

## 26. Final research assessment
*Does the project provide experimental evidence that co-designing biologically inspired learning algorithms with secure MPC can improve the privacy–utility–efficiency trade-off?* **Partially, for one narrow but well-measured design point.** Implemented and measured: Secure BP; Secure FF (layer-local learning) at full benchmark size; a diagnosis showing that the FF baseline's accuracy deficit is a step-size artefact; and an MPC-aware modification (public scaling) that, relative to the same algorithm with secret L2 normalisation, reduced party-0 communication by 34 %, global communication by 33 % and runtime rounds by 44 % with no observed loss of accuracy (76.9 % vs 74.9 %, seed 42; plaintext five-seed difference ≈ 0), with the savings located exactly in the removed secret operations and corroborated by an independent operator benchmark. Demonstrated *utility* is on par with the plaintext FF at the same configuration and close to the BP baseline's accuracy. **Uncertain:** timing magnitudes, accuracy equivalence beyond seed 42, behaviour on a real network, the numerical/security implications of the truncation warning, and any comparison of FF with BP at matched budgets. **Not implemented:** SNNs, STDP, gating, attention, selective activation, predictive coding, secure sparse routing, multi-machine deployment — the "biologically plausible" component is currently limited to layer-local FF learning. The evidence supports "MPC-aware co-design of Forward-Forward reduces secure-training communication and rounds without a measurable accuracy penalty", and does **not** yet support "biologically inspired learning fundamentally reduces MPC cost" in general.

---

## 27. Appendix

### 27.1 Evidence register

| ID | Artifact path | Run / ID, date | Experiment | Seed | Profile | Source hash (sha256) | Input hash | Verification |
|---|---|---|---|---:|---|---|---|---|
| E001 | `docs/proposal.pdf` | Oct 2026 (file 2026-10-25) | Proposal, bibliography | – | – | – | – | text extracted by raw stream decoding; not rendered |
| E002 | `results/benchmarks/plaintext/` | `plaintext_standardized_v1`, 2026-10-30 | Plain BP & FF Benchmark v1 | 42–46 | 5,000/1,000/1,000 | recorded: bp `69efb600…`, ff `ba6dad28…`, benchmark `f4a87f88…` (current files differ) | – | NOT VERIFIED (hash drift) |
| E003 | `results/baselines/{bp,ff}.csv` | historical Stage A | Plain baselines (rows per epoch) | 42–46 | – | – | – | historical |
| E004 | `docs/experimental-results/secure-bp-full-run/`; log `~/secure-bp-runs/…_full_seed42_run_20261115_234946/full.log` | 2026-11-15/16 | Secure BP full | 42 | full | `8134dd8d17e4338cab489c79823d1b9138487e7aab599c3c637dd6ee505583fd` | `fde787c8…`, `acc6fed9…`, `c201ace1…` | integrity audit VERIFIED; truncation warning |
| E005 | `results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/` | 2026-11-22T20:23:19Z | Secure FF M0 full | 42 | full | `d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4` | `6ccb9088…`, `4083024b…`, `95890e66…` | hard 13/13, band 17/17 |
| E006 | `…/rehearsal_mini_run_20261122_212103/` | 2026-11-22 | M0 mini rehearsal | 42 | mini 20/10/10 | `d087d4ac…` | `5baadb25…`, `7468c8fd…`, `234dd22b…` | passed (also 19/19 under the new verifier) |
| E007 | `results/codesign/` (+ `experiments/ff_codesign/`) | 2026-11-30 | Plaintext co-design lab | 42–46 | 5,000/1,000/1,000 | lab `ff_lab.py` | – | statistics recomputed from `finalists_report.md`, `tables.md` |
| E008 | `results/codesign/opbench_v2_seed42_20261201_120744/` | 2026-12-01 12:07:44 | OPBENCH-v2 authoritative | 42 | synthetic | per-group `source_sha256.txt` | none | self-test 13/13; 75/75 items (66 logs); goodness_dots check NaN |
| E009 | `results/codesign/opbench_v2_seed42_20261201_goodness_dots_fix/` | 2026-12-01 12:47 | goodness_dots follow-up | 42 | synthetic | `ffob_goodness_dots.mpc` `260dd515612b5bd5034cbd8a5d13c7508ddfcd5a99f7b3185a369837e6050788` | none | self-test 13/13; 3/3 sanity |
| E010 | `…/opbench_v2_seed42_20261201_115154/` | 2026-12-01 11:51:54 | duplicate complete OPBENCH | 42 | synthetic | same sources | none | complete; bytes/rounds identical to E008 |
| E011 | `…_20261130_220010/`, `…_20261201_104857/` | 2026-11-30 22:00; 2026-12-01 10:48 | failed/partial OPBENCH | 42 | synthetic | – | – | SSL handshake failure / 6 logs |
| E012 | `results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/seed42_A_full_20261201_130643/` | 2026-12-01T12:06:43Z | Secure FF A full | 42 | full | `73417a2b72bc0baa1f8a741024d9c80622a0a3e1c96bdb971473f6722377ba5f` | as E005 | 19/19 hard, 17/17 band, 1 warning |
| E013 | `…/seed42_B_full_20261201_131445/` (untracked) | 2026-12-01T12:14:46Z | Secure FF B full | 42 | full | `29ab8a27998679204bbc24b3672c4aef2033f2f287a5db0ea5576d82a4c3a1e4` | as E005 | 19/19 hard, 17/17 band, 1 warning |
| E014 | `…/mini_{A,B}_run{,2}_20261201_*` | 2026-12-01 12:50–12:53 | A/B mini validation | 42 | mini | as E012/E013 | as E006 | each 19/19 + 8/8 |
| E015 | `…/reference_{mini,full}/` | 2026-12-01 | pre-registered emulator bands | 42 | mini/full | `ff_codesign_reference.py` | – | produced before the MPC runs |
| E016 | git | HEAD `0ead335`, branch `feature/secure-ff-tiny` | repository state | – | – | – | – | clean except E013 |
| E017 | `docs/reports/secure_ff_{tiny,prescaling,train_smoke}.md`, `results/mpc/ff/{tiny,pre_scaling,training_smoke}/` | 2026-11-22 | Secure FF prototype stages | – | synthetic/bounded | `ff_tiny.mpc`, `ff_prescale.mpc`, `ff_train_smoke.mpc` | – | historical, not re-audited here |
| E018 | `results/mpc/bp/{training,comparison_baseline/BP-COMP-001}/` | 2026-11-02/04 | bounded Secure BP (784-8-10, 90/30/30) | – | bounded | – | – | historical, not re-audited here |

### 27.2 Key source hashes (verified now)
`ff_matched.mpc` `d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4` · `ff_codesign_base.mpc` `73417a2b72bc0baa1f8a741024d9c80622a0a3e1c96bdb971473f6722377ba5f` · `ff_codesign_fixednorm.mpc` `29ab8a27998679204bbc24b3672c4aef2033f2f287a5db0ea5576d82a4c3a1e4` · `src/baselines/ff.py` `54dbd56dbc541adf7f1a413337720673f4b10baff40b9c90ae8a899d56021ea4` · `src/baselines/bp.py` `e58a8675bc4e123bc282be3926c56180babdfe30778257c190367f3e02125212` · `scripts/benchmark.py` `d16c3a1c5a2f8963e402b99f70037c21953c8a4f45b2b71f827b6bdcfee26579`.

### 27.3 Commands recorded in the runs (`command.txt`)
Compile: `env -u DEBUG python3 compile.py -M -E ring ff_codesign_base` (A) / `ff_codesign_fixednorm` (B) / `ff_matched` (M0). Run: `env -u DEBUG prefix='/usr/bin/time -f %M -a -o rss_kb.txt' Scripts/ring.sh <schedule> -IF /home/abdelmonem/graduation-mpc-ff/results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42/Input`. Runner: `SECURE_FF_CODESIGN_CONFIRM_RUN=yes SECURE_FF_CODESIGN_CONFIRM_FULL=yes scripts/run_secure_ff_codesign.sh run {A|B} <bundle> <out> full`. Verification: `python3 scripts/verify/verify_secure_ff_codesign.py --variant {A|B} --run-dir <run> --bundle <bundle> --bands results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1/reference_full/tolerance_bands_{A|B}_full_seed42.json`. Secure BP: `env -u DEBUG python3 Scripts/compile-run.py -l -M -E ring bp_matched_matrix -- -IF …/Input`. OPBENCH: `scripts/run_ffob_microbench.sh` with `FFOB_AUTHORIZED=yes` (and `compile.py -M -E ring ffob_<group> <op|null>`).

### 27.4 Metric definitions
* **MP-SPDZ `Time`** — party-0 `timer[0]` from program start to end, includes live preprocessing; excludes process start-up and (for FF) compilation. * **Wall time** — external `/usr/bin/time` around `Scripts/ring.sh` (FF) or around `compile-run.py` (Secure BP: includes compilation). * **Compile wall / RSS** — `/usr/bin/time` around `compile.py`; RSS is the compiler's peak. * **Party-0 data sent** — bytes sent by party 0 (program end `Data sent`); **global data sent** — sum over all three parties. * **Runtime rounds** — communication rounds counted by party 0 (`~… rounds`), a dependency-depth property, not an element count. * **Phase deltas** — differences of cumulative `Stopped timer n` lines (party-0 counters; includes preprocessing generated live within the region). * **Peak process RSS** — `/usr/bin/time %M` per party process (`rss_kb.txt`) for FF; for Secure BP the maximum over the `compile-run.py` wrapper's children.

### 27.5 Audit notes
No code or result file was modified; the plaintext statistics, MPC logs and OPBENCH aggregates were re-derived by read-only parsing; scratch outputs went to the session scratchpad. The audit did not re-run any experiment, test or compilation, and did not render `docs/proposal.pdf` (text was extracted from its streams; reference lines [1]–[22] were read, others were not examined).
