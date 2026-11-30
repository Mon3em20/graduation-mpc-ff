# Secure FF Tiny — implementation notes

Source: [`mpc/programs/ff/ff_tiny.mpc`](../mpc/programs/ff/ff_tiny.mpc).
Reference: [`scripts/reference/ff_tiny_reference.py`](../scripts/reference/ff_tiny_reference.py).
Experiment ID `SECURE-FF-TINY-v1`. This is a **synthetic correctness fixture**
(2-3-2 network, 2 positive + 2 negative rows), not an MNIST benchmark and not
Stage C completion.

## 1. Computation flow

One compile-time program, three modes (`program.args`):

| Mode | Command args | Opens |
|---|---|---|
| component tests | `ff_tiny components` | every tested intermediate (diagnostic) |
| training, diagnostic | `ff_tiny train diag` | per-step intermediates (diagnostic) |
| training, production-style | `ff_tiny train prod` | only `AGG.layer1_loss`, `AGG.layer2_loss`, `AGG.pos_wins` |

Training mode:

```
for layer l in (1, 2):
    for update in (1, 2):                    # UPDATES = 2
        Z = X W[l] + b[l]                    # X = 4 rows: 2 positive then 2 negative
        M = (Z > 0);  H = Z * M              # strict-positive ReLU
        g_i = H_i . H_i                      # goodness, BEFORE normalisation
        u   = [theta - g_pos ; g_neg - theta]
        softplus(u), sigmoid(u)              # shared stable evaluation
        loss = (sum softplus) / B            # mean_pos + mean_neg
        dZ_i = H_i * (+-2 * sigmoid(u_i) / B)   # - for positive, + for negative rows
        dW = X^T dZ ;  db = column sums of dZ
        W[l] -= lr * dW ;  b[l] -= lr * db   # persistent secret state, in place
    freeze layer l
    X <- H / ||H||_2   from a forward pass with the FINAL layer-l parameters
inference: score_i = g^(1)_i + g^(2)_i for each candidate, positive vs negative
```

Positive and negative rows share the same `W[l]`, `b[l]`; they are stacked into
one `[2B x d]` matrix so the forward pass and `X^T dZ` are each a single
native matrix product (`direct_mul`, `direct_trans_mul`), the pattern used by
`bp_matched_matrix.mpc`. Layer 2 sees only the normalised outputs of the
frozen layer 1 and only ever writes `W[1]`/`bias[1]` (0-based); nothing is
propagated back into layer 1 (checked by `tests/test_ff_tiny_program.py`).

## 2. Mapping to the plaintext baseline

`src/baselines/ff.py::train_layer_epoch`: `positive_goodness = relu(layer(x)).square().sum(1)`
(pre-normalisation), `loss = softplus(theta - gp).mean() + softplus(gn - theta).mean()`,
SGD on the one layer, previous layers `normalized(relu(prior(x)))` under
`no_grad`, `normalized = F.normalize(p=2, dim=1, eps=1e-6)`. The tiny program
reproduces this; `tests/test_ff_tiny_reference.py` additionally checks the
reference against PyTorch autograd with those exact expressions (needs torch).

Differences, all deliberate and listed in the report: learning rate 0.05 (baseline
0.01), batch of 2 per branch, negatives supplied rather than generated.

## 3. Gradient derivation

With `g = sum_j h_j^2`, `h = relu(z)`, `z = x W + b`:

* `dL+/dg+ = -sigmoid(theta - g+)`, `dL-/dg- = +sigmoid(g- - theta)`
* `dg/dh_j = 2 h_j`, `dh_j/dz_j = 1[z_j > 0]` (PyTorch: derivative 0 at `z = 0`)
* mean reduction over the batch adds `1/B` per branch
* `dz_ij = coef_i * 2 h_ij`, `dW = X^T dZ`, `db = sum_i dz_i`

`h_ij` is already 0 wherever `z_ij <= 0`, so the strict ReLU derivative is
implied by `H` (the mask is still computed and opened in diagnostics).
`ml.relu_prime` (`0 <= x`) is **not** used: it is 1 at zero, unlike PyTorch.
The fixture has `z = 0` exactly (layer 1, update 1, negative row 2, unit 2), so
a wrong derivative at zero shifts `dW` — `tests/test_ff_tiny_verification.py`
shows the checker rejects it.

The reference checks the analytic gradients against central finite
differences (agreement 1e-10, or 2e-8 at step 1e-6 for the update that sits on
the ReLU kink, where `g = h^2` is `C^1` but not `C^2`).

## 4. Secure softplus / sigmoid

The textbook `log(1 + exp(x))` overflows `exp` for large `x`. The program uses

```
a = |u|;  e = exp(-a);  d = 1 + e                    (e in (0, 1], d in [1, 2])
softplus(u) = relu(u) + log(d)
sigmoid(u)  = 1/d  if u > 0  else  e/d
```

so only a non-positive exponent is evaluated. `exp` is `exp2_fx(-a*log2(e), True)`
(`zero_output=True` returns 0 once `e^-a` underflows; MP-SPDZ's `exp2_fx` is a
`sfix_cisc` function and takes positional arguments only), `log` is
`log_fx(d, e)`, division is `1 / d` (`FPDiv`). This is an *approximation* of
softplus in the sense that exp/log/division are MP-SPDZ approximations; the
error is measured, not assumed: ≤ 4.5 ulp over 10 runs (report §6).
The loss is not replaced by anything else: same function, same reduction.

## 5. L2 normalisation

`h / max(||h||, 1e-6)`. In `sfix(16,31)` every non-zero value has magnitude
≥ 2^-16 = 1.5e-5 > 1e-6, so the epsilon clamp can only act on an all-zero row
and the result is 0 either way. The program therefore uses
`scale = 1/sqrt(g)` (with `g` the goodness already computed), `0` when `g = 0`.
`sqrt(0)`/`1/0` are avoided with `safe = (g > 0) ? g : 1`.

`sqrt()` + division in MP-SPDZ v0.4.4 had ~3e-4 relative error (measured
`sqrt(25) = 5.0018`), so one Newton step
`y <- y (1.5 - 0.5 (g y) y)` is applied; the product order keeps intermediates
near 1. Measured result: ≤ 2 ulp on the training rows, ≤ 12.8 ulp on the
g = 400 row (limited by the 2^-17 resolution of `scale ≈ 0.05`).

**Known edge:** `g` is computed with one truncation, so a row whose
components are all below about 2^-8 (g < 2^-17) gets `g = 0` and normalises to
the zero row, whereas PyTorch returns a unit vector
(`results/mpc/ff/tiny/SECURE-FF-TINY-v1/observations/small_activation_edge/`).
Rows with `g >= 2^-16` (single component 2^-8) were exact.

## 6. MP-SPDZ primitives used (all verified present in v0.4.4)

`sfix.set_precision(16, 31)`, `sfix.Matrix/Array`, `input_from(p, binary=False)`,
`Matrix.direct_mul`, `direct_trans_mul`, `get_vector/assign_vector`,
`sfix.dot` (vector dot, one truncation), comparison `>` returning `sint`,
`sint.if_else`, `Compiler.mpc_math.exp2_fx / log_fx / sqrt`, `print_ln`,
`reveal()`. Fixed-point mode, protocol (Rep3 Ring), and truncation defaults are
not changed.

## 7. Limitations of the prototype

* Negative examples are an *input* from party 2; secure negative-label
  generation is not implemented or validated.
* Two-candidate inference over a synthetic pair; not the 10-label MNIST
  all-candidate procedure.
* Dyadic fixture values mean input quantisation is not exercised.
* Tiny dimensions: no statement about accuracy, scaling, throughput, or
  Secure BP vs Secure FF cost.
