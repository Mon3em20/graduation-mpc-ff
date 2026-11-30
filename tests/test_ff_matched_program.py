"""Static, safety and compile-only tests for mpc/programs/ff/ff_matched.mpc and its runner.

These tests never start MPC party processes.  The compile test (only when MP_SPDZ_ROOT is set) runs
`compile.py -M -E ring ff_matched mini` and nothing else.  The optional plaintext-emulation test
(FF_MATCHED_EMULATION=1, needs emulate.x + torch) executes a mini build in the clear; it is a logic check,
not an MPC run."""
import ast
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FF = ROOT / "mpc" / "programs" / "ff"
SOURCE = FF / "ff_matched.mpc"
SMOKE = FF / "ff_train_smoke.mpc"
PRESCALE = FF / "ff_prescale.mpc"
RUNNER = ROOT / "scripts" / "run_secure_ff_matched.sh"
MP_SPDZ_ROOT = os.environ.get("MP_SPDZ_ROOT", "")

FROM_PRESCALE = ("rsqrt_newton", "rows_max_abs", "l2_normalize_rows_v1", "softplus_and_sigmoid",
                 "negative_from_offset", "load_model", "affine_relu")
FROM_SMOKE = ("candidate_from_bits", "select_first_accepted", "secure_offsets", "onehot", "embed_row")


def functions(text):
    lines = text.splitlines(keepends=True)
    return {n.name: "".join(lines[n.lineno - 1:n.end_lineno]).rstrip() for n in ast.parse(text).body
            if isinstance(n, ast.FunctionDef)}


def nested(text, outer, inner):
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.FunctionDef) and n.name == outer:
            for m in ast.walk(n):
                if isinstance(m, ast.FunctionDef) and m.name == inner:
                    return m
    raise KeyError(inner)


def strip_diag(fn):
    """Remove `if DIAG:` blocks (diagnostics of the smoke program) from a function AST."""
    class T(ast.NodeTransformer):
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == "DIAG":
                return None
            self.generic_visit(node)
            return node
    return ast.dump(T().visit(fn))


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text()
        cls.fns = functions(cls.text)

    def test_validated_functions_are_byte_identical(self):
        prescale, smoke = functions(PRESCALE.read_text()), functions(SMOKE.read_text())
        for name in FROM_PRESCALE:
            self.assertEqual(self.fns[name], prescale[name], name)
            self.assertEqual(self.fns[name], smoke[name], name)
        for name in FROM_SMOKE:
            self.assertEqual(self.fns[name], smoke[name], name)

    def test_sampler_constants_identical(self):
        smoke = SMOKE.read_text()
        for line in ("N_BITS, TRIES = 8, 10", "MOD9_WEIGHTS = [pow(2, i, 9) for i in range(N_BITS)]"):
            self.assertIn(line, smoke)
            self.assertIn(line, self.text)

    def test_train_layer_equals_the_validated_smoke_step_without_diagnostics(self):
        ours = ast.dump(nested(self.text, "train_batch", "train_layer"))
        self.assertEqual(ours, strip_diag(_smoke_train_layer()))

    def test_fixed_configuration_unchanged(self):
        self.assertIn("sfix.set_precision(16, 31)", self.text)
        self.assertNotIn("use_trunc_pr", self.text)
        self.assertNotIn("program.set_bit_length", self.text)
        self.assertNotIn("set_ring", self.text)
        self.assertNotIn("ring_size", self.text)

    def test_profiles_and_schedule(self):
        self.assertIn("'full': (5000, 1000, 1000, 128, 5, 50)", self.text)
        self.assertIn("'mini': (20, 10, 10, 8, 2, 5)", self.text)
        self.assertIn("PROFILE = program.args[1] if len(program.args) > 1 else 'full'", self.text)
        self.assertIn("THETA = 2.0", self.text)
        self.assertIn("LR = 0.01", self.text)

    def test_update_constants_are_exact_pairs_for_both_batch_sizes(self):
        import math
        for B, shift in ((128, 13), (8, 9), (4, 8)):
            s = int(math.floor(math.log(1.0 / (0.01 / B), 2)))
            a = (0.01 / B) * 2 ** s
            self.assertEqual(s, shift)
            self.assertTrue(0.5 <= a < 1.0)
            self.assertLess(abs(round(a * 65536) / 65536 - a) / a, 2e-6)
        self.assertIn("S_SHIFT = int(math.floor(math.log(1.0 / (LR / B), 2)))", self.text)
        self.assertIn("(dW * A_FIX) * S_FIX", self.text)

    def test_every_reveal_is_in_the_approved_disclosure_list(self):
        reveals = [(m.start(), self.text[:m.start()].count("\n") + 1) for m in re.finditer(r"\.reveal\(\)", self.text)]
        allowed = {"losses.reveal()", "val_correct.reveal()", "best[1].reveal()", "best[0].reveal()",
                   "test_correct.reveal()", "failures_total.reveal()"}
        found = set(re.findall(r"(\w+(?:\[\d\])?\.reveal\(\))", self.text))
        self.assertEqual(found, allowed)
        self.assertEqual(len(reveals), 6)

    def test_only_approved_print_labels(self):
        labels = set(re.findall(r"print_ln\('(FFM\.\w+)", self.text))
        self.assertEqual(labels, {"FFM.config", "FFM.train", "FFM.val", "FFM.best", "FFM.test",
                                  "FFM.failures", "FFM.done"})
        self.assertNotIn("print_ln(", "".join(self.fns[n] for n in FROM_PRESCALE + FROM_SMOKE))

    def test_no_diagnostic_mode_and_no_secret_input_of_negatives(self):
        self.assertFalse([n for n in ast.walk(ast.parse(self.text)) if isinstance(n, ast.Name) and n.id == "DIAG"])
        self.assertNotIn("fixed_offsets", self.text)
        inputs = re.findall(r"input_from\(([^)]*)\)|get_input_from\(([^)]*)\)", self.text)
        # inputs: the model (inside load_model), one pixel row and one label per record (owner = position mod 3)
        self.assertIn("owner = (start + r) % 3", self.text)
        self.assertIn("sample_x.input_from(owner, binary=False)", self.text)
        self.assertIn("LAB[r] = sint.get_input_from(owner)", self.text)
        self.assertEqual(len(inputs), 3)          # load_model (params, P0) + pixel row + label per record

    def test_negatives_are_secure_and_fresh_per_batch_and_layer(self):
        body = self.fns["train_batch"]
        self.assertIn("r, fail = secure_offsets(B)", body)
        self.assertIn("yneg = negative_from_offset(yv, r, B)", body)
        self.assertIn("oh_pos, oh_neg = onehot(yv), onehot(yneg)", body)
        self.assertNotIn("reveal", body)
        # used by BOTH layers (train_batch is the only training entry point)
        self.assertEqual(len(re.findall(r"^\s+train_batch\(layer", self.text, re.M)), 2)
        self.assertEqual(self.text.count("get_random_bit(size"), 1)

    def test_layer_two_is_trained_on_frozen_normalised_layer_one(self):
        body = self.fns["train_batch"]
        self.assertIn("H1 = affine_relu(X1, W1, b1, ROWS, C)", body)
        self.assertIn("X2 = l2_normalize_rows_v1(H1, ROWS, C)", body)
        self.assertIn("train_layer(X2, W2, b2, C, C, 'T.L2')", body)
        self.assertIn("train_layer(X1, W1, b1, IMG_PIXELS, C, 'T.L1')", body)
        self.assertNotIn("W1.assign_vector", self.text)       # layer 1 is only modified through train_layer
        self.assertNotIn("b1.assign_vector", self.text)       # (phase 1); never in the layer-2 phase

    def test_final_batch_and_loop_structure(self):
        self.assertIn("@for_range(FULL_BATCHES)", self.text)
        self.assertIn("train_batch(layer, FINAL_BATCH, FULL_BATCHES * FULL_BATCH, params, losses, failures)", self.text)
        self.assertIn("losses.update(losses + loss * (B // FINAL_BATCH))", self.text)
        self.assertEqual(self.text.count("@for_range(EPOCHS)"), 2)

    def test_checkpoint_selection_is_secret_and_strict(self):
        self.assertIn("improved = best[0].less_than(val_correct, 12)", self.text)
        self.assertIn("best[0] = sint(-1)", self.text)
        self.assertIn("sel_w.if_else(W2.get_vector(), W2_best.get_vector())", self.text)
        self.assertIn("W2.assign_vector(W2_best.get_vector())", self.text)
        self.assertNotIn("if_then", self.text)           # no secret-dependent control flow

    def test_inference_is_ten_candidate_all_layer_lowest_index(self):
        body = self.fns["evaluate"]
        self.assertIn("S[i] = h1.dot(h1) + h2.dot(h2)", body)
        self.assertIn("gt = cur > best", body)             # strict: lowest index wins ties
        self.assertIn("for c in range(1, 10)", body)
        self.assertIn("HEADS[c].get_vector()", body)       # PUBLIC candidate heads
        self.assertIn("N1 = l2_normalize_rows_v1(H1, CAND_ROWS, C)", body)


def _smoke_train_layer():
    for n in ast.walk(ast.parse(SMOKE.read_text())):
        if isinstance(n, ast.FunctionDef) and n.name == "train_layer":
            return n
    raise KeyError("train_layer")


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = RUNNER.read_text()

    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(RUNNER)]).returncode, 0)

    def test_run_requires_explicit_confirmation_and_unique_output(self):
        run_branch = self.text[self.text.index("\nrun)"):]
        self.assertIn('[[ "${SECURE_FF_CONFIRM_RUN:-}" == "yes" ]]', run_branch)
        self.assertLess(run_branch.index("SECURE_FF_CONFIRM_RUN"), run_branch.index("Scripts/ring.sh") if
                        "Scripts/ring.sh" in run_branch else len(run_branch))
        self.assertIn("refusing to reuse existing output directory", run_branch)

    def test_preflight_and_compile_never_start_parties(self):
        pre = self.text[self.text.index("\npreflight)"):self.text.index("\ncompile)")]
        comp = self.text[self.text.index("\ncompile)"):self.text.index("\nrun)")]
        for branch in (pre, comp):
            self.assertNotIn("ring.sh", branch)
            self.assertNotIn("RUN_CMD", branch)
            self.assertNotIn("replicated-ring-party.x\"", branch.replace("[[ -x", ""))
        self.assertIn("COMPILE ONLY", comp)

    def test_uses_isolated_inputs_and_pinned_commit(self):
        self.assertIn('-IF "$BUNDLE/Input"', self.text)
        self.assertIn("113c4e47dd94bca9ecab029d2f0abe649bea5c52", self.text)
        self.assertNotIn("Player-Data/Input", self.text.replace("Input-P*-0 is neither", ""))
        self.assertIn("compile.py -M -E ring ff_matched", self.text)


@unittest.skipUnless(MP_SPDZ_ROOT and (Path(MP_SPDZ_ROOT) / "compile.py").exists(), "MP_SPDZ_ROOT not set")
class CompileOnlyTests(unittest.TestCase):
    def test_mini_profile_compiles(self):
        target = Path(MP_SPDZ_ROOT) / "Programs" / "Source" / "ff_matched.mpc"
        target.write_text(SOURCE.read_text())
        env = {k: v for k, v in os.environ.items() if k != "DEBUG"}
        proc = subprocess.run(["python3", "compile.py", "-M", "-E", "ring",
                               "ff_matched", "mini"], cwd=MP_SPDZ_ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:] + proc.stdout[-500:])
        self.assertTrue((Path(MP_SPDZ_ROOT) / "Programs" / "Schedules" / "ff_matched-mini.sch").exists())


@unittest.skipUnless(os.environ.get("FF_MATCHED_EMULATION") == "1" and MP_SPDZ_ROOT
                     and (Path(MP_SPDZ_ROOT) / "emulate.x").exists(), "set FF_MATCHED_EMULATION=1 and build emulate.x")
class PlaintextEmulationLogicTests(unittest.TestCase):
    def test_mini_emulation_matches_the_reference_trajectory(self):
        venv = Path.home() / "venvs" / "mp-spdz-ml" / "bin" / "python"
        with tempfile.TemporaryDirectory() as tmp:
            bundle, out = Path(tmp) / "bundle", Path(tmp) / "emu"
            subprocess.run([str(venv), str(ROOT / "scripts/prepare_secure_ff_matched.py"), "--seed", "42",
                            "--profile", "mini", "--output-dir", str(bundle)], check=True, capture_output=True)
            proc = subprocess.run(["python3", str(ROOT / "scripts/ff_matched_emulation_check.py"), "--bundle",
                                   str(bundle), "--out-dir", str(out)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
            lines = [l for l in proc.stdout.splitlines() if l.startswith("FFM.")]
            self.assertIn("FFM.done", lines)
            self.assertIn("FFM.failures count=0", lines)
            losses = [float(re.search(r"weighted_loss=([\d.]+)", l).group(1)) for l in lines if "FFM.train" in l]
            # plaintext reference range (independent negatives, float): see docs; loose structural band
            for got, want in zip(losses, (9.79, 7.69, 10.33, 10.25)):
                self.assertAlmostEqual(got, want, delta=0.35)


if __name__ == "__main__":
    unittest.main()
