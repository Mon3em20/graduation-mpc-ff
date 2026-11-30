"""Static, input-generation and compile tests for mpc/programs/ff/ff_prescale.mpc."""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mpc" / "programs" / "ff" / "ff_prescale.mpc"
AUDIT = ROOT / "results" / "mpc" / "ff" / "pre_scaling" / "SECURE-FF-PRESCALE-v1" / "audit"
MP_SPDZ_ROOT = os.environ.get("MP_SPDZ_ROOT", "")
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_prescale_reference as R  # noqa: E402


def function_body(text, name):
    start = text.index(f"def {name}(")
    match = re.search(r"\n(?=\S)", text[start + 1:])
    return text[start: start + 1 + match.start()] if match else text[start:]


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text()

    def test_fixed_configuration_unchanged(self):
        self.assertIn("sfix.set_precision(16, 31)", self.text)
        for forbidden in ("use_trunc_pr", "round_nearest", "set_bit_length", "use_edabit", "program.use_split"):
            self.assertNotIn(forbidden, self.text)

    def test_secret_computations_never_open_values(self):
        """Normalisation, argmax, negative generation and the forward pass contain no reveal()."""
        for fn in ("rsqrt_newton", "l2_normalize_rows_v1", "rows_max_abs", "secure_offsets",
                   "negative_from_offset", "argmax_first", "affine_relu", "forward_all_layers",
                   "softplus_and_sigmoid"):
            self.assertNotIn("reveal", function_body(self.text, fn), fn)
            self.assertNotIn("print_ln", function_body(self.text, fn), fn)

    def test_no_secret_dependent_python_branches_in_secure_functions(self):
        for fn in ("l2_normalize_rows_v1", "rows_max_abs", "secure_offsets", "argmax_first", "negative_from_offset"):
            body = function_body(self.text, fn)
            code = "\n".join(l for l in body.splitlines()
                             if not l.strip().startswith(("#", '"""')))
            self.assertIsNone(re.search(r"^\s+if (?!.*\bint\b)", code.split('"""')[-1], re.M), fn)

    def test_stable_normalisation_design(self):
        body = function_body(self.text, "l2_normalize_rows_v1")
        self.assertIn("rows_max_abs", body)
        self.assertIn("2.0 ** -8", body)                 # prescale threshold
        self.assertIn("255 * small", body)               # exact power-of-two prescale 2^8
        self.assertIn("nz.if_else(m * c, 1)", body)      # no division by zero
        self.assertIn("nz.if_else(S.get_vector(), 1)", body)   # no sqrt of zero
        self.assertIn("rsqrt_newton", body)

    def test_old_scheme_kept_only_as_characterisation(self):
        self.assertIn("def l2_normalize_v0", self.text)
        # the old scheme appears only in its own definition, the batch wrapper used by the
        # `norm` diagnostic, and the `normbench v0` cost mode
        self.assertNotIn("l2_normalize_rows_v0", function_body(self.text, "forward_all_layers"))
        self.assertNotIn("l2_normalize_v0", function_body(self.text, "forward_all_layers"))

    def test_negative_generation_design(self):
        body = function_body(self.text, "secure_offsets")
        self.assertIn("sint.get_random_bit", body)       # real MP-SPDZ API (Compiler/types.py)
        self.assertIn("TRIES", body)
        self.assertNotIn("random.", self.text.replace("get_random_bit", ""))   # no plaintext PRNG
        self.assertNotIn("import random", self.text)
        self.assertIn("N_BITS, TRIES = 8, 10", self.text)
        self.assertIn("MOD9_WEIGHTS = [pow(2, i, 9) for i in range(N_BITS)]", self.text)

    def test_inference_uses_all_layer_goodness_and_label_embedding(self):
        infer = self.text[self.text.index("elif MODE == 'infer'"):]
        self.assertIn("goods[0].get_vector() + goods[1].get_vector()", infer)
        self.assertIn("sfix(1.0 if j == c else 0.0)", infer)      # add_label: zero first 10, one at c
        self.assertIn("for j in range(10)", infer)
        self.assertIn("better = cand > best_val", infer)           # strict '>': lowest label wins ties
        self.assertIn("best_idx = better.if_else(c, best_idx)", infer)
        body = function_body(self.text, "forward_all_layers")
        self.assertLess(body.index("G[r] = h.dot(h)"), body.index("normalize_rows(H, rows, C)"))  # goodness BEFORE normalising

    def test_strict_relu_in_forward(self):
        self.assertIn("H.assign_vector(z * (z > 0))", self.text)

    def test_prod_modes_open_only_aggregates(self):
        block = self.text[self.text.index("elif MODE == 'infer'"):]
        diag_part, _, prod_part = block.partition("    else:\n        show('AGG.pred'")
        self.assertIn("    if DIAG:", diag_part)
        self.assertIn("show('I.pred'", diag_part)
        self.assertNotIn("show(", prod_part.split("\n")[0].replace("AGG.pred", ""))
        self.assertIn("show('AGG.pred'", block)
        neg = self.text[self.text.index("elif MODE == 'negative'"):self.text.index("elif MODE == 'forward'")]
        mapping, _, random_part = neg.partition("    else:\n        r, fail = secure_offsets")
        self.assertIn("show('G.y'", mapping)             # public synthetic mapping fixture
        for key in ("G.y", "G.neg", "G.offsets", "G.hist"):
            idx = random_part.index(f"show('{key}'")
            self.assertIn("if DIAG:", random_part[max(0, idx - 400):idx], key)
        # outside DIAG only aggregates
        self.assertIn("show('AGG.violations'", random_part)
        self.assertIn("show('AGG.failures'", random_part)


class InputGenerationTests(unittest.TestCase):
    def generate(self, mode, *extra):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        out = Path(directory.name) / "bundle"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_prescale.py"),
                            "--output-dir", str(out), "--mode", mode, *extra],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return out, json.loads((out / "metadata.json").read_text())

    def test_norm_and_math_counts(self):
        _, meta = self.generate("norm")
        self.assertEqual(meta["token_counts"], [0, 0, 19 * 128])
        _, meta = self.generate("math")
        self.assertEqual(meta["token_counts"], [75, 28, 80])

    def test_negative_inputs_are_integers_and_complete(self):
        out, meta = self.generate("negative_mapping")
        self.assertEqual(meta["token_counts"], [90, 90, 0])
        tokens = (out / "Input-P0-0").read_text().split()
        self.assertTrue(all(re.fullmatch(r"\d", t) for t in tokens))
        out, meta = self.generate("negative")
        self.assertEqual(meta["token_counts"], [9000, 0, 0])
        self.assertEqual(meta["program_args"], ["negative", "diag", "9000"])

    @unittest.skipUnless((AUDIT / "ff_model_seed42.json").exists(), "audit fixtures missing")
    def test_model_inputs_layout_and_ownership(self):
        extra = ("--model", str(AUDIT / "ff_model_seed42.json"), "--images", str(AUDIT / "mnist_test_subset_seed42.json"))
        out, meta = self.generate("infer", *extra)
        self.assertEqual(meta["token_counts"], [784 * 128 + 128 + 128 * 128 + 128, 8 * 784, 0])
        out2, meta2 = self.generate("forward", *extra)
        self.assertEqual(meta2["token_counts"], [116992, 4 * 784, 0])
        self.assertEqual(meta["sha256"]["Input-P0-0"], meta2["sha256"]["Input-P0-0"])   # same model
        lines = (out2 / "Input-P1-0").read_text().splitlines()
        row0 = [float(x) for x in lines[0].split()]
        self.assertEqual(row0[:10].count(1.0), 1)                  # label embedded in pos row

    def test_never_overwrites(self):
        out, _ = self.generate("norm")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_prescale.py"),
                            "--output-dir", str(out), "--mode", "norm"], capture_output=True)
        self.assertNotEqual(r.returncode, 0)

    def test_runner_avoids_player_data(self):
        script = (ROOT / "scripts" / "run_ff_prescale.sh").read_text()
        code = "\n".join(l for l in script.splitlines() if not l.lstrip().startswith("#"))
        self.assertIn("-IF", code)
        self.assertNotIn("Player-Data", code)


@unittest.skipUnless(MP_SPDZ_ROOT and (Path(MP_SPDZ_ROOT) / "compile.py").exists(),
                     "MP_SPDZ_ROOT not set; compile tests skipped")
class CompileTests(unittest.TestCase):
    def compile(self, *args):
        target = Path(MP_SPDZ_ROOT) / "Programs" / "Source" / "ff_prescale.mpc"
        target.write_bytes(SOURCE.read_bytes())
        return subprocess.run([sys.executable, "compile.py", "-M", "-E", "ring", "ff_prescale", *args],
                              cwd=MP_SPDZ_ROOT, capture_output=True, text=True,
                              env={k: v for k, v in os.environ.items() if k != "DEBUG"})

    def test_all_modes_compile(self):
        for args in (("norm", "diag"), ("normbench", "v0"), ("normbench", "v1"), ("math", "diag"),
                     ("negative", "mapping", "90"), ("negative", "diag", "90"), ("negative", "prod", "90"),
                     ("forward", "diag"), ("infer", "diag", "1"), ("infer", "prod", "1")):
            r = self.compile(*args)
            self.assertEqual(r.returncode, 0, f"{args}: {r.stderr[-1500:]}")
            self.assertIn("Program requires at most", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
