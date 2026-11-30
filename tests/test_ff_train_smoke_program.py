"""Static, input-generation and compile tests for mpc/programs/ff/ff_train_smoke.mpc."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mpc" / "programs" / "ff" / "ff_train_smoke.mpc"
PRESCALE = ROOT / "mpc" / "programs" / "ff" / "ff_prescale.mpc"
FIX = ROOT / "results" / "mpc" / "ff" / "training_smoke" / "SECURE-FF-TRAIN-SMOKE-v1" / "fixtures"
MP_SPDZ_ROOT = os.environ.get("MP_SPDZ_ROOT", "")

COPIED = ("rsqrt_newton", "rows_max_abs", "l2_normalize_rows_v1", "softplus_and_sigmoid",
          "negative_from_offset", "load_model", "affine_relu")
SECRET_FUNCTIONS = ("candidate_from_bits", "select_first_accepted", "secure_offsets", "onehot", "embed_row",
                    "rsqrt_newton", "rows_max_abs", "l2_normalize_rows_v1", "softplus_and_sigmoid",
                    "negative_from_offset", "affine_relu")


def function_body(text, name):
    start = text.index(f"def {name}(")
    m = re.search(r"\n(?=\S)", text[start + 1:])
    return text[start: start + 1 + m.start()].rstrip() if m else text[start:].rstrip()


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text()
        cls.prescale = PRESCALE.read_text()

    def test_validated_functions_are_copied_verbatim(self):
        for name in COPIED:
            self.assertEqual(function_body(self.text, name), function_body(self.prescale, name), name)

    def test_fixed_configuration_unchanged(self):
        self.assertIn("sfix.set_precision(16, 31)", self.text)
        for forbidden in ("use_trunc_pr", "round_nearest", "set_bit_length", "use_edabit", "program.use_split"):
            self.assertNotIn(forbidden, self.text)

    def test_secret_functions_never_open_values(self):
        for fn in SECRET_FUNCTIONS:
            body = function_body(self.text, fn)
            self.assertNotIn("reveal", body, fn)
            self.assertNotIn("print_ln", body, fn)

    def test_sampler_does_fixed_work_with_no_secret_dependent_control_flow(self):
        for fn in ("candidate_from_bits", "select_first_accepted", "secure_offsets", "onehot"):
            code = "\n".join(l for l in function_body(self.text, fn).splitlines()
                             if not l.strip().startswith(("#",)))
            body = code.split('"""')[-1]                       # strip docstring
            self.assertIsNone(re.search(r"^\s*(if|while|break|return .* if )\b", body, re.M), fn)
        sel = function_body(self.text, "secure_offsets")
        self.assertIn("for _ in range(TRIES)", sel)              # compile-time constant: 10 tries, always all
        self.assertIn("sint.get_random_bit(size=n)", sel)         # fresh protocol bits for every try and bit
        self.assertIn("N_BITS, TRIES = 8, 10", self.text)
        self.assertNotIn("import random", self.text)
        self.assertNotIn("random.", self.text.replace("get_random_bit", ""))
        sf = function_body(self.text, "select_first_accepted")
        self.assertIn("first = accept * none_yet", sf)            # secret selection by arithmetic
        self.assertIn("return result + none_yet, none_yet", sf)   # fallback r = 1 and failure flag

    def test_accept_threshold_and_modulus(self):
        body = function_body(self.text, "candidate_from_bits")
        self.assertIn("accept = 1 - b[2] * b[3] * b[4] * b[5] * b[6] * b[7]", body)   # u < 252
        self.assertIn("MOD9_WEIGHTS[i] * b[i]", body)
        self.assertIn("less_than(9, 6)", body)
        self.assertIn("less_than(18, 6)", body)
        self.assertIn("less_than(27, 6)", body)

    def test_embedding_overwrites_first_ten_features_with_secret_onehot(self):
        body = function_body(self.text, "embed_row")
        self.assertIn("for j in range(10)", body)
        self.assertIn("sfix._new(oh[j][idx] * 65536)", body)
        self.assertIn("IMG.get_vector(image_index * IMG_PIXELS, IMG_PIXELS)", body)
        self.assertEqual(function_body(self.text, "onehot").count("equal(j, bit_length=6)"), 1)

    def test_negative_rows_use_the_secure_negative_label(self):
        train = self.text[self.text.index("elif MODE == 'train'"):]
        self.assertIn("yneg = negative_from_offset(yv, r, B)", train)
        self.assertIn("embed_row(X1, IMG, i, B + i, oh_neg, i)", train)
        self.assertIn("embed_row(X1, IMG, i, i, oh_pos, i)", train)

    def test_training_step_design(self):
        step = self.text[self.text.index("    def train_layer("):self.text.index("    losses = {}")]
        self.assertLess(step.index("G[i] = h.dot(h)"), step.index("softplus_and_sigmoid"))   # goodness first
        self.assertIn("H.assign_vector(z * (z > 0))", step)                                  # strict ReLU
        self.assertIn("coef.assign_vector(SG.get_vector(0, B) * (-2), 0)", step)
        self.assertIn("coef.assign_vector(SG.get_vector(B, B) * 2, B)", step)
        self.assertIn("(dW * A_FIX) * S_FIX", step)
        self.assertNotIn("INV_B", step.replace("loss = SP.get_vector().sum() * INV_B", ""))  # 1/B only in the loss
        self.assertIn("l2_normalize_rows_v1(H1, ROWS, C)", self.text)
        self.assertNotIn("l2_normalize_v0", self.text)
        self.assertEqual(self.text.count("W1.assign_vector") + self.text.count("W2.assign_vector"), 0)
        # each layer step touches only its own parameters
        self.assertEqual(len(re.findall(r"\bW2\b", step)), 0)

    def test_openings_outside_diagnostics_are_aggregates(self):
        train = self.text[self.text.index("elif MODE == 'train'"):]
        for line in train.splitlines():
            if "show(" in line and "AGG." not in line:
                stripped = line.strip()
                idx = train.index(line)
                before = train[max(0, idx - 300):idx]
                self.assertTrue("if DIAG:" in before or stripped.startswith("show(tag"), line)
        self.assertIn("show('AGG.loss_%s' % name, value.reveal())", train)
        self.assertIn("show('AGG.failures', fail.sum().reveal())", train)
        embed = self.text[self.text.index("elif MODE == 'embed'"):self.text.index("elif MODE == 'train'")]
        det_part, _, prod_part = embed.partition("    else:                                               # prod")
        self.assertIn("if SUB in ('det', 'rand')", det_part)
        for key in ("E.y", "E.r", "E.yneg", "E.onehot_neg", "E.xneg", "E.xpos"):
            self.assertNotIn(f"show('{key}'", prod_part, key)
        self.assertEqual(set(re.findall(r"show\('(AGG\.\w+)'", prod_part)),
                         {"AGG.one_active", "AGG.index_ok", "AGG.neg_differs", "AGG.tail_ok", "AGG.failures"})


class InputGenerationTests(unittest.TestCase):
    def generate(self, mode, *extra):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "bundle"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_train_smoke.py"),
                            "--output-dir", str(out), "--mode", mode, *extra], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return out, json.loads((out / "metadata.json").read_text())

    def test_sampler_det_input_shape(self):
        out, meta = self.generate("sampler_det")
        lines = (out / "Input-P0-0").read_text().splitlines()
        self.assertEqual(len(lines), 80)
        n = int(meta["program_args"][2])
        self.assertTrue(all(len(l.split()) == n for l in lines))
        self.assertTrue(set(" ".join(lines).split()) <= {"0", "1"})

    def test_embed_inputs_and_ownership(self):
        out, meta = self.generate("embed_det")
        self.assertEqual(meta["token_counts"], [90, 90 * 784, 90])
        out, meta = self.generate("embed_rand")
        self.assertEqual(meta["token_counts"], [90, 90 * 784, 0])
        out, meta = self.generate("embed_prod_zeros")
        self.assertEqual(set((out / "Input-P0-0").read_text().split()), {"0"})
        self.assertTrue(all(re.fullmatch(r"\d", t) for t in (out / "Input-P0-0").read_text().split()))

    @unittest.skipUnless((FIX / "scenarios.json").exists(), "fixtures not generated")
    def test_train_inputs(self):
        out, meta = self.generate("train", "--fixtures", str(FIX), "--scenario", "S1_init_L12")
        self.assertEqual(meta["token_counts"], [784 * 128 + 128 + 128 * 128 + 128, 128 * 784 + 128, 128])
        out, meta = self.generate("train", "--fixtures", str(FIX), "--scenario", "S5_init_L12_secure")
        self.assertEqual(meta["program_args"], ["train", "diag", "L12", "128", "secure"])
        labels = (out / "Input-P1-0").read_text().splitlines()[-1].split()
        self.assertTrue(all(re.fullmatch(r"\d", t) for t in labels))

    def test_never_overwrites_and_avoids_player_data(self):
        out, _ = self.generate("sampler_det")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_train_smoke.py"),
                            "--output-dir", str(out), "--mode", "sampler_det"], capture_output=True)
        self.assertNotEqual(r.returncode, 0)
        code = "\n".join(l for l in (ROOT / "scripts" / "run_ff_train_smoke.sh").read_text().splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertIn("-IF", code)
        self.assertNotIn("Player-Data", code)


@unittest.skipUnless(MP_SPDZ_ROOT and (Path(MP_SPDZ_ROOT) / "compile.py").exists(), "MP_SPDZ_ROOT not set")
class CompileTests(unittest.TestCase):
    def test_all_modes_compile(self):
        target = Path(MP_SPDZ_ROOT) / "Programs" / "Source" / "ff_train_smoke.mpc"
        target.write_bytes(SOURCE.read_bytes())
        for args in (("sampler", "det", "429"), ("sampler", "bits", "20"), ("sampler", "dist", "90"),
                     ("embed", "det", "9"), ("embed", "rand", "9"), ("embed", "prod", "9"),
                     ("train", "diag", "L12", "8", "fixed"), ("train", "prod", "L2", "8", "secure"),
                     ("train", "diag", "L1", "8", "secure")):
            r = subprocess.run([sys.executable, "compile.py", "-M", "-E", "ring", "ff_train_smoke", *args],
                               cwd=MP_SPDZ_ROOT, capture_output=True, text=True,
                               env={k: v for k, v in os.environ.items() if k != "DEBUG"})
            self.assertEqual(r.returncode, 0, f"{args}: {r.stderr[-1500:]}")
            self.assertIn("Program requires at most", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
