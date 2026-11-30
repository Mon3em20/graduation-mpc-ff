"""Static, input-generation and (when available) compile tests for ff_tiny.mpc."""
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mpc" / "programs" / "ff" / "ff_tiny.mpc"
SPEC = importlib.util.spec_from_file_location(
    "prepare_ff_tiny", ROOT / "scripts" / "prepare_ff_tiny.py")
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)
MP_SPDZ_ROOT = os.environ.get("MP_SPDZ_ROOT", "")


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text()

    def test_pinned_fixed_point_configuration(self):
        self.assertIn("sfix.set_precision(16, 31)", self.text)
        self.assertNotIn("use_trunc_pr", self.text)      # truncation default untouched
        self.assertNotIn("round_nearest", self.text)

    def test_strict_positive_relu(self):
        self.assertIn("mask = z > 0", self.text)
        self.assertNotIn("0 <= ", self.text)             # ml.relu_prime would be wrong at 0

    def test_goodness_precedes_normalisation_in_layer_update(self):
        update = self.text[self.text.index("def layer_update"):
                           self.text.index("def frozen_forward_normalized")]
        self.assertIn("goodness(H, G, dout)", update)
        self.assertNotIn("l2_scale", update)             # no normalisation inside training step
        self.assertLess(update.index("goodness(H, G, dout)"),
                        update.index("softplus_and_sigmoid"))

    def test_no_backpropagation_across_layers(self):
        update = self.text[self.text.index("def layer_update"):
                           self.text.index("def frozen_forward_normalized")]
        # the step only touches its own layer's W[l] / bias[l]
        self.assertEqual(sorted(set(re.findall(r"W\[(\w+)\]", update))), ["l"])
        self.assertEqual(sorted(set(re.findall(r"bias\[(\w+)\]", update))), ["l"])
        self.assertNotIn("l + 1", update.split("# SGD")[0].split("dZ = ")[-1])

    def test_threshold_loss_and_lr_constants(self):
        self.assertIn("THETA = 2.0", self.text)
        self.assertIn("LR = cfix(0.05)", self.text)
        self.assertIn("INV_B = cfix(1.0 / B)", self.text)

    def test_stable_softplus_uses_only_nonpositive_exponent(self):
        body = self.text[self.text.index("def softplus_and_sigmoid"):
                         self.text.index("def l2_scale")]
        self.assertIn("-a * LOG2E", body)
        self.assertIn("exp2_fx(", body)

    def test_reveals_outside_diagnostics_are_aggregates_only(self):
        """Every show(...) must sit in a components block, a DIAG guard, or be AGG.*"""
        lines = self.text.splitlines()
        for number, line in enumerate(lines):
            stripped = line.strip()
            if not stripped.startswith("show(") and "show(tag" not in stripped:
                continue
            if "'AGG." in stripped:
                continue
            indent = len(line) - len(line.lstrip())
            guarded = False
            for previous in reversed(lines[:number]):
                prev_indent = len(previous) - len(previous.lstrip())
                if previous.strip() and prev_indent < indent:
                    if previous.strip() in ("if DIAG:", "if MODE == 'components':"):
                        guarded = True
                        break
                    indent = prev_indent
            self.assertTrue(guarded, f"unguarded reveal at line {number + 1}: {stripped}")


class InputGenerationTests(unittest.TestCase):
    def generate(self, mode):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        out = Path(directory.name) / "bundle"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_tiny.py"),
                        "--output-dir", str(out), "--mode", mode],
                       check=True, capture_output=True)
        return out

    def test_train_bundle_counts_and_ownership(self):
        out = self.generate("train")
        counts = [len((out / f"Input-P{p}-0").read_text().split()) for p in range(3)]
        # P0: W1(6)+b1(3)+W2(6)+b2(2)=17 ; P1: x_pos 4 ; P2: x_neg 4
        self.assertEqual(counts, [17, 4, 4])
        self.assertEqual((out / "Input-P1-0").read_text().split(),
                         ["1.0", "0.5", "0.5", "1.5"])
        self.assertEqual((out / "Input-P2-0").read_text().split(),
                         ["-0.5", "0.5", "0.5", "0.0"])
        first = (out / "Input-P0-0").read_text().splitlines()[0].split()
        self.assertEqual(first, ["1.0", "-1.0", "0.5", "0.5", "1.5", "-1.0"])  # W1 [in,out]

    def test_component_bundle_counts(self):
        out = self.generate("components")
        counts = [len((out / f"Input-P{p}-0").read_text().split()) for p in range(3)]
        self.assertEqual(counts, [8, 17, 18])

    def test_generation_is_deterministic_and_never_overwrites(self):
        a, b = self.generate("train"), self.generate("train")
        self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(a.glob("Input-P*-0"))},
                         {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(b.glob("Input-P*-0"))})
        again = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ff_tiny.py"),
                                "--output-dir", str(a), "--mode", "train"],
                               capture_output=True)
        self.assertNotEqual(again.returncode, 0)

    def test_input_counts_match_program_consumption(self):
        text = SOURCE.read_text()
        # train mode: party 0 reads W then bias, layer by layer (W1,b1,W2,b2),
        # matching prepare_ff_tiny.streams_for("train"); party 1 xp; party 2 xn.
        self.assertIn("for l in range(2):\n        W[l].input_from(0, binary=False)\n"
                      "        bias[l].input_from(0, binary=False)", text)
        self.assertIn("xp.input_from(1, binary=False)", text)
        self.assertIn("xn.input_from(2, binary=False)", text)

    def test_does_not_touch_player_data(self):
        script = (ROOT / "scripts" / "run_ff_tiny.sh").read_text()
        code = "\n".join(line for line in script.splitlines()
                         if not line.lstrip().startswith("#"))
        self.assertIn("-IF", code)
        self.assertNotIn("Player-Data", code)


@unittest.skipUnless(MP_SPDZ_ROOT and (Path(MP_SPDZ_ROOT) / "compile.py").exists(),
                     "MP_SPDZ_ROOT not set; compile test skipped")
class CompileTests(unittest.TestCase):
    def compile(self, *args):
        target = Path(MP_SPDZ_ROOT) / "Programs" / "Source" / "ff_tiny.mpc"
        target.write_bytes(SOURCE.read_bytes())
        return subprocess.run(
            [sys.executable, "compile.py", "-M", "-R", "64", "ff_tiny", *args],
            cwd=MP_SPDZ_ROOT, capture_output=True, text=True, env={
                k: v for k, v in os.environ.items() if k != "DEBUG"})

    def test_all_modes_compile(self):
        for args in (("components",), ("train", "diag"), ("train", "prod")):
            result = self.compile(*args)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertIn("Program requires at most", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
