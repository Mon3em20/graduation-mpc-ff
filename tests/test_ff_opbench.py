"""FF-OPBENCH source checks (text only: never compiles or runs MP-SPDZ)."""
import subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPB = ROOT / "mpc" / "programs" / "ff" / "ff_opbench.mpc"
MATCHED = ROOT / "mpc" / "programs" / "ff" / "ff_matched.mpc"


class OpbenchTests(unittest.TestCase):
    def test_generated_file_is_current(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_ff_opbench.py"), "--check"])
        self.assertEqual(r.returncode, 0, "run scripts/build_ff_opbench.py")

    def test_helpers_are_verbatim_copies(self):
        src, out = MATCHED.read_text(), OPB.read_text()
        for name in ("def rsqrt_newton", "def rows_max_abs", "def l2_normalize_rows_v1", "def softplus_and_sigmoid",
                     "def negative_from_offset", "def candidate_from_bits", "def select_first_accepted",
                     "def secure_offsets", "def onehot"):
            a = src.index(name)
            body = src[a:src.index("\n\n\n", a)]
            self.assertIn(body, out, name)

    def test_no_private_inputs_and_nothing_secret_opened(self):
        out = OPB.read_text()
        self.assertNotIn("input_from", out)
        self.assertNotIn("get_input_from", out)
        self.assertEqual(out.count(".reveal()"), 1)      # the single synthetic checksum


if __name__ == "__main__":
    unittest.main()
