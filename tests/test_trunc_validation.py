"""Static/plaintext tests of the TRUNC-INV tooling (no MPC is compiled or run)."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))
import trunc_vectors as TV
import trunc_analyze as TA


class T(unittest.TestCase):
    def test_vectors_deterministic_and_in_sfix_range(self):
        a, b = TV.build(), TV.build()
        self.assertEqual(a, b)
        for n, t in a.items():
            vals = [x for k in ('a', 'b') if k in t for x in t[k]] + [x for k in ('A', 'B') if k in t for row in t[k] for x in row]
            self.assertTrue(all(abs(v) < 16384 * 65536 for v in vals), n)       # MP-SPDZ constant range [-2^14, 2^14)

    def test_reference_is_exact_for_linear_ops(self):
        t = TV.build()['mul_repeat_pos']
        self.assertAlmostEqual(TA.reference(t)[0], t['a'][0] * t['b'][0] / 2 ** 32, places=15)

    def test_signed_conversion(self):
        self.assertEqual(TA.signed(2 ** 64 - 5), -5)

    def test_programs_use_no_private_data(self):
        for p in (ROOT / "mpc/programs/validation").glob("*.mpc"):
            import re
            text = re.sub(r'^""".*?"""', "", p.read_text(), count=1, flags=re.S)
            for bad in ("input_from", "Input-P", "Player-Data", "mnist"):
                self.assertNotIn(bad, text, p.name)


if __name__ == "__main__":
    unittest.main()
