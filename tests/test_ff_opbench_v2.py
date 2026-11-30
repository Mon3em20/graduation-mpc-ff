"""FF-OPBENCH-v2 STATIC tests: text/pure-Python only.  Nothing here compiles, emulates or runs any MP-SPDZ program,
and nothing proves that the programs compile -- that is the first step of the (not yet authorised) synthetic run."""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ffob_reference as ref   # noqa: E402
import ffob_parse_log as plog  # noqa: E402

D = ROOT / "mpc" / "programs" / "ff" / "opbench_v2"
MATCHED = (ROOT / "mpc" / "programs" / "ff" / "ff_matched.mpc").read_text()
GROUP_FILES = sorted(p for p in D.glob("ffob_*.mpc") if p.name != "ffob_selftest.mpc")
EXPECTED = json.loads((D / "ffob_selftest_expected.json").read_text())


class Isolation(unittest.TestCase):
    def test_generated_files_current(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_ff_opbench_v2.py"), "--check"])
        self.assertEqual(r.returncode, 0, "run scripts/build_ff_opbench_v2.py")

    def test_one_group_per_file_one_timer(self):
        self.assertGreaterEqual(len(GROUP_FILES), 20)
        for p in GROUP_FILES:
            t = p.read_text()
            name = p.stem[len("ffob_"):]
            self.assertIn(f"GROUP = '{name}'", t)
            self.assertEqual(len(re.findall(r"^\s*start_timer\(", t, re.M)), 1, p.name)
            self.assertEqual(len(re.findall(r"^\s*stop_timer\(", t, re.M)), 1, p.name)
            self.assertEqual(t.count("start_timer(1)"), 1)
            # the operator sits strictly between start and stop, in op mode only
            body = t.split("if MODE == 'op':")[1].split("else:")[0]
            self.assertLess(body.index("start_timer(1)"), body.index("RES ="))
            self.assertLess(body.index("RES ="), body.index("stop_timer(1)"))
            self.assertIn("RES = ", t.split("else:")[1].split("# ----")[0])      # null mode: a template, not the operator

    def test_modes_share_identical_setup_and_check(self):
        for p in GROUP_FILES:
            t = p.read_text()
            self.assertIn("assert MODE in ('op', 'null')", t)
            pre = t.split("if MODE == 'op':")[0]
            post = t.split("# ---- sanity check")[1]
            self.assertNotIn("MODE ==", post)                       # the check path is mode-independent
            self.assertEqual(post.count(".reveal()"), 2 + 0, p.name)  # sum and sumsq only
            self.assertNotIn("print_ln('FFOB.check", pre)

    def test_every_group_has_operation_mapping(self):
        for k, g in EXPECTED["groups"].items():
            self.assertTrue(g["mapping"].strip(), k)
        mapped = {"rows_max_abs": "def rows_max_abs", "l2norm_train": "def l2_normalize_rows_v1", "softplus_sigmoid": "def softplus_and_sigmoid",
                  "neg_sampler": "def secure_offsets", "neg_from_offset": "def negative_from_offset", "onehot_pos": "def onehot",
                  "fwd_l2_train_baseline": "def affine_relu"}
        for g, fn in mapped.items():
            t = (D / f"ffob_{g}.mpc").read_text()
            a = MATCHED.index(fn)
            body = MATCHED[a:MATCHED.index("\n\n\n", a)]
            self.assertIn(body, t, f"{g}: {fn} must be a verbatim copy of ff_matched.mpc")

    def test_no_unrelated_group(self):
        names = {p.stem[5:] for p in GROUP_FILES}
        for bad in ("exp2", "log", "sqrt", "division", "rsqrt", "random_bits", "checksum"):
            self.assertNotIn(bad, names)


class NoPrivateData(unittest.TestCase):
    def test_no_mnist_or_private_inputs(self):
        for p in list(D.glob("*.mpc")) + [ROOT / "scripts" / "run_ffob_microbench.sh"]:
            t = p.read_text()
            for bad in ("input_from", "get_input_from", "Player-Data", "Input-P", "mnist", "MNIST", "open(", "iter_input", "seed42/"):
                self.assertNotIn(bad, t, f"{p.name}: {bad}")
            self.assertNotIn("results/mpc/ff", t)

    def test_runner_is_guarded_and_never_reuses_a_directory(self):
        t = (ROOT / "scripts" / "run_ffob_microbench.sh").read_text()
        self.assertIn('FFOB_AUTHORIZED:-}" = "yes"', t)
        self.assertIn('[ ! -e "$OUT" ]', t)
        for bad in ("git clean", "git reset", "rm -", "Player-Data"):
            self.assertNotIn(bad, t)


class Labels(unittest.TestCase):
    def test_label_and_offset_sampling_ranges(self):
        for p in (D / "ffob_neg_from_offset.mpc", D / "ffob_onehot_pos.mpc", D / "ffob_neg_onehot_public_shift.mpc"):
            t = p.read_text()
            self.assertIn("regint.get_random(32, size=B) % 10", t)
            self.assertNotIn("get_random_int(4", t)                  # 4-bit values reach 15
        t = (D / "ffob_neg_from_offset.mpc").read_text()
        self.assertIn("1 + regint.get_random(32, size=B) % 9", t)
        # exact residue counts of a uniform 32-bit word: label classes differ by at most one value in 2^32
        n = 2 ** 32
        counts = [(n - j + 9) // 10 for j in range(10)]
        self.assertEqual(sum(counts), n)
        self.assertLessEqual(max(counts) - min(counts), 1)
        counts9 = [(n - j + 8) // 9 for j in range(9)]
        self.assertLessEqual(max(counts9) - min(counts9), 1)
        self.assertLess(max(counts) / n - 0.1, 1e-9)                  # documented bias bound

    def test_public_shift_matches_baseline_negative(self):
        for y in range(10):
            for r in range(1, 10):
                neg = ref.neg_onehot_public_shift_ref(y, r)
                self.assertEqual(neg, ref.onehot_ref(ref.negative_label_ref(y, r)))
                self.assertEqual(sum(neg), 1)
                self.assertEqual(sum(a * b for a, b in zip(neg, ref.onehot_ref(y))), 0)   # never the true label
        self.assertEqual(ref.rot_index(0, 3), 7)

    def test_mpc_code_uses_the_tested_index_formula(self):
        t = (D / "ffob_neg_onehot_public_shift.mpc").read_text()
        self.assertIn("idx = j - r", t)
        self.assertIn("idx = idx + 10 * (idx < 0)", t)
        self.assertIn("OUT[i][j] = OH[i][idx]", t)
        self.assertNotIn("def variant_negative_onehot_by_public_shift", t)


class SelfTestAndSanity(unittest.TestCase):
    def test_selftest_covers_each_operator_and_references_are_self_consistent(self):
        st = (D / "ffob_selftest.mpc").read_text()
        for k in EXPECTED["selftest"]:
            self.assertIn(f"report('{k}'", st)
        self.assertEqual(EXPECTED["selftest"]["neg_onehot_public_shift"]["values"], EXPECTED["selftest"]["neg_onehot_baseline"]["values"])
        self.assertEqual(sorted(set(EXPECTED["selftest"]["onehot"]["values"])), [0, 1])

    def test_check_is_meaningful(self):
        for p in GROUP_FILES:
            t = p.read_text()
            self.assertNotIn("if False", t)
            self.assertNotRegex(t, r"if\s+\(?0\)?\s*:")
            self.assertEqual(len(re.findall(r"FFOB\.check", t)), 1)

    def test_parser_flags_degenerate_and_wrong_outputs(self):
        good = "FFOB.check group=relu mode=op n=32768 sum=8190.5 sumsq=5461.3\n"
        bad = "FFOB.check group=relu mode=op n=32768 sum=0 sumsq=0\n"
        c = plog.parse_run(good)["check"]
        self.assertTrue(all(ok for ok, _ in plog.check_sanity(c, EXPECTED, "relu")))
        c = plog.parse_run(bad)["check"]
        self.assertFalse(all(ok for ok, _ in plog.check_sanity(c, EXPECTED, "relu")))
        # onehot: the sum must be exactly one 1 per label
        c = plog.parse_run("FFOB.check group=onehot_pos mode=op n=1280 sum=127 sumsq=127\n")["check"]
        self.assertFalse(all(ok for ok, _ in plog.check_sanity(c, EXPECTED, "onehot_pos")))
        # selftest with perfect and with corrupted values
        e = EXPECTED["selftest"]["relu"]
        line = "FFOB.st name=relu values " + " ".join(str(v) for v in e["values"])
        self.assertTrue(plog.check_selftest({k: v for k, v in plog.parse_run(line)["selftest"].items()}, {"selftest": {"relu": e}})[0][0])
        bad_line = "FFOB.st name=relu values " + " ".join(str(v + 0.1) for v in e["values"])
        self.assertFalse(plog.check_selftest(plog.parse_run(bad_line)["selftest"], {"selftest": {"relu": e}})[0][0])

    def test_parser_reads_the_real_log_format_and_subtracts_null(self):
        op = ("Stopped timer 1 at 0.4 (1.5 MB, 20 rounds, 0.3 CPU seconds, 0.2 communication seconds)\n"
              "Time = 3.1 seconds \nTime1 = 0.4 seconds (1.5 MB, 20 rounds, 0.3 CPU seconds, 0.2 communication seconds)\n"
              "Data sent = 10.5 MB in ~120 rounds (party 0 only; use '-v' for more details)\nGlobal data sent = 34.0 MB (all parties)\n")
        null = "Time = 2.0 seconds \nData sent = 9.0 MB in ~100 rounds (party 0 only)\nGlobal data sent = 29.5 MB (all parties)\n"
        c = plog.cost(plog.parse_run(op), plog.parse_run(null))
        self.assertAlmostEqual(c["global_mb_diff"], 4.5)
        self.assertAlmostEqual(c["party0_mb_diff"], 1.5)
        self.assertEqual(c["party0_rounds_diff"], 20)
        self.assertAlmostEqual(c["timer_vs_total_diff_mb"], 0.0)

    def test_sanity_ranges_cover_all_groups(self):
        for k, g in EXPECTED["groups"].items():
            if g["sanity_key"] is None:
                self.assertTrue(k.startswith("fwd_l2_"), k)       # only composites lack an analytic magnitude
            else:
                self.assertIn(g["sanity_key"], EXPECTED["sanity"]["mean_square"], k)


class FixedNormConsistency(unittest.TestCase):
    """Plaintext algebra + exact text diff of the two derived programs (no MPC)."""

    def test_public_scale_is_theta_rule(self):
        self.assertAlmostEqual(ref.FIXED_SCALE ** 2, 1.0 / ref.THETA)
        t = (ROOT / "mpc/programs/ff/ff_codesign_fixednorm.mpc").read_text()
        self.assertIn("FIXED_SCALE = 2.0 ** -0.5", t)

    def test_fold_and_step_reparametrisation(self):
        import random
        rng = random.Random(1)
        c, eta, d = ref.FIXED_SCALE, 0.03, 6
        h = [rng.random() for _ in range(d)]
        W = [rng.uniform(-.1, .1) for _ in range(d)]
        dz = 0.7                                                    # dL/dz for a single output unit
        # arm 1 (lab, fixed-scale): input x = c h, weights W, plain SGD step eta
        x = [c * v for v in h]
        W1_new = [w - eta * xi * dz for w, xi in zip(W, x)]
        z_before = sum(xi * w for xi, w in zip(x, W))
        # arm 2 (MPC program): input h, weights W' = c W, step eta * c^2 (gradient computed from h)
        Wp = [c * w for w in W]
        Wp_new = [w - eta * c * c * hi * dz for w, hi in zip(Wp, h)]
        self.assertAlmostEqual(z_before, sum(hi * w for hi, w in zip(h, Wp)), places=12)
        for a, b in zip(W1_new, Wp_new):
            self.assertAlmostEqual(c * a, b, places=12)              # c * W_new == W'_new for every step
        # bias step is NOT rescaled
        self.assertIn("A_FIX_B", (ROOT / "mpc/programs/ff/ff_codesign_fixednorm.mpc").read_text())

    def test_only_intended_lines_differ_between_base_and_fixednorm(self):
        a = (ROOT / "mpc/programs/ff/ff_codesign_base.mpc").read_text().splitlines()
        b = (ROOT / "mpc/programs/ff/ff_codesign_fixednorm.mpc").read_text().splitlines()
        import difflib
        changed = [ln for ln in difflib.unified_diff(a, b, lineterm="", n=0) if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
        text = "\n".join(changed)
        for must in ("X2 = H1", "N1 = H1", "LR_L2 = 0.015", "W2.assign_vector(W2.get_vector() * cfix(FIXED_SCALE))", "A_FIX_B"):
            self.assertIn(must, text)
        for forbidden in ("secure_offsets", "onehot", "evaluate", "best[", "FFM.test", "softplus", "load_samples", "LR = "):
            self.assertNotIn(forbidden, text)
        self.assertLessEqual(len(changed), 24)

    def test_matched_program_untouched(self):
        import hashlib
        h = hashlib.sha256((ROOT / "mpc/programs/ff/ff_matched.mpc").read_bytes()).hexdigest()
        self.assertEqual(h, "d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4")


if __name__ == "__main__":
    unittest.main()
