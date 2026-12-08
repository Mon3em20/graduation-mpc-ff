"""Static/offline tests of the co-design runner and verifier.  They never compile or run MP-SPDZ; the runner is only invoked in
ways that make it refuse BEFORE any compilation or party process (missing confirmation, missing FULL confirmation)."""
import json, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import verify_secure_ff_codesign as VC   # noqa: E402

RUNNER = ROOT / "scripts" / "run_secure_ff_codesign.sh"
M0 = ROOT / "results/mpc/ff/matched/SECURE-FF-MATCHED-v1"
CD = ROOT / "results/mpc/ff/codesign/SECURE-FF-CODESIGN-v1"
MINI_BUNDLE = M0 / "rehearsal_mini_seed42"
FULL_BUNDLE = M0 / "seed42"


def run_dirs(v):
    return sorted(p for p in CD.glob(f"mini_{v}_run*_*") if (p / "command.txt").exists()) if CD.exists() else []


def clean_env(**extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("SECURE_FF", "MP_SPDZ", "FFOB"))}
    e.update(extra)
    return e


class RunnerSafety(unittest.TestCase):
    def sh(self, args, env):
        return subprocess.run(["bash", str(RUNNER)] + args, capture_output=True, text=True, env=env, cwd=ROOT)

    def test_run_refuses_without_confirmation(self):
        r = self.sh(["run", "A", str(ROOT), "/tmp/never_created_ffcd", "mini"], clean_env())
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse(Path("/tmp/never_created_ffcd").exists())

    def test_full_profile_needs_second_confirmation(self):
        for v in "AB":
            r = self.sh(["run", v, str(ROOT), "/tmp/never_created_ffcd", "full"], clean_env(SECURE_FF_CODESIGN_CONFIRM_RUN="yes"))
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("FULL", r.stderr)
            self.assertFalse(Path("/tmp/never_created_ffcd").exists())

    def test_variant_and_program_mapping_and_isolation(self):
        t = RUNNER.read_text()
        self.assertIn("A) PROG=ff_codesign_base", t)
        self.assertIn("B) PROG=ff_codesign_fixednorm", t)
        self.assertIn('-IF "$BUNDLE/Input"', t)
        self.assertIn("compile.py -M -E ring", t)
        self.assertIn("refusing to write inside the historical M0 results", t)
        self.assertIn("refusing to reuse existing output directory", t)
        self.assertIn("--check", t)                                  # generated programs must be current
        code = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#"))
        for bad in ("git clean", "git reset", "rm -rf", "Player-Data/Input", "ff_matched.mpc\"\n"):
            self.assertNotIn(bad, code)
        self.assertNotIn("SECURE_FF_CODESIGN_CONFIRM_FULL=yes scripts", "\n".join(l for l in t.splitlines() if not l.startswith("#")))


class VerifierOnRealRuns(unittest.TestCase):
    def test_regression_on_historical_m0_mini_run(self):
        rep, measured, _ = VC.verify("M0", M0 / "rehearsal_mini_run_20261122_212103", MINI_BUNDLE)
        self.assertFalse([r for r in rep.rows if r["status"] == VC.FAIL], [r for r in rep.rows if r["status"] == VC.FAIL])

    def test_codesign_mini_runs_pass_with_bands(self):
        found = 0
        for v in "AB":
            bands = json.loads((CD / f"reference_mini/tolerance_bands_{v}_mini_seed42.json").read_text())
            for d in run_dirs(v):
                found += 1
                rep, _, _ = VC.verify(v, d, MINI_BUNDLE, bands)
                self.assertFalse([r for r in rep.rows if r["status"] == VC.FAIL], (d, [r for r in rep.rows if r["status"] == VC.FAIL]))
        if not found:
            self.skipTest("no mini runs present")

    def test_wrong_variant_is_rejected(self):
        ds = run_dirs("B")
        if not ds:
            self.skipTest("no B mini run")
        rep, _, _ = VC.verify("A", ds[0], MINI_BUNDLE)       # a B run verified as A: hashes/markers must not match
        self.assertTrue([r for r in rep.rows if r["status"] == VC.FAIL])


class VerifierNegative(unittest.TestCase):
    def setUp(self):
        ds = run_dirs("B")
        if not ds:
            self.skipTest("no B mini run")
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "run"
        shutil.copytree(ds[0], self.run)
        self.bands = json.loads((CD / "reference_mini/tolerance_bands_B_mini_seed42.json").read_text())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def failing(self, bands=None):
        rep, measured, _ = VC.verify("B", self.run, MINI_BUNDLE, bands)
        return {r["name"].split()[0] for r in rep.rows if r["status"] == VC.FAIL}, measured

    def edit(self, name, fn):
        p = self.run / name
        p.write_text(fn(p.read_text()))

    def test_clean_copy_passes(self):
        self.assertEqual(self.failing(self.bands)[0], set())

    def test_missing_done_marker(self):
        self.edit("run_stdout.log", lambda t: t.replace("FFM.done", ""))
        self.assertIn("H02", self.failing()[0])

    def test_wrong_source_hash(self):
        self.edit("command.txt", lambda t: re.sub(r"(source_sha256: )\w{64}", r"\g<1>" + "0" * 64, t))
        self.assertIn("H03", self.failing()[0])

    def test_nan_anywhere(self):
        self.edit("run_stdout.log", lambda t: t.replace("FFM.done", "FFM.done\nsomething nan"))
        self.assertIn("H17", self.failing()[0])

    def test_nan_loss_line(self):
        self.edit("run_stdout.log", lambda t: re.sub(r"(layer=1 epoch=1 weighted_loss=)\S+", r"\1nan", t))
        self.assertTrue({"H10", "H17"} & self.failing()[0])

    def test_wrong_checkpoint_selection(self):
        self.edit("run_stdout.log", lambda t: re.sub(r"FFM.best epoch=\d", "FFM.best epoch=2", t))
        self.assertIn("H12", self.failing()[0])

    def test_sampler_failure(self):
        self.edit("run_stdout.log", lambda t: t.replace("FFM.failures count=0", "FFM.failures count=1"))
        self.assertIn("H14", self.failing()[0])

    def test_missing_party_log_and_nonzero_exit(self):
        (self.run / "party2.log").unlink()
        self.assertIn("H18", self.failing()[0])
        self.edit("command.txt", lambda t: t.replace("run_exit_status: 0", "run_exit_status: 1"))
        self.assertIn("H01", self.failing()[0])

    def test_truncated_run_detected(self):
        self.edit("run_stdout.log", lambda t: "\n".join(l for l in t.splitlines() if "layer=2 epoch=2" not in l and "FFM.val epoch=2" not in l))
        self.assertTrue({"H09", "H11", "H12"} & self.failing()[0])

    def test_out_of_band_loss(self):
        self.edit("run_stdout.log", lambda t: re.sub(r"(layer=1 epoch=1 weighted_loss=)\S+", r"\g<1>13.5", t))
        rep, _, _ = VC.verify("B", self.run, MINI_BUNDLE, self.bands)
        self.assertTrue([r for r in rep.rows if r["kind"] == "band" and r["status"] == VC.FAIL])

    def test_unmeasured_is_not_zero(self):
        (self.run / "rss_kb.txt").unlink()
        (self.run / "run_time.txt").unlink()
        _, measured = self.failing()
        self.assertEqual(measured["party_peak_rss_mb"], VC.NOT_MEASURED)
        self.assertEqual(measured["run_wall_seconds"], VC.NOT_MEASURED)

    def test_modified_protected_input_manifest(self):
        p = self.run / "protected_inputs_after.json"
        d = json.loads(p.read_text())
        d["files"]["Input-P0-0"]["mtime_ns"] += 1
        p.write_text(json.dumps(d))
        self.assertIn("H15", self.failing()[0])


class DerivedProgramsFacts(unittest.TestCase):
    def test_generator_is_current_for_lr_003(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/build_ff_codesign_programs.py"), "--lr", "0.03", "--check"])
        self.assertEqual(r.returncode, 0)

    def test_both_derive_from_unmodified_matched(self):
        import hashlib
        h = hashlib.sha256((ROOT / "mpc/programs/ff/ff_matched.mpc").read_bytes()).hexdigest()
        for n in ("ff_codesign_base", "ff_codesign_fixednorm"):
            self.assertIn(f"source SHA-256 {h}", (ROOT / f"mpc/programs/ff/{n}.mpc").read_text())

    def test_bundle_hashes_and_split_sizes(self):
        import hashlib
        for b, (tr, va, te, prof) in ((FULL_BUNDLE, (5000, 1000, 1000, "full")), (MINI_BUNDLE, (20, 10, 10, "mini"))):
            m = json.loads((b / "metadata.json").read_text())
            self.assertEqual((m["train_samples"], m["validation_samples"], m["test_samples"], m["profile"]), (tr, va, te, prof))
            self.assertEqual((m["utility_seed"], m["initialization_seed"], m["split_seed"]), (42, 42, 42))
            self.assertEqual(len(m["train_mnist_indices"]), tr)
            for n, d in m["sha256"].items():
                self.assertEqual(hashlib.sha256((b / n).read_bytes()).hexdigest(), d)

    def test_mini_is_a_prefix_of_the_full_split_with_identical_initialisation(self):
        f = json.loads((FULL_BUNDLE / "metadata.json").read_text())
        m = json.loads((MINI_BUNDLE / "metadata.json").read_text())
        self.assertEqual(m["train_mnist_indices"], f["train_mnist_indices"][:20])
        self.assertEqual(m["validation_mnist_indices"], f["validation_mnist_indices"][:10])
        self.assertEqual(m["test_mnist_indices"], f["test_mnist_indices"][:10])
        self.assertEqual(m["party0_parameters"]["per_tensor_sha256"], f["party0_parameters"]["per_tensor_sha256"])


if __name__ == "__main__":
    unittest.main()
