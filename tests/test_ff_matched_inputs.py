"""Tests for scripts/prepare_secure_ff_matched.py and scripts/verify/verify_secure_ff_matched_inputs.py
(mini profile bundles; needs torch + the local MNIST copy; the full bundle is checked when present)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
try:
    import torch  # noqa: F401
    import prepare_secure_ff_matched as P
    import verify_secure_ff_matched_inputs as V
    HAVE = True
except ImportError:
    HAVE = False
DATASET = Path.home() / "datasets" / "MNIST"
FULL = ROOT / "results" / "mpc" / "ff" / "matched" / "SECURE-FF-MATCHED-v1" / "seed42"


@unittest.skipUnless(HAVE and DATASET.exists(), "needs torch and ~/datasets/MNIST")
class MiniBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.bundle = cls.tmp / "b42"
        cls.meta = P.main(["--seed", "42", "--profile", "mini", "--output-dir", str(cls.bundle)])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def verify(self, bundle):
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            return V.main([str(bundle)])

    def test_expected_files_and_no_plaintext_negatives(self):
        names = sorted(p.name for p in self.bundle.iterdir())
        self.assertEqual(names, ["Input-P0-0", "Input-P1-0", "Input-P2-0", "data_order.json", "metadata.json",
                                 "ownership_plan.csv", "parameters.json"])

    def test_bundle_verifies_independently(self):
        self.assertEqual(self.verify(self.bundle), 0)

    def test_token_counts_and_ownership(self):
        counts = self.meta["input_token_counts"]
        # mini: 10+10 val/test (owners i mod 3) + 4 layer-epochs of 20 positions
        records = [0, 0, 0]
        for i in range(10):
            records[i % 3] += 2
        for _ in range(4):
            for g in range(20):
                records[g % 3] += 1
        self.assertEqual(list(counts.values()), [116992 + 785 * records[0], 785 * records[1], 785 * records[2]])
        self.assertEqual(self.meta["total_updates"], 2 * 2 * 3)           # 3 batches (8,8,4) x 2 epochs x 2 layers

    def test_ownership_plan_is_position_mod_three(self):
        import csv
        rows = list(csv.DictReader((self.bundle / "ownership_plan.csv").open()))
        self.assertTrue(all(int(r["owner_party"]) == int(r["position"]) % 3 for r in rows))
        self.assertEqual([r["phase"] for r in rows[:10]], ["validation"] * 10)
        self.assertEqual({r["phase"] for r in rows}, {"validation", "test", "train"})

    def test_order_hashes_and_generator_continuity(self):
        hashes = self.meta["layer_epoch_order_mnist_index_sha256"]
        self.assertEqual(len(hashes), 4)
        self.assertEqual(len(set(hashes)), 4)

    def test_tampered_token_is_detected(self):
        bad = self.tmp / "bad"
        shutil.copytree(self.bundle, bad)
        path = bad / "Input-P1-0"
        tokens = path.read_text().split()
        tokens[5] = "0.123456"
        path.write_text(" ".join(tokens) + "\n")
        self.assertEqual(self.verify(bad), 1)

    def test_truncated_stream_is_detected(self):
        bad = self.tmp / "bad2"
        shutil.copytree(self.bundle, bad)
        path = bad / "Input-P2-0"
        path.write_text(" ".join(path.read_text().split()[:-3]) + "\n")
        with self.assertRaises(EOFError):
            self.verify(bad)

    def test_wrong_order_is_detected(self):
        bad = self.tmp / "bad3"
        shutil.copytree(self.bundle, bad)
        meta = json.loads((bad / "metadata.json").read_text())
        meta["layer_epoch_order_mnist_index_sha256"][2] = "0" * 64
        (bad / "metadata.json").write_text(json.dumps(meta))
        self.assertEqual(self.verify(bad), 1)

    def test_refuses_non_empty_and_player_data_directories(self):
        with self.assertRaises(SystemExit):
            P.main(["--seed", "42", "--profile", "mini", "--output-dir", str(self.bundle)])
        with self.assertRaises(SystemExit):
            P.main(["--seed", "42", "--profile", "mini", "--output-dir", str(self.tmp / "Player-Data" / "x")])

    def test_other_seeds_are_supported_and_differ(self):
        other = self.tmp / "b43"
        meta43 = P.main(["--seed", "43", "--profile", "mini", "--output-dir", str(other)])
        self.assertNotEqual(meta43["layer_epoch_order_mnist_index_sha256"],
                            self.meta["layer_epoch_order_mnist_index_sha256"])
        self.assertNotEqual(meta43["party0_parameters"]["sha256_float64_le"],
                            self.meta["party0_parameters"]["sha256_float64_le"])
        self.assertEqual(meta43["train_mnist_indices"], self.meta["train_mnist_indices"])   # same split
        self.assertEqual(self.verify(other), 0)

    def test_metadata_records_provenance(self):
        for key in ("experiment_id", "git", "created", "sha256", "source_sha256", "protocol", "hyperparameters",
                    "layer_epoch_order_mnist_index_sha256", "party0_parameters", "split_seed"):
            self.assertIn(key, self.meta)
        self.assertEqual(self.meta["git"]["head"], P.git_state()["head"])
        self.assertEqual(self.meta["source_sha256"]["program"], P.sha256_file(P.PROGRAM))


@unittest.skipUnless((FULL / "verification_summary.json").exists(), "full seed-42 bundle not generated")
class FullBundleTests(unittest.TestCase):
    def test_recorded_verification_summary_passes(self):
        summary = json.loads((FULL / "verification_summary.json").read_text())
        self.assertTrue(summary["all_pass"])
        self.assertEqual(summary["profile"], "full")
        self.assertEqual(sum(summary["records_per_party"]), 2000 + 50000)

    def test_full_metadata_schedule_and_hashes(self):
        meta = json.loads((FULL / "metadata.json").read_text())
        self.assertEqual(meta["batch_sizes_per_epoch"], [128] * 39 + [8])
        self.assertEqual((meta["batches_per_epoch"], meta["epochs_per_layer"], meta["total_updates"]), (40, 5, 400))
        self.assertEqual(len(meta["layer_epoch_order_mnist_index_sha256"]), 10)
        self.assertEqual(meta["parameter_count"], 116992)
        for name, digest in meta["sha256"].items():
            self.assertEqual(P.sha256_file(FULL / name), digest)
        self.assertEqual(meta["source_sha256"]["program"], P.sha256_file(P.PROGRAM))


if __name__ == "__main__":
    unittest.main()
