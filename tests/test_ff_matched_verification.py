"""Tests for scripts/verify/verify_secure_ff_matched.py on SYNTHETIC run directories (no MPC is executed).
Correct synthetic runs must pass; deliberately corrupted ones must be rejected (mutation tests)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
sys.path.insert(0, str(ROOT / "scripts"))
import verify_secure_ff_matched as V  # noqa: E402

SOURCE = ROOT / "mpc" / "programs" / "ff" / "ff_matched.mpc"
SRC_HASH = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
INPUT_HASHES = {f"Input-P{p}-0": hashlib.sha256(f"p{p}".encode()).hexdigest() for p in range(3)}
TRAIN = {(1, 1): 909.4, (1, 2): 877.6, (1, 3): 859.8, (1, 4): 844.6, (1, 5): 831.2,
         (2, 1): 1216.9, (2, 2): 981.6, (2, 3): 877.9, (2, 4): 871.1, (2, 5): 870.8}
VAL = [(1, 622), (2, 610), (3, 605), (4, 604), (5, 604)]
BANDS = {"quantities": {
    **{f"train_L{l}E{e}": {"band": [v * 0.97, v * 1.03], "mean": v} for (l, e), v in TRAIN.items()},
    **{f"val_E{e}": {"band": [560, 680], "mean": c} for e, c in VAL},
    "best_val_correct": {"band": [560, 680], "mean": 622}, "test_correct": {"band": [570, 680], "mean": 624}}}


def timer_line(tid, seconds, mb, rounds):
    return (f"Stopped timer {tid} at {seconds} ({mb} MB, {rounds} rounds, {seconds} CPU seconds, "
            f"{seconds / 10} communication seconds)")


def build_log(train=None, val=None, best=None, test=(624, 1000), failures=0, done=True, extra=(), order=None):
    train = TRAIN if train is None else train
    val = VAL if val is None else val
    lines = ["FFM.config profile=full train=5000 validation=1000 test=1000 batch=128 final_batch=8 epochs=5 chunk=50",
             "FFM.config loss_units_per_sample=1/8"]
    cum1 = cum2 = cum3 = 0.0
    seq = order or list(TRAIN)
    for (l, e) in seq:
        if l == 1:
            cum1 += 100.0
            lines.append(timer_line(1, cum1, cum1 * 50, int(cum1) * 1000))
        else:
            cum2 += 200.0
            lines.append(timer_line(2, cum2, cum2 * 50, int(cum2) * 1000))
        lines.append(f"FFM.train layer={l} epoch={e} weighted_loss={train[(l, e)]}")
        if l == 2:
            cum3 += 30.0
            lines.append(timer_line(3, cum3, cum3 * 10, int(cum3) * 100))
            lines.append(f"FFM.val epoch={e} correct={val[e - 1][1]} total=1000")
    b_epoch, b_val = 0, -1
    for e, c in val:
        if c > b_val:
            b_epoch, b_val = e, c
    lines.append("FFM.best epoch=%d val_correct=%d" % best if best else f"FFM.best epoch={b_epoch} val_correct={b_val}")
    lines.append(timer_line(4, 45.0, 450.0, 4500))
    lines.append(f"FFM.test correct={test[0]} total={test[1]}")
    lines.append(f"FFM.failures count={failures}")
    if done:
        lines.append("FFM.done")
    lines += list(extra)
    lines += ["Time = 4321.5 seconds ", "Data sent = 9000.5 MB in ~20000000 rounds (party 0 only; use '-v' for more details)",
              "Global data sent = 27001.5 MB (all parties)"]
    return "\n".join(lines) + "\n"


MT = "2026-11-13 12:01:36.327219785 +0100"
BASE_ENTRIES = [("Input-P0-0", 2534764, "2026-11-13 12:01:36.327219785 +0100"),
                ("Input-P1-0", 24920, "2026-11-13 12:01:36.335219782 +0100"),
                ("Input-P2-0", 27540, "2026-11-13 12:01:36.343219780 +0100"),
                ("Memory-B-P0", 12, "2026-11-22 21:21:21.730362798 +0100"),
                ("Memory-RR-P0", 7829822, "2026-11-22 21:21:21.730362798 +0100"),
                ("P0.pem", 1094, "2026-10-25 14:42:01.937170737 +0100")]


def ls_manifest(entries, total=27276, symlinks=True):
    """Text in the exact format of `ls -la --time-style=full-iso`: the size column is right-aligned to the
    widest size, so a one-digit growth of ANY entry changes the padding of EVERY line."""
    width = max(len(str(size)) for _, size, _ in entries)
    lines = [f"total {total}",
             f"drwxr-xr-x  6 abdelmonem abdelmonem {4096:>{width}} 2026-11-22 20:32:26.490813970 +0100 .",
             f"drwxr-xr-x 28 abdelmonem abdelmonem {4096:>{width}} 2026-11-22 20:29:42.466839825 +0100 .."]
    if symlinks:
        lines.append(f"lrwxrwxrwx  1 abdelmonem abdelmonem {6:>{width}} 2026-11-15 20:24:01.827245564 +0100 "
                     "16036ff6.0 -> P0.pem")
    for name, size, mtime in entries:
        lines.append(f"-rw-r--r--  1 abdelmonem abdelmonem {size:>{width}} {mtime} {name}")
    return "\n".join(lines) + "\n"


def with_entry(entries, name, size=None, mtime=None, remove=False):
    out = []
    for n, s, m in entries:
        if n == name:
            if remove:
                continue
            s, m = size if size is not None else s, mtime if mtime is not None else m
        out.append((n, s, m))
    return out


def build_run(tmp, log=None, run_exit=0, src_hash=SRC_HASH, input_hashes=None, after_manifest=None,
              before_manifest=None, structured=None):
    bundle, run = Path(tmp) / "bundle", Path(tmp) / "run"
    bundle.mkdir()
    run.mkdir()
    (bundle / "metadata.json").write_text(json.dumps({
        "profile": "full", "sha256": INPUT_HASHES, "source_sha256": {"program": SRC_HASH}}))
    hashes = input_hashes or INPUT_HASHES
    cmd = ["compile_exit_status: 0", f"run_exit_status: {run_exit}", f"source_sha256: {src_hash}"]
    cmd += [f"{h}  /x/{name}" for name, h in hashes.items()]
    (run / "command.txt").write_text("\n".join(cmd) + "\n")
    (run / "run_stdout.log").write_text(log if log is not None else build_log())
    manifest = ls_manifest(BASE_ENTRIES)
    (run / "player_data_manifest_before.txt").write_text(before_manifest if before_manifest is not None else manifest)
    (run / "player_data_manifest_after.txt").write_text(after_manifest if after_manifest is not None else manifest)
    if structured:
        (run / "protected_inputs_before.json").write_text(json.dumps(structured[0]))
        (run / "protected_inputs_after.json").write_text(json.dumps(structured[1]))
    (run / "run_time.txt").write_text("run_wall_seconds=4400.2\n")
    (run / "compile_time.txt").write_text("compile_wall_seconds=36.1 compile_peak_rss_kb=744624\n")
    (run / "rss_kb.txt").write_text("1500000\n1400000\n1450000\n")
    return run, bundle


def failures(rep):
    return sorted(r["name"].split()[0] for r in rep.rows if not r["pass"])


class VerifierTests(unittest.TestCase):
    def check(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            run, bundle = build_run(tmp, **kw)
            rep, measured, log = V.verify(run, bundle, BANDS)
            return failures(rep), measured, rep

    def test_correct_synthetic_run_passes_everything(self):
        failed, measured, rep = self.check()
        self.assertEqual(failed, [])
        self.assertEqual(rep.counts()["hard"], [13, 13])
        self.assertEqual(rep.counts()["band"], [17, 17])

    def test_measured_costs_are_extracted_not_estimated(self):
        _, m, _ = self.check()
        self.assertEqual(m["mp_spdz_time_seconds"], 4321.5)
        self.assertEqual((m["party0_data_sent_mb"], m["party0_runtime_rounds"]), (9000.5, 20000000))
        self.assertEqual(m["global_data_sent_mb"], 27001.5)
        self.assertEqual(m["party_peak_rss_mb"], sorted([round(1500000 / 1024, 1), round(1400000 / 1024, 1),
                                                         round(1450000 / 1024, 1)]))
        self.assertEqual([round(d["seconds"]) for d in m["phases"]["layer1_training_epoch"]], [100] * 5)
        self.assertEqual([round(d["seconds"]) for d in m["phases"]["layer2_training_epoch"]], [200] * 5)
        self.assertEqual(m["phase_totals"]["validation_inference"]["seconds"], 150.0)
        self.assertAlmostEqual(m["training_loss_per_sample"][0]["loss"], 909.4 * 8 / 5000)
        self.assertEqual(m["test_accuracy_pct"], 62.4)

    def test_sampler_failure_is_rejected(self):
        self.assertIn("H12", self.check(log=build_log(failures=1))[0])

    def test_wrong_secret_checkpoint_selection_is_rejected(self):
        self.assertIn("H10", self.check(log=build_log(best=(2, 610)))[0])

    def test_tie_keeps_the_earlier_epoch(self):
        val = [(1, 600), (2, 600), (3, 590), (4, 590), (5, 600)]
        failed, _, _ = self.check(log=build_log(val=val))
        self.assertNotIn("H10", failed)
        self.assertIn("H10", self.check(log=build_log(val=val, best=(2, 600)))[0])

    def test_wrong_layer_epoch_order_is_rejected(self):
        order = [(2, 1)] + [k for k in TRAIN if k != (2, 1)]
        self.assertIn("H07", self.check(log=build_log(order=order))[0])

    def test_missing_completion_marker_is_rejected(self):
        self.assertIn("H02", self.check(log=build_log(done=False))[0])

    def test_unapproved_opened_value_is_rejected(self):
        self.assertIn("H05", self.check(log=build_log(extra=["FFM.label=3"]))[0])
        self.assertIn("H05", self.check(log=build_log(extra=["FFM.scores 1 2 3"]))[0])

    def test_hash_mismatches_are_rejected(self):
        self.assertIn("H03", self.check(src_hash="0" * 64)[0])
        bad = dict(INPUT_HASHES)
        bad["Input-P1-0"] = "1" * 64
        self.assertIn("H04", self.check(input_hashes=bad)[0])

    def test_nonzero_run_exit_is_rejected(self):
        self.assertIn("H01", self.check(run_exit=1)[0])

    def test_wrong_test_total_is_rejected(self):
        self.assertIn("H11", self.check(log=build_log(test=(624, 900)))[0])

    def test_value_outside_preregistered_band_fails_but_is_a_band_failure(self):
        train = dict(TRAIN)
        train[(2, 3)] = 1500.0
        failed, _, rep = self.check(log=build_log(train=train))
        self.assertEqual(failed, ["B"])
        self.assertTrue(all(r["kind"] == "band" for r in rep.rows if not r["pass"]))

    def test_cli_writes_reports_and_returns_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, bundle = build_run(tmp)
            bands = Path(tmp) / "bands.json"
            bands.write_text(json.dumps(BANDS))
            import io
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                code = V.main(["--run-dir", str(run), "--bundle", str(bundle), "--bands", str(bands)])
            self.assertEqual(code, 0)
            for name in ("verification.txt", "verification.json", "secure_ff_measured.json"):
                self.assertTrue((run / name).exists())

    def test_phase_deltas(self):
        s = [dict(seconds=2.0, mb=5.0, rounds=10, cpu=2.0, comm_seconds=0.1),
             dict(seconds=5.0, mb=9.0, rounds=30, cpu=5.0, comm_seconds=0.3)]
        d = V.phase_deltas(s)
        self.assertEqual([x["seconds"] for x in d], [2.0, 3.0])
        self.assertEqual([x["rounds"] for x in d], [10, 20])

def protected_json(sizes=(2534764, 24920, 27540), mtimes=(1, 2, 3), missing=()):
    files = {}
    for k, name in enumerate(V.PROTECTED_INPUTS):
        files[name] = {"exists": False} if name in missing else {"exists": True, "size": sizes[k],
                                                                  "mtime_ns": 1763000000000000000 + mtimes[k]}
    return {"format": "protected-inputs-v1", "directory": "/x/Player-Data", "files": files}


class H13Tests(unittest.TestCase):
    """H13 must depend ONLY on existence/size/mtime of Input-P{0,1,2}-0 (regression for the false failure caused
    by comparing padded `ls -la` lines)."""

    def h13(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = build_run(tmp, **kw)
            return V.check_protected_inputs(run)

    def test_all_three_inputs_unchanged_passes(self):
        ok, detail = self.h13()
        self.assertTrue(ok)
        self.assertEqual(detail["evidence_source"], "legacy-ls-la")
        self.assertTrue(all(f["unchanged"] for f in detail["files"].values()))

    def test_size_change_fails(self):
        ok, detail = self.h13(after_manifest=ls_manifest(with_entry(BASE_ENTRIES, "Input-P1-0", size=24921)))
        self.assertFalse(ok)
        self.assertIn("size changed 24920 -> 24921", detail["files"]["Input-P1-0"]["reasons"][0])
        self.assertTrue(detail["files"]["Input-P0-0"]["unchanged"])

    def test_mtime_change_fails(self):
        ok, detail = self.h13(after_manifest=ls_manifest(
            with_entry(BASE_ENTRIES, "Input-P2-0", mtime="2026-11-22 21:30:00.000000001 +0100")))
        self.assertFalse(ok)
        self.assertIn("mtime changed", detail["files"]["Input-P2-0"]["reasons"][0])

    def test_missing_protected_file_fails(self):
        ok, detail = self.h13(after_manifest=ls_manifest(with_entry(BASE_ENTRIES, "Input-P0-0", remove=True)))
        self.assertFalse(ok)
        self.assertIn("missing in the after-manifest", detail["files"]["Input-P0-0"]["reasons"])
        ok, detail = self.h13(before_manifest=ls_manifest(with_entry(BASE_ENTRIES, "Input-P2-0", remove=True)))
        self.assertFalse(ok)                                    # cannot establish "untouched" without a baseline
        self.assertIn("missing in the before-manifest", detail["files"]["Input-P2-0"]["reasons"][0])

    def test_runtime_dump_growth_changes_padding_of_every_line_but_passes(self):
        """THE ORIGINAL BUG: Memory-RR grows from 7 to 8 digits, so `ls` pads every line by one more space."""
        grown = with_entry(BASE_ENTRIES, "Memory-RR-P0", size=17301535, mtime="2026-11-22 21:27:52.722304331 +0100")
        before, after = ls_manifest(BASE_ENTRIES), ls_manifest(grown, total=55032)
        self.assertNotEqual(before.splitlines()[-1], after.splitlines()[-1])         # raw lines of Input files differ
        self.assertTrue(all(b != a for b, a in zip(before.splitlines()[1:], after.splitlines()[1:])))
        ok, detail = self.h13(after_manifest=after)
        self.assertTrue(ok, detail)
        self.assertEqual(detail["other_entries_changed_informational"], ["Memory-RR-P0"])

    def test_directory_totals_and_unrelated_entries_do_not_matter(self):
        entries = with_entry(BASE_ENTRIES, "Memory-B-P0", size=13, mtime="2026-11-23 00:00:00.000000000 +0100")
        entries += [("Memory-new-P9", 5, "2026-11-23 00:00:00.000000000 +0100")]
        ok, detail = self.h13(after_manifest=ls_manifest(entries, total=99999, symlinks=False))
        self.assertTrue(ok, detail)
        self.assertEqual(detail["other_entries_changed_informational"],
                         ["16036ff6.0", "Memory-B-P0", "Memory-new-P9"])

    def test_legacy_parser_handles_totals_symlinks_and_padding(self):
        parsed = V.parse_ls_manifest(ls_manifest(BASE_ENTRIES))
        self.assertNotIn("total", parsed)
        self.assertEqual(parsed["16036ff6.0"]["type"], "l")
        self.assertEqual(parsed["Input-P0-0"], {"size": 2534764, "mtime": "2026-11-13 12:01:36.327219785 +0100",
                                                "type": "-"})
        self.assertEqual(V.parse_ls_manifest(ls_manifest(BASE_ENTRIES, total=1)), parsed)

    def test_structured_manifest_pass_and_fail_cases(self):
        same = protected_json()
        ok, detail = self.h13(structured=(same, same))
        self.assertTrue(ok)
        self.assertEqual(detail["evidence_source"], "protected-inputs-v1")
        self.assertFalse(self.h13(structured=(same, protected_json(sizes=(2534765, 24920, 27540))))[0])
        self.assertFalse(self.h13(structured=(same, protected_json(mtimes=(1, 2, 4))))[0])
        self.assertFalse(self.h13(structured=(same, protected_json(missing=("Input-P1-0",))))[0])
        self.assertFalse(self.h13(structured=(protected_json(missing=("Input-P1-0",)), same))[0])

    def test_structured_manifest_ignores_legacy_listing_differences(self):
        same = protected_json()
        grown = ls_manifest(with_entry(BASE_ENTRIES, "Memory-RR-P0", size=17301535), total=55032)
        self.assertTrue(self.h13(structured=(same, same), after_manifest=grown)[0])
        # even a (wrong) legacy change of an input does not override the structured evidence
        bad_legacy = ls_manifest(with_entry(BASE_ENTRIES, "Input-P0-0", size=1))
        self.assertTrue(self.h13(structured=(same, same), after_manifest=bad_legacy)[0])

    def test_missing_or_mixed_manifests_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = build_run(tmp)
            (run / "player_data_manifest_after.txt").unlink()
            self.assertFalse(V.check_protected_inputs(run)[0])
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = build_run(tmp)
            (run / "protected_inputs_before.json").write_text(json.dumps(protected_json()))
            ok, detail = V.check_protected_inputs(run)             # structured before, legacy after
            self.assertFalse(ok)
            self.assertIn("formats differ", detail["reason"])

    def test_h13_failure_is_reported_through_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, bundle = build_run(tmp, after_manifest=ls_manifest(with_entry(BASE_ENTRIES, "Input-P0-0", size=1)))
            rep, _, _ = V.verify(run, bundle, BANDS)
            self.assertEqual(failures(rep), ["H13"])
            self.assertEqual(rep.counts()["hard"], [12, 13])

    def test_snapshot_helper_uses_stat_only(self):
        import protected_inputs_manifest as M
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Input-P0-0").write_text("abc")
            (Path(tmp) / "Memory-RR-P0").write_text("x" * 100)
            snap = M.snapshot(tmp)
            self.assertEqual(snap["format"], "protected-inputs-v1")
            self.assertEqual(snap["files"]["Input-P0-0"]["size"], 3)
            self.assertEqual(snap["files"]["Input-P1-0"], {"exists": False})
            out = Path(tmp) / "m.json"
            M.main([tmp, str(out)])
            self.assertEqual(json.loads(out.read_text())["files"]["Input-P0-0"]["size"], 3)
            with self.assertRaises(SystemExit):
                M.main([tmp, str(out)])                           # never overwrites

    def test_runner_writes_structured_manifests_and_uses_them(self):
        text = (ROOT / "scripts" / "run_secure_ff_matched.sh").read_text()
        self.assertIn('protected_inputs_manifest "$OUT_DIR/protected_inputs_before.json"', text)
        self.assertIn('protected_inputs_manifest "$OUT_DIR/protected_inputs_after.json"', text)
        self.assertIn("scripts/protected_inputs_manifest.py", text)


SAVED = ROOT / "results" / "mpc" / "ff" / "matched" / "SECURE-FF-MATCHED-v1"


@unittest.skipUnless((SAVED / "seed42_run_20261122_212319" / "player_data_manifest_before.txt").exists(),
                     "saved run directories not present")
class SavedRunManifestTests(unittest.TestCase):
    """The two existing saved runs (legacy `ls -la` manifests): inputs unchanged, evaluated read-only."""

    def test_saved_full_and_mini_runs_have_unchanged_protected_inputs(self):
        for name in ("seed42_run_20261122_212319", "rehearsal_mini_run_20261122_212103"):
            ok, detail = V.check_protected_inputs(SAVED / name)
            self.assertTrue(ok, (name, detail))
            self.assertEqual(detail["evidence_source"], "legacy-ls-la")
            self.assertEqual(detail["files"]["Input-P0-0"]["after"]["size"], 2534764)
            self.assertEqual(detail["files"]["Input-P1-0"]["after"]["size"], 24920)
            self.assertEqual(detail["files"]["Input-P2-0"]["after"]["size"], 27540)

    def test_saved_full_run_reproduces_the_original_false_failure_mechanism(self):
        run = SAVED / "seed42_run_20261122_212319"
        before = (run / "player_data_manifest_before.txt").read_text().splitlines()
        after = (run / "player_data_manifest_after.txt").read_text().splitlines()
        raw_changed = [b for b, a in zip(before[1:], after[1:]) if b != a]
        self.assertEqual(len(raw_changed), len(before) - 1)       # every raw line differs (padding) ...
        names = V.check_protected_inputs(run)[1]["other_entries_changed_informational"]
        self.assertEqual(sorted(names), ["Memory-B-P0", "Memory-B-P1", "Memory-B-P2",
                                         "Memory-RR-P0", "Memory-RR-P1", "Memory-RR-P2"])   # ... but 6 entries did




class ComparisonTableTests(unittest.TestCase):
    """Selected-checkpoint accuracy must be the accuracy of `FFM.best`, never the last validation epoch."""

    def build(self, val=None, mutate=None, bp_log=None, bp_report=None, expect_exit=False):
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_secure_ff_comparison_table as T
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as tmp:
            run, bundle = build_run(tmp, log=build_log(val=val) if val else None)
            with contextlib.redirect_stdout(io.StringIO()):
                V.main(["--run-dir", str(run), "--bundle", str(bundle)])
            measured_path = run / "secure_ff_measured.json"
            if mutate:
                data = json.loads(measured_path.read_text())
                mutate(data)
                measured_path.write_text(json.dumps(data))
            out = Path(tmp) / "table.md"
            argv = ["--measured", str(measured_path), "--out", str(out), "--bp-log", str(bp_log or "/nonexistent")]
            if bp_report:
                argv += ["--bp-report", str(bp_report)]
            with contextlib.redirect_stdout(io.StringIO()):
                if expect_exit:
                    with self.assertRaises(SystemExit):
                        T.main(argv)
                    return None
                T.main(argv)
                with self.assertRaises(SystemExit):                 # never overwrites
                    T.main(argv)
            return out.read_text()

    def test_selected_checkpoint_is_not_the_last_epoch(self):
        text = self.build()                                        # synthetic: best epoch 1 (622), last epoch 604
        row = next(l for l in text.splitlines() if l.startswith("| **Selected checkpoint validation accuracy (%)**"))
        self.assertIn("62.2 (622/1000, `FFM.best`)", row)
        self.assertNotIn("60.4", row)
        last = next(l for l in text.splitlines() if l.startswith("| Last-epoch validation accuracy (%)"))
        self.assertIn("60.4 (layer-2 epoch 5)", last)
        self.assertIn("layer-2 epoch 1 |", next(l for l in text.splitlines() if l.startswith("| Selected checkpoint |")))

    def test_selected_equals_last_when_the_last_epoch_is_best(self):
        rising = [(1, 500), (2, 520), (3, 540), (4, 560), (5, 580)]
        text = self.build(val=rising)
        row = next(l for l in text.splitlines() if l.startswith("| **Selected checkpoint validation accuracy (%)**"))
        self.assertIn("58.0 (580/1000", row)
        self.assertIn("layer-2 epoch 5 |", next(l for l in text.splitlines() if l.startswith("| Selected checkpoint |")))

    def test_ties_select_the_earlier_epoch(self):
        text = self.build(val=[(1, 590), (2, 600), (3, 600), (4, 590), (5, 600)])
        self.assertIn("layer-2 epoch 2 |", next(l for l in text.splitlines() if l.startswith("| Selected checkpoint |")))

    def test_measured_values_come_from_the_measured_file_not_constants(self):
        def change(d):
            d["mp_spdz_time_seconds"] = 1234.5
            d["global_data_sent_mb"] = 4321.0
            d["party_peak_rss_mb"] = [111.1, 222.2]
        text = self.build(mutate=change)
        self.assertIn("| 1234.5 |", text)
        self.assertIn("| 4321 |", text)
        self.assertIn("222.2 (max of per-party peaks 111.1, 222.2)", text)
        self.assertNotIn("4321.5", text)                            # the unmutated synthetic value is gone

    def test_label_and_qualifications_are_present(self):
        text = self.build()
        for needle in ("Selected checkpoint validation accuracy (%)", "Single run per method, one seed",
                       "not** an equal-work comparison", "no statistical-significance claim",
                       "not party-0 x 3", "scopes differ"):
            self.assertIn(needle, text)

    def test_measured_file_without_selected_checkpoint_is_refused(self):
        def drop(d):
            d.pop("selected_checkpoint")
        self.build(mutate=drop, expect_exit=True)

    def test_contradictory_selected_checkpoint_is_refused(self):
        def wrong(d):
            d["selected_checkpoint"]["epoch"] = 5                  # last epoch, but epoch 1 is best
            d["selected_checkpoint"]["validation_correct"] = 604
        self.build(mutate=wrong, expect_exit=True)

    def test_secure_bp_values_are_parsed_from_the_log_and_checked_against_the_report(self):
        log = Path(tempfile.mkdtemp()) / "full.log"
        log.write_text("compile-run.py -l -M -E ring bp\nvalidation loss=0.5 correct=700 total=1000\n"
                       "test loss=0.5 correct=710 total=1000\nTime = 111.5 seconds \n"
                       "Data sent = 22.5 MB in ~333 rounds (party 0 only; use '-v' for more details)\n"
                       "Global data sent = 44.5 MB (all parties)\n"
                       "Elapsed (wall clock) time (h:mm:ss or m:ss): 2:05.50\n"
                       "Maximum resident set size (kbytes): 2048\nExit status: 0\n")
        text = self.build(bp_log=log, bp_report="/nonexistent")
        self.assertIn("| 111.5 | ", text)
        self.assertIn("22.5", text)
        self.assertIn("44.5", text)
        self.assertIn("2.0 (whole compile-run command)", text)
        self.assertIn("125.50", text)
        self.assertIn("`-l` recorded in its log: yes", text)
        # a log that disagrees with the repository report is refused
        self.build(bp_log=log, expect_exit=True)

    def test_saved_seed42_measured_file_regenerates_the_corrected_table(self):
        saved = ROOT / "results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319/secure_ff_measured.json"
        if not saved.exists():
            self.skipTest("saved run not present")
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_secure_ff_comparison_table as T
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t.md"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["--measured", str(saved), "--out", str(out), "--bp-log", "/nonexistent"])
            text = out.read_text()
        row = next(l for l in text.splitlines() if l.startswith("| **Selected checkpoint validation accuracy (%)**"))
        self.assertIn("60.8 (608/1000, `FFM.best`)", row)
        self.assertIn("| 58.1 (layer-2 epoch 5) |", next(l for l in text.splitlines() if l.startswith("| Last-epoch")))
        for needle in ("933.263", "253.451", "1497.67", "4501", "5224.49", "14748.1", "8,928,348", "1,799,138",
                       "750.2", "240.3", "76.7", "77.2", "60.9"):
            self.assertIn(needle, text)


@unittest.skipUnless((ROOT / "results/mpc/ff/matched/SECURE-FF-MATCHED-v1/reference/tolerance_bands_seed42.json").exists(),
                     "bands not generated")
class RegisteredBandsTests(unittest.TestCase):
    def setUp(self):
        self.bands = json.loads((ROOT / "results/mpc/ff/matched/SECURE-FF-MATCHED-v1/reference/"
                                 "tolerance_bands_seed42.json").read_text())

    def test_bands_cover_every_opened_quantity_and_the_recorded_plain_baseline(self):
        q = self.bands["quantities"]
        for key in [f"train_L{l}E{e}" for l in (1, 2) for e in range(1, 6)] + [f"val_E{e}" for e in range(1, 6)] + [
                "best_val_correct", "test_correct"]:
            self.assertIn(key, q)
        self.assertEqual(self.bands["replicates"], 20)
        lo, hi = q["val_E1"]["band"]
        self.assertTrue(lo <= 620 <= hi)                       # plain FF baseline seed 42: 620 at epoch 1
        lo, hi = q["test_correct"]["band"]
        self.assertTrue(lo <= 627 <= hi)                       # plain FF baseline seed 42: 627
        lo, hi = q["train_L1E1"]["band"]
        self.assertTrue(lo <= 1.454458 * 5000 / 8 <= hi)       # plain FF local loss 1.4545 in MPC units

    def test_every_loss_unit_stays_inside_sfix_range(self):
        for key, v in self.bands["quantities"].items():
            if key.startswith("train_"):
                self.assertLess(v["max"], 2 ** 14)


if __name__ == "__main__":
    unittest.main()
