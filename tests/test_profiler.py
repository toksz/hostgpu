import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import bridge as b


class ProfilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        cfg = dict(b.CFG or {})
        cfg.update({
            "metrics_file": self.tmp / "job_metrics.json",
            "fill_workflow": self.tmp / "fill.json",
            "fill_models": {"fast": "", "balanced": "", "quality": ""},
            "mask_cache_ttl_hours": 48.0, "mask_cache_max_mb": 512.0,
            "debug_retention_hours": 24.0, "metrics_retention_days": 14.0,
        })
        b.CFG = cfg

    def test_stats(self):
        s = b._stats_list([100.0, 200.0, 300.0, 400.0])
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["median"], 250.0)
        self.assertEqual(s["min"], 100.0)
        self.assertEqual(s["max"], 400.0)
        self.assertIsNotNone(s["p95"])
        e = b._stats_list([])
        self.assertIsNone(e["median"])

    def test_quant(self):
        self.assertEqual(b._quant_of("flux1-fill-dev-Q8_0.gguf"), "Q8_0")
        self.assertEqual(b._quant_of("flux1-fill-dev-Q4_K_S.gguf"), "Q4_K_S")
        self.assertIsNone(b._quant_of("moss_image_sft_int8_convrot.safetensors"))

    def test_fill_model_name_from_workflow(self):
        (self.tmp / "fill.json").write_text(json.dumps({
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-fill-dev-Q4_K_S.gguf"}}}))
        self.assertEqual(b.fill_model_name("quality"), "flux1-fill-dev-Q4_K_S.gguf")
        b.CFG["fill_models"]["quality"] = "flux1-fill-dev-Q8_0.gguf"
        self.assertEqual(b.fill_model_name("quality"), "flux1-fill-dev-Q8_0.gguf")

    def test_cleanup_caches_keeps_active(self):
        now = time.time()
        masks = self.tmp / "masks"; masks.mkdir()
        old = masks / "old.png"; new = masks / "new.png"
        old.write_bytes(b"x" * 10); new.write_bytes(b"y" * 10)
        os_t = now - 49 * 3600
        import os
        os.utime(old, (os_t, os_t)); os.utime(new, (now, now))
        dbg = self.tmp / "debug" / "oldrun"; dbg.mkdir(parents=True)
        os.utime(dbg, (os_t, os_t))
        jobs = self.tmp / "jobs"; jobs.mkdir()
        (jobs / "aaaa1111-0000-0000-0000-000000000001.json").write_text(json.dumps(
            {"state": "RUNNING", "kind": "fill", "submitted": now - 20 * 86400}))
        old_j = jobs / "bbbb2222-0000-0000-0000-000000000002.json"
        old_j.write_text(json.dumps({"state": "COMPLETED", "kind": "fill"}))
        os.utime(old_j, (now - 15 * 86400, now - 15 * 86400))
        (jobs / "cccc3333-0000-0000-0000-000000000003.json").write_text(json.dumps({"state": "COMPLETED", "kind": "fill"}))
        r = b.cleanup_caches(now=now)
        self.assertEqual(r["masks_removed"], 1)
        self.assertFalse(old.exists()); self.assertTrue(new.exists())
        self.assertEqual(r["debug_removed"], 1)
        self.assertFalse(dbg.exists())
        self.assertEqual(r["job_states_removed"], 1)
        self.assertTrue((jobs / "aaaa1111-0000-0000-0000-000000000001.json").exists())
        self.assertTrue((jobs / "cccc3333-0000-0000-0000-000000000003.json").exists())

    def test_cleanup_mask_size_limit(self):
        now = time.time()
        b.CFG["mask_cache_max_mb"] = 0.00002  # ~21 bytes
        masks = self.tmp / "masks"; masks.mkdir()
        for i in range(3):
            (masks / f"m{i}.png").write_bytes(b"z" * 10)
        os.utime(masks / "m0.png", (now - 30, now - 30))
        os.utime(masks / "m1.png", (now - 20, now - 20))
        os.utime(masks / "m2.png", (now - 10, now - 10))
        r = b.cleanup_caches(now=now)
        self.assertGreaterEqual(r["masks_removed"], 1)
        self.assertTrue((masks / "m2.png").exists())


import os  # noqa: E402

if __name__ == "__main__":
    unittest.main()


class SamplingSummaryTests(unittest.TestCase):
    def test_12_and_24_events_yield_n_minus_1_intervals(self):
        for n in (12, 24):
            evs = [{"node": "9", "value": i + 1, "max": n, "t": 100.0 + i * 2.0} for i in range(n)]
            s = b._sampling_summary(evs, {"9"}, 99.0)
            self.assertEqual(len(s["sampling_steps_ms"]), n - 1, n)
            self.assertEqual(s["progress_events"], n)
            self.assertEqual(s["first_progress_latency_ms"], 1000.0)
            self.assertEqual(s["sampling_steps_values"], list(range(1, n + 1)))

    def test_other_node_progress_ignored(self):
        evs = [{"node": "7", "value": 1, "max": 12, "t": 100.0},
               {"node": "9", "value": 1, "max": 12, "t": 101.0},
               {"node": "7", "value": 2, "max": 12, "t": 101.5},
               {"node": "9", "value": 2, "max": 12, "t": 103.0}]
        s = b._sampling_summary(evs, {"9"}, 100.0)
        self.assertEqual(s["progress_events"], 2)
        self.assertEqual(len(s["sampling_steps_ms"]), 1)
        self.assertAlmostEqual(s["sampling_steps_ms"][0], 2000.0, places=1)

    def test_duplicates_dropped_and_missing_not_fabricated(self):
        evs = [{"node": "9", "value": 1, "max": 12, "t": 10.0},
               {"node": "9", "value": 1, "max": 12, "t": 11.0},   # duplicate value
               {"node": "9", "value": 2, "max": 12, "t": 14.0},
               {"node": "9", "value": 5, "max": 12, "t": 18.0}]   # missing 3,4 (not fabricated)
        s = b._sampling_summary(evs, {"9"}, 9.0)
        self.assertEqual(s["progress_duplicates"], 1)
        self.assertEqual(s["sampling_steps_values"], [1, 2, 5])
        self.assertEqual(len(s["sampling_steps_ms"]), 2)
        self.assertEqual(s["sampling_step_stats"]["n"], 2)

    def test_no_progress_returns_none(self):
        s = b._sampling_summary([], {"9"}, 1.0)
        self.assertIsNone(s["sampling_steps_ms"])
        self.assertIsNone(s["first_progress_latency_ms"])
        self.assertEqual(s["sampling_step_stats"]["n"], 0)

    def test_out_of_order_dropped(self):
        evs = [{"node": "9", "value": 1, "max": 12, "t": 10.0},
               {"node": "9", "value": 2, "max": 12, "t": 9.5},
               {"node": "9", "value": 3, "max": 12, "t": 12.0}]
        s = b._sampling_summary(evs, {"9"}, 9.0)
        self.assertEqual(s["progress_out_of_order"], 1)
        self.assertEqual(s["sampling_steps_values"], [1, 3])

    def test_workflow_meta_reads_actual_wf(self):
        wf = {"1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-fill-dev-Q8_0.gguf"}},
              "9": {"class_type": "KSampler", "inputs": {"sampler_name": "euler", "scheduler": "normal", "cfg": 1.0, "steps": 24, "seed": 5}},
              "8": {"class_type": "FluxGuidance", "inputs": {"guidance": 30.0}}}
        m = b._workflow_meta(wf)
        self.assertEqual(m["model"], "flux1-fill-dev-Q8_0.gguf")
        self.assertEqual((m["sampler"], m["scheduler"], m["cfg"], m["steps"], m["guidance"]), ("euler", "normal", 1.0, 24, 30.0))

    def test_eta_chronological_last_20_and_median(self):
        jobs = []
        now = 1000.0
        # 25 old slow jobs (exec 900s) then 20 newer fast jobs (exec 100s)
        for i in range(25):
            jobs.append({"ok": True, "kind": "fill", "ts": now + i, "exec_s": 900.0})
        for i in range(20):
            jobs.append({"ok": True, "kind": "fill", "ts": now + 100 + i, "exec_s": 100.0})
        jobs.append({"ok": True, "kind": "fill", "ts": now + 999, "exec_s": 0.0, "run_s": 5.0})  # no exec_s -> ignored
        e = b._eta_stats(jobs)
        self.assertEqual(e["samples"], 20)
        self.assertEqual(e["eta_median_s"], 100.0)
        self.assertEqual(e["confidence"], "p10-p90")

    def test_eta_excludes_queue_wait(self):
        jobs = [{"ok": True, "kind": "fill", "ts": 1, "exec_s": 50.0, "run_s": 300.0}]
        e = b._eta_stats(jobs)
        self.assertEqual(e["eta_median_s"], 50.0)
        self.assertEqual(e["confidence"], "median+/-25%")
        self.assertEqual(e["eta_range_s"], [37.5, 62.5])
