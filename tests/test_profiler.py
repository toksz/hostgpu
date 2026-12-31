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
