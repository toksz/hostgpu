import io
import sys
import tempfile
import unittest
from pathlib import Path

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("benchmod", str(Path(__file__).resolve().parents[1] / "bridge" / "benchmark.py"))
bm = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(bm)
from PIL import Image


def png_bytes(color=(255, 0, 0)):
    b = io.BytesIO(); Image.new("RGB", (8, 8), color).save(b, format="PNG"); return b.getvalue()


WF = {"4": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
      "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "m.gguf"}}}


class BenchmarkResumeTests(unittest.TestCase):
    def test_fingerprint_ignores_upload_filename(self):
        wf_a = {"4": {"class_type": "LoadImage", "inputs": {"image": "bench_aaa.png"}},
                "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "m.gguf"}}}
        wf_b = {"4": {"class_type": "LoadImage", "inputs": {"image": "bench_bbb.png"}},
                "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "m.gguf"}}}
        fa = bm.configuration_fingerprint("m.gguf", 5, 12, "p", "m", "c", (752, 1088), bm.normalized_workflow(wf_a))
        fb = bm.configuration_fingerprint("m.gguf", 5, 12, "p", "m", "c", (752, 1088), bm.normalized_workflow(wf_b))
        self.assertEqual(fa, fb)

    def test_fingerprint_changes_with_model_steps_seed(self):
        base = bm.configuration_fingerprint("q4.gguf", 5, 12, "p", "m", "c", (752, 1088), bm.normalized_workflow(WF))
        self.assertNotEqual(base, bm.configuration_fingerprint("q8.gguf", 5, 12, "p", "m", "c", (752, 1088), bm.normalized_workflow(WF)))
        self.assertNotEqual(base, bm.configuration_fingerprint("q4.gguf", 6, 12, "p", "m", "c", (752, 1088), bm.normalized_workflow(WF)))
        self.assertNotEqual(base, bm.configuration_fingerprint("q4.gguf", 5, 24, "p", "m", "c", (752, 1088), bm.normalized_workflow(WF)))

    def test_can_resume_validates_checksum_and_png(self):
        out = Path(tempfile.mkdtemp())
        fp = "f" * 64
        data = png_bytes()
        (out / "k.png").write_bytes(data)
        prev = {"configuration_fingerprint": fp, "png_sha256": bm.sha256_bytes(data)}
        self.assertTrue(bm.can_resume(out, "k", prev, fp))
        self.assertFalse(bm.can_resume(out, "k", prev, "0" * 64))          # fingerprint mismatch
        self.assertFalse(bm.can_resume(out, "k", None, fp))                # no record
        (out / "k.png").write_bytes(b"not a png")                          # corrupt -> checksum mismatch
        self.assertFalse(bm.can_resume(out, "k", prev, fp))
        bad = {"configuration_fingerprint": fp, "png_sha256": bm.sha256_bytes(b"not a png")}
        self.assertFalse(bm.can_resume(out, "k", bad, fp))                 # checksum ok but undecodable


if __name__ == "__main__":
    unittest.main()
