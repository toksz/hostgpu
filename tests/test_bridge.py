import base64
import io
import json
import os
import re
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch, Mock

from PIL import Image
from bridge import bridge as b


def encode(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def response(**data):
    return io.BytesIO(json.dumps(data).encode())


class TestBridge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, {}, clear=True):
            cfg = b._build_config()
        cfg.update(metrics_file=Path(tmp.name)/"metrics.json", moss_base="http://worker",
                   comfy_base="http://primary", fill_workflow=Path("bridge/workflows/comfy_flux_fill.json"))
        patcher = patch.object(b, "CFG", cfg)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.image = encode(Image.new("RGB", (257, 259), "blue"))
        self.mask = Image.new("RGBA", (257, 259), "white")
        self.mask.paste((0, 0, 0, 0), (12, 12, 257, 259))
        self.raw = encode(Image.new("RGB", (128, 128), "red"))

    def edit(self, manual=None, n=1):
        return b.localized_edits(self.image, "loose jeans", "", b.SEED_MAX, n, "test",
                                 "pants", manual, "quality")

    def test_manual_variants(self):
        with patch.object(b, "comfy_upload", return_value="foo.png") as upload, \
             patch.object(b, "flux_fill_edit", return_value=self.raw) as fill:
            images = self.edit(encode(self.mask), 2)
        upload.assert_called_once()
        self.assertEqual(upload.call_args.kwargs["base"], "http://worker")
        self.assertEqual([x.args[2] for x in fill.call_args_list], [b.SEED_MAX, 0])
        for data in images:
            out = Image.open(io.BytesIO(data))
            self.assertEqual(out.size, (257, 259))
            self.assertEqual(out.getpixel((256, 258)), (255, 0, 0))
            self.assertEqual(out.getpixel((11, 12)), (0, 0, 255))
        self.assertFalse((b.CFG["metrics_file"].parent/"debug").exists())

    def test_empty(self):
        with patch.object(b, "segment_mask", return_value=None), patch.object(b, "comfy_upload") as upload:
            with self.assertRaises(b.InvokeError) as err:
                self.edit()
            self.assertEqual(err.exception.status, 422)
            upload.assert_not_called()

    def test_fallback(self):
        b.CFG["allow_full"] = True
        with patch.object(b, "segment_mask", return_value=None), patch.object(b, "comfy_upload"), \
             patch.object(b, "moss_edit", return_value=self.raw):
            self.assertEqual(Image.open(io.BytesIO(self.edit()[0])).size, self.mask.size)

    def test_invalid_manual(self):
        b.CFG["allow_full"] = True
        for data in [self.image, b"bad", encode(Image.new("RGBA", self.mask.size, "white"))]:
            with self.assertRaises(b.InvokeError):
                self.edit(data)

    def test_segment_cached(self):
        mask = encode(Image.new("L", self.mask.size, 255))
        with patch.object(b.urllib.request, "urlopen", return_value=response(
                mask_b64=base64.b64encode(mask).decode(), refined=True)) as req, \
             patch.object(b, "comfy_upload"), patch.object(b, "flux_fill_edit", return_value=self.raw):
            self.edit()
            self.edit()
            req.assert_called_once()
            self.assertTrue(req.call_args.args[0].full_url.endswith("/segment"))

    def test_upload_isolation(self):
        sync = threading.Barrier(2)
        def post(req, **kwargs):
            sync.wait(2)
            self.assertIn(b'false', req.data)
            return response(name=re.search(rb'filename="([^"]+)"', req.data)[1].decode())
        with patch.object(b.urllib.request, "urlopen", side_effect=post), ThreadPoolExecutor(2) as pool:
            names = list(pool.map(lambda data: b.comfy_upload(data, "fill_in.png", "image/png"),
                                  [self.image, self.raw]))
        self.assertEqual(len(set(names)), 2)

    def test_budget(self):
        for size in [(4000, 3000), (301, 295), (20000, 16), (16, 20000)]:
            x, y = b.fill_size(size, 650000)
            self.assertEqual((x % 16, y % 16), (0, 0))
            self.assertLessEqual(x * y, 650000)

    def test_adapter(self):
        b.CFG["fill_models"]["fast"] = "flux1-fill-dev-Q6_K.gguf"
        b.CFG["fill_loras"]["fast"] = ("test.safetensors", .4)
        with patch.object(b, "comfy_run") as run:
            b.flux_fill_edit("jeans", "test.png", 9, 12, "fast")
            graph = run.call_args.args[0]
            self.assertEqual(graph["9"]["inputs"]["model"], ["fill_adapter", 0])
            self.assertEqual(graph["fill_adapter"]["inputs"]["model"], ["1", 0])
            self.assertIn("Q6_K", graph["1"]["inputs"]["unet_name"])
            b.flux_fill_edit("jeans", "test.png", 9)
            self.assertNotIn("fill_adapter", run.call_args.args[0])

    def test_websocket_completion(self):
        ws = Mock()
        first = threading.Event()
        def receive(**kwargs):
            first.wait(1)
            return json.dumps({"type":"execution_success", "data":{"prompt_id":"abc"}})
        ws.recv.side_effect = receive
        def request(method, path, body=None, **kwargs):
            if path == "/prompt":
                return {"prompt_id":"abc"}
            if path.startswith("/history"):
                if not first.is_set():
                    first.set()
                    return {}
                return {"abc":{"outputs":{"11":{"images":[{"filename":"out.png"}]}}}}
            if path.startswith("/view"):
                return self.raw
            self.fail(path)
        with patch("websockets.sync.client.connect", return_value=ws), patch.object(b, "comfy_request", side_effect=request):
            self.assertEqual(b.comfy_run({}), self.raw)

    def test_benchmark_http(self):
        import subprocess
        import sys
        b.CFG["api_key"] = "test"
        root = b.CFG["metrics_file"].parent
        photo = root / "photo.png"
        photo.write_bytes(self.image)
        data = encode(Image.new("L", self.mask.size, 255))
        with b.ThreadingHTTPServer(("127.0.0.1", 0), b.Handler) as server, \
             patch.object(b, "segment_mask", return_value=data), patch.object(b, "comfy_upload"), \
             patch.object(b, "flux_fill_edit", return_value=self.raw) as generate:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                subprocess.run([sys.executable, "bridge/benchmark.py", str(photo), "--url",
                                f"http://127.0.0.1:{server.server_port}/v1", "--prompt", "blue denim jeans",
                                "--segment", "pants", "--runs", "1", "--out", str(root / "out")],
                               env=dict(os.environ, BRIDGE_API_KEY="test", no_proxy="127.0.0.1"),
                               check=True, stdout=subprocess.PIPE, timeout=15)
                self.assertEqual([x.args[3] for x in generate.call_args_list], [12, 12, 16, 16, 24, 24])
                self.assertEqual(len(list((root / "out").glob("*.png"))), 6)
            finally:
                server.shutdown()
