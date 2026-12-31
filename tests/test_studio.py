import base64
import io
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from PIL import Image
from bridge import bridge as b
from bridge import studio_api as studio


def png(color, alpha=False):
    image = Image.new("RGBA" if alpha else "RGB", (256, 256), color)
    if alpha:
        image.paste((0, 0, 0, 0), (50, 50, 180, 180))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


class StudioTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"STUDIO_KEY": "k"*32, "STUDIO_FILL_MODELS": "q8.gguf",
                                      "STUDIO_FILL_LORAS": "fabric.safetensors",
                                      "MOSS_COMFY_BASE": "http://worker"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = b._build_config()
        cfg["metrics_file"] = Path(tmp.name)/"metrics.json"
        for key, name in (("fill", "flux_fill"), ("moss_edit", "moss_edit"), ("moss", "moss_t2i")):
            cfg[key+"_workflow"] = Path("bridge/workflows/comfy_"+name+".json")
        config = patch.object(b, "CFG", cfg)
        config.start()
        self.addCleanup(config.stop)
        self.server = b.ThreadingHTTPServer(("127.0.0.1", 0), b.Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .025}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.root = "http://127.0.0.1:%s/studio/" % self.server.server_port

    def request(self, route, key="k"*32, **kwargs):
        headers = {"Authorization": "Bearer " + key}
        body = None
        if kwargs:
            body = bytearray()
            for field, value in kwargs.items():
                body.extend(('--test\r\nContent-Disposition: form-data; name="'+field+'"\r\n\r\n').encode())
                body.extend(value if isinstance(value, bytes) else str(value).encode())
                body.extend(b"\r\n")
            body.extend(b"--test--\r\n")
            headers["Content-Type"] = "multipart/form-data; boundary=test"
        with urlopen(Request(self.root+route, data=body, headers=headers), timeout=5) as r:
            return json.load(r) if r.headers.get_content_type()=="application/json" else r.read()

    def test_assets_and_auth(self):
        for path in studio.STATIC:
            self.assertTrue(self.request(path, key=""))
        self.assertIn(b"HostGPU", self.request(""))
        for name in ("api/config", "api/queue"):
            with self.assertRaises(HTTPError) as err:
                self.request(name, key="wrong")
            self.assertEqual(err.exception.code, 401)
        self.assertIn("q8.gguf", self.request("api/config")["models"])
        with self.assertRaises(HTTPError):
            self.request("../studio_api.py")
        with patch.dict(os.environ, STUDIO_KEY=""):
            with self.assertRaises(HTTPError):
                self.request("")

    def test_fill_and_create_isolated(self):
        def generate(model):
            return self.request("api/render", mode="fluxfill", profile="ultra", seed=9, n=2,
                                model=model, prompt="new fabric", lora="fabric.safetensors",
                                strength="0.35", image=png("blue"), mask=png("white", True))
        with patch.object(b, "comfy_upload", return_value="foo.png"), \
             patch.object(b, "comfy_run", return_value=png("red")) as run, ThreadPoolExecutor(2) as pool:
            result = list(pool.map(generate, ["", "q8.gguf"]))
            graphs = [c.args[0] for c in run.call_args_list]
            self.assertEqual(sum(g["1"]["inputs"]["unet_name"]=="q8.gguf" for g in graphs), 2)
            for graph in graphs:
                self.assertEqual(graph["9"]["inputs"]["steps"], 40)
                self.assertEqual(graph["fill_adapter"]["inputs"]["strength_model"], .35)
                self.assertEqual(graph["5"]["inputs"]["text"], "new fabric")
            self.assertEqual(result[0]["seeds"], [9, 10])
            final = Image.open(io.BytesIO(base64.b64decode(result[0]["images"][0])))
            self.assertEqual(final.getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(final.getpixel((100, 100)), (255, 0, 0))
            self.request("api/render", mode="create", size="832x1216", strength=0, prompt="forest")
            self.assertEqual(run.call_args.args[0]["4"]["inputs"]["strength_model"], 0)
            self.assertEqual(run.call_args.args[0]["9"]["inputs"]["width"], 832)
            self.assertEqual(b.CFG["presets"]["quality"], 24)

    def test_auto_moss(self):
        with patch.object(b, "segment_mask", return_value=png("white")) as segment, \
             patch.object(b, "comfy_upload", return_value="m.png"), \
             patch.object(b, "comfy_run", return_value=png("red")) as run:
            self.request("api/render", mode="moss", image=png("blue"), prompt="replace", target="shirt",
                         negative="seams", strength=.7)
            self.assertEqual(segment.call_args.args[1], ["shirt"])
            graph = run.call_args.args[0]
            self.assertEqual(graph["2"]["inputs"]["strength_model"], .7)
            self.assertEqual(graph["11"]["inputs"]["prompt"], "seams")

    def test_invalid_inputs(self):
        with patch.object(b, "comfy_upload") as upload:
            for opts in (dict(model="../file"), dict(lora="unlisted"), dict(strength="nan"), dict(n=5),
                         dict(seed=-1), dict(image=b"broken"), dict(target=""), dict(profile="unknown")):
                args = dict(mode="fluxfill", image=png("white"), profile="fast", prompt="jeans", target="pants")
                with self.assertRaises(HTTPError) as err:
                    self.request("api/render", **{**args, **opts})
                self.assertEqual(err.exception.code, 400)
            upload.assert_not_called()

    def test_local_assistant(self):
        result = dict(prompt="green velvet", target="sofa", negative="")
        payload = {"choices": [{"message": {"content": json.dumps(result)}}]}
        with patch.dict(os.environ, STUDIO_LLM_URL="http://127.0.0.1:8081/v1/chat/completions",
                        STUDIO_VISION="1"), patch.object(studio.urllib.request, "urlopen",
                        return_value=io.BytesIO(json.dumps(payload).encode())) as post:
            self.assertEqual(self.request("api/assist", mode="fluxfill", image=png("green"),
                                          prompt="grüner Samt"), result)
            msgs = json.loads(post.call_args.args[0].data)["messages"]
            self.assertIn("FLUX Fill", msgs[0]["content"])
            self.assertEqual(msgs[1]["content"][1]["type"], "image_url")
