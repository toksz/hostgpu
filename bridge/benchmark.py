"""Measure end-to-end /images/edits latency with fixed seeds and local previews."""
import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import statistics
import time
import urllib.request

from bridge import encode_multipart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", required=True, help="Bridge base URL including /v1")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--segment", required=True)
    parser.add_argument("--profiles", nargs="+", choices=["fast", "balanced", "quality"],
                        default=["fast", "balanced", "quality"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("benchmark-" + time.strftime("%Y%m%d-%H%M%S")))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    key = os.environ["BRIDGE_API_KEY"]
    image = args.image.read_bytes()
    mime = mimetypes.guess_type(args.image.name)[0] or "image/png"
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for profile in args.profiles:
        times = []
        for i in range(args.runs + 1):
            seed = (args.seed + i - 1) % (2**32)
            data, header = encode_multipart("image", "input" + args.image.suffix, mime, image, {
                "model": profile, "prompt": args.prompt, "segmentation_prompt": args.segment,
                "seed": str(seed), "response_format": "b64_json"})
            req = urllib.request.Request(args.url.rstrip("/") + "/images/edits", data=data,
                                         headers={"Authorization": "Bearer " + key, "Content-Type": header})
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=2400) as response:
                result = json.load(response)
            seconds = round(time.perf_counter() - start, 3)
            (args.out / f"{profile}-{seed}.png").write_bytes(base64.b64decode(result["data"][0]["b64_json"]))
            row = json.dumps(dict(profile=profile, seed=seed, warmup=i == 0, seconds=seconds))
            print(row, flush=True)
            with (args.out / "results.jsonl").open("a") as out:
                print(row, file=out)
            if i:
                times.append(seconds)
        print(profile, "median seconds excluding warmup", statistics.median(times))


if __name__ == "__main__":
    main()
