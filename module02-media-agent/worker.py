"""Injected into the original Module 1 container. Never runs its ten-item main()."""

import base64
import hashlib
import io
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODEL = "Qwen/Qwen-Image-2512"


def validate(req):
    if not re.fullmatch(r"m02-[a-f0-9]{24}", req["name"]):
        raise ValueError("Unsafe request name")
    size = tuple(req["size"])
    if size not in ((832, 480), (1024, 1024)) or any(type(n) is not int for n in size):
        raise ValueError("Unsupported size")
    items = req["items"]
    if not isinstance(items, list) or not 1 <= len(items) <= (4 if size[0] == 832 else 5):
        raise ValueError("Invalid batch size")
    for item in items:
        p, s = item["prompt"], item["seed"]
        if not isinstance(p, str) or not p.strip() or len(p) > 3200:
            raise ValueError("Invalid prompt")
        if type(s) is not int or not 0 <= s < 2**32:
            raise ValueError("Invalid seed")
    return req


def load():
    sys.path.insert(0, "/app/src")
    from qwen_worker import MODEL_ID, QwenImagePipeline, torch

    if MODEL_ID != MODEL or not torch.cuda.is_available():
        raise RuntimeError("Expected the Module 1 Qwen GPU container")
    start = time.monotonic()
    pipe = QwenImagePipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")
    torch.cuda.synchronize()
    return pipe, torch, time.monotonic() - start


def render(req, engine, put):
    pipe, torch, loaded = engine
    width, height = req["size"]
    metrics = dict(
        request=req,
        model=MODEL,
        gpu=torch.cuda.get_device_name(0),
        steps=50,
        true_cfg_scale=4.0,
        load_s=loaded,
        images=[],
    )
    for i, item in enumerate(req["items"]):
        g = torch.Generator(device="cuda").manual_seed(item["seed"])
        torch.cuda.synchronize()
        start = time.monotonic()
        image = pipe(
            prompt=item["prompt"],
            width=width,
            height=height,
            generator=g,
            num_inference_steps=50,
            true_cfg_scale=4.0,
        ).images[0]
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data = buf.getvalue()
        put(i, data)
        metrics["images"].append(dict(generation_s=seconds, sha256=hashlib.sha256(data).hexdigest()))
        print("generated", i, "in", seconds, "seconds", flush=True)
    return metrics


def batch(req, root, engine):
    target = root / "module02" / validate(req)["name"]
    target.mkdir(parents=True, exist_ok=True)
    result = render(req, engine, lambda i, data: (target / f"{i}.png").write_bytes(data))
    # Metrics are the commit marker. No partial batch is eligible for review.
    (target / "metrics.json").write_text(json.dumps(result), encoding="utf-8")


def handler(engine):
    class SingleImage(BaseHTTPRequestHandler):
        used = False

        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply({"data": [{"id": MODEL}]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/render" or SingleImage.used:
                return self.send_error(409)
            try:
                n = int(self.headers["Content-Length"])
                if not 1 <= n <= 32000:
                    raise ValueError
                req = validate(json.loads(self.rfile.read(n)))
                if req["size"] != [832, 480] or len(req["items"]) != 1:
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                return self.send_error(400)
            SingleImage.used = True
            pixels = []
            m = render(req, engine, lambda i, data: pixels.append(base64.b64encode(data).decode()))
            self.reply(dict(metrics=m, png=pixels[0]))

    return SingleImage


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        # Only behind Nebius's token-authenticated gateway for Q1.
        HTTPServer(("0.0.0.0", 8000), handler(load())).serve_forever()
    else:
        req = validate(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
        batch(req, Path("/data"), load())
