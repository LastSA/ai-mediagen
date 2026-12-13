"""Only code here may create Nebius resources. Prices and permission come from the operator."""

import base64
import json
import math
import os
import re
import shutil
import subprocess
import time
from uuid import uuid4

import nebius_serverless as ns
import requests

from common import ROOT, SetupError, digest, read_json, required, write_json
from vision import png
from worker import MODEL, validate

END_STATES = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
DEADLINE = 1200


def name():
    return "m02-" + uuid4().hex[:24]


def estimate(seconds, rate, count):
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid cost inputs")
    total = seconds * rate / 3600
    return dict(
        wall_s=seconds,
        rate_usd_hour=rate,
        gpu_estimate_usd=total,
        per_image_usd=total / count if count else None,
    )


def config(jobs, budget, endpoint=False):
    if not 1 <= jobs <= 3 or (endpoint and jobs != 1):
        raise SetupError("Invalid GPU run limit.")
    rate = float(required("H200_USD_PER_HOUR"))
    plan = estimate(DEADLINE * jobs, rate, 0)["gpu_estimate_usd"]
    if budget is None or not math.isfinite(budget) or budget < plan:
        raise SetupError(f"Plan needs approval of approximately USD {plan:.4f} for GPU only.")
    for cmd in ["nebius"] if endpoint else ["nebius", "aws"]:
        if not shutil.which(cmd):
            raise SetupError(f"Install and configure the {cmd} CLI.")
    opts = dict(
        image=required("QWEN_IMAGE"),
        gpu="h200",
        pricing="spot",
        disk="250Gi",
        registry_secret=os.getenv("REGISTRY_SECRET_VERSION") or None,
        subnet_id=os.getenv("SUBNET_ID") or None,
    )
    if not endpoint:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", required("BUCKET")):
            raise SetupError("Expected a bare bucket name.")
        if not re.fullmatch(r"https://storage\.[a-z0-9-]+\.nebius\.cloud/?", required("S3_ENDPOINT_URL")):
            raise SetupError("Expected a Nebius HTTPS storage endpoint.")
    return rate, opts


def verify(folder, req):
    m = read_json(folder / "metrics.json")
    if (
        m["request"] != req
        or m["model"] != MODEL
        or "H200" not in m["gpu"]
        or m["steps"] != 50
        or m["true_cfg_scale"] != 4.0
        or len(m["images"]) != len(req["items"])
    ):
        raise ValueError("Mismatched worker response")
    for s in [m["load_s"], *(row["generation_s"] for row in m["images"])]:
        if type(s) not in (int, float) or not math.isfinite(s) or s < 0:
            raise ValueError("Invalid worker timings")
    paths = []
    for i, row in enumerate(m["images"]):
        path = folder / f"{i}.png"
        if digest(png(path.read_bytes(), tuple(req["size"]))) != row["sha256"]:
            raise ValueError("Worker checksum mismatch")
        paths.append(path)
    return paths


def cleanup(run, kind, res):
    """Operate only on the ID this process created. Verify deletion, retry transient conflicts."""
    if not res.id:
        run.log("check_console_by_name", name=res.name, kind=kind)
        raise SetupError("Creation did not return an ID. Check logs and console by name before retrying.")
    for _ in range(30):
        command = ["nebius", "ai", kind]
        try:
            r = subprocess.run(
                command + ["get", "--id", res.id, "--format", "json"],
                capture_output=True,
                text=True,
                timeout=35,
            )
            if r.returncode and "NotFound" in r.stderr:
                run.log("deleted", kind=kind, id=res.id)
                return
            r.check_returncode()
            state = json.loads(r.stdout)["status"]["state"]
            run.log("cleanup", kind=kind, id=res.id, state=state)
            if state == "DELETED":
                return
            if state not in ("CANCELLING", "DELETING", "STOPPING"):
                action = "cancel" if kind == "job" and state not in END_STATES else "delete"
                subprocess.run(
                    command + [action, "--id", res.id, "--async"],
                    check=True,
                    capture_output=True,
                    timeout=35,
                )
        except (subprocess.SubprocessError, ValueError, KeyError) as exc:
            run.log("cleanup_retry", id=res.id, error=type(exc).__name__)
        time.sleep(10)
    raise SetupError("Deletion unverified. Check the resource ID in events.jsonl immediately.")


class Cloud:
    def __init__(self, run, limit, budget, endpoint=False):
        self.run, self.limit, self.budget = run, limit, budget
        self.rate, self.opts = config(limit, budget, endpoint)
        self.costs = []
        self.is_endpoint = endpoint
        self.ep = None
        self.closed = False
        self.used = False
        self.run.log(
            "cloud_plan",
            gpu="h200",
            pricing="spot",
            limit=limit,
            endpoint=endpoint,
            reserved_usd=estimate(DEADLINE * limit, self.rate, 0)["gpu_estimate_usd"],
        )

    def spec(self, tag):
        return dict(**self.opts, name=tag, inject_files=[f"{ROOT / 'worker.py'}:/m02/worker.py"])

    def job(self, items, size):
        if self.is_endpoint or self.limit < 1:
            raise SetupError("No more Jobs authorized.")
        if (
            sum(x["gpu_estimate_usd"] for x in self.costs) + self.rate * DEADLINE / 3600
            > self.budget + 1e-8
        ):
            raise SetupError("GPU estimate exceeds budget.")
        tag = name()
        req = validate(dict(name=tag, size=list(size), items=items))
        folder = self.run.folder / tag
        folder.mkdir()
        request = folder / "request.json"
        write_json(request, req)
        if request.stat().st_size > 65536:
            raise SetupError("Shorten the prompts to fit file injection.")
        bucket = required("BUCKET")
        aws = ["aws", "--endpoint-url", required("S3_ENDPOINT_URL")]
        subprocess.run(
            aws + ["s3api", "head-bucket", "--bucket", bucket], capture_output=True, check=True, timeout=60
        )
        spec = self.spec(tag)
        spec["inject_files"].append(f"{request.resolve()}:/m02/request.json")
        job = ns.Job(
            **spec,
            command=["python", "/m02/worker.py", "/m02/request.json"],
            timeout=DEADLINE,
            restart_attempts=0,
            volumes=[f"s3://{bucket}:/data"],
        )
        self.limit -= 1
        self.run.log("creating_job", name=tag)
        start = time.monotonic()
        try:
            job.create(quiet=True)
            self.run.log("created_job", id=job.id)
            job.wait("25m", quiet=True)
            if job.status != "COMPLETED":
                raise SetupError("Job did not complete. No automatic relaunch.")
        finally:
            try:
                cost = estimate(
                    time.monotonic() - start, self.rate, len(items) if job.status == "COMPLETED" else 0
                )
                self.costs.append(cost)
                detail = ((job.record or {}).get("status", {}).get("state_details") or {}).get("code")
                self.run.log("job_returned", name=tag, state=job.status, detail=detail, **cost)
            finally:
                cleanup(self.run, "job", job)
        for f in ["metrics.json", *(f"{i}.png" for i in range(len(items)))]:
            subprocess.run(
                aws + ["s3", "cp", f"s3://{bucket}/module02/{tag}/{f}", str(folder / f)],
                check=True,
                capture_output=True,
                timeout=90,
            )
        return verify(folder, req)

    def start(self):
        if not self.is_endpoint or self.ep is not None:
            raise SetupError("Only one Endpoint is permitted.")
        self.tag = name()
        self.ep = ns.Endpoint(
            **self.spec(self.tag), command=["python", "/m02/worker.py", "--serve"], port=8000, auth="token"
        )
        self.started = time.monotonic()
        self.run.log("creating_endpoint", name=self.tag)
        self.ep.create(quiet=True)
        self.run.log("created_endpoint", id=self.ep.id)
        self.ep.wait("17m", probe="/v1/models", quiet=True)
        if self.ep.status != "RUNNING":
            raise SetupError("Endpoint unavailable.")

    def image(self, prompt):
        if not self.ep or self.used or self.closed or time.monotonic() - self.started >= DEADLINE:
            raise SetupError("Endpoint request outside approved limits.")
        req = validate(dict(name=self.tag, size=[832, 480], items=[dict(prompt=prompt, seed=7)]))
        self.used = True
        response = requests.post(
            self.ep.url.rstrip("/") + "/render",
            json=req,
            headers={"Authorization": f"Bearer {self.ep.token}"},
            allow_redirects=False,
            timeout=(15, 120),
        )
        response.raise_for_status()
        data = response.json()
        folder = self.run.folder / self.tag
        folder.mkdir()
        write_json(folder / "metrics.json", data["metrics"])
        (folder / "0.png").write_bytes(base64.b64decode(data["png"], validate=True))
        return verify(folder, req)[0]

    def close(self):
        if self.ep is None or self.closed:
            return
        try:
            if self.ep.id:
                self.ep.stop(quiet=True)
                self.ep.wait("3m", until="stopped", quiet=True)
        finally:
            cleanup(self.run, "endpoint", self.ep)
            self.closed = True
            c = estimate(time.monotonic() - self.started, self.rate, int(self.used))
            self.costs.append(c)
            self.run.log("endpoint_closed", **c)
