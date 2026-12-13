"""Run from a terminal or a notebook subprocess. All paid paths are opt-in."""

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
from dotenv import load_dotenv

from cards import cards
from cloud import Cloud, DEADLINE, estimate
from common import ROOT, Run, SetupError, digest, model, read_json, required
from course.lesson04 import CASES, FIXTURES
from leo import leo
from piping import FIVE, draw
from vision import RECORDED, RECORDS, evaluate, png


def check():
    refs = read_json(RECORDED / "references.json")
    for key in RECORDS:
        if digest(png((RECORDED / f"{key}.png").read_bytes())) != refs[key]["sha256"]:
            raise ValueError("Changed piping PNG")
    hashes = read_json(ROOT / "course" / "source_hashes.json")
    for file in CASES:
        if digest((FIXTURES / file).read_bytes()) != hashes[file]:
            raise ValueError("Changed course fixture")
    info = dict(
        piping_files=len(RECORDS),
        course_files=len(CASES),
        configured={
            k: bool(os.getenv(k))
            for k in ["NEBIUS_API_KEY", "LLM_API_KEY", "QWEN_IMAGE", "BUCKET", "H200_USD_PER_HOUR"]
        },
        cli={k: bool(shutil.which(k)) for k in ["nebius", "aws"]},
    )
    if os.getenv("H200_USD_PER_HOUR"):
        info["plan_usd_gpu_only"] = {
            f"{n}_starts": estimate(n * DEADLINE, float(required("H200_USD_PER_HOUR")), 0)[
                "gpu_estimate_usd"
            ]
            for n in (1, 2, 3)
        }
    return info


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", choices=["check", "q1", "q2", "q3", "q4", "q5", "q6", "evaluate", "replay", "draw", "five"]
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--allow-api", action="store_true", help="Permit paid LLM calls")
    mode.add_argument(
        "--local", action="store_true", help="Use only the optional local llama-server for LLM calls"
    )
    p.add_argument(
        "--gpu-budget", type=float, help="Authorize real GPU use up to this planning estimate in USD"
    )
    p.add_argument("--retries", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--text-planner", action="store_true", help="Send pixels to judge only")
    p.add_argument("--labels", type=Path, default=RECORDED / "references.json")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--id", choices=RECORDS)
    g.add_argument("--request", help="Custom visual specification for draw")
    p.add_argument("--summary", type=Path, help="Q2 live summary.json for Q3")
    a = p.parse_args(argv)
    if a.task not in ("check", "q3") and not (a.local or a.allow_api):
        p.error("Choose --local or explicitly authorize token charges with --allow-api.")
    if a.task in ("draw", "five") and a.gpu_budget is None:
        p.error("draw and five need --gpu-budget USD. Use replay for zero GPU.")
    if a.gpu_budget is not None and a.task not in ("draw", "five", "q1", "q2"):
        p.error("This task accepts no GPU budget.")
    if a.task == "q3" and not a.summary:
        p.error("Supply --summary pointing to the live Q2 summary.json.")
    if a.request is not None and (a.task != "draw" or not 1 <= len(a.request.strip()) <= 900):
        p.error("--request takes 1-900 characters and is only available for draw.")
    if a.id and a.task not in ("draw", "replay"):
        p.error("--id is only for draw or replay.")
    return a


async def execute(a, run):
    if a.task in ("q4", "q5", "q6"):
        if not a.local:
            required("NEBIUS_API_KEY")
        return await cards(run, int(a.task[1]), a.local)
    cloud = None
    if a.gpu_budget is not None:
        limit = 1 if a.task in ("q1", "q2") else 1 + a.retries
        cloud = Cloud(run, limit, a.gpu_budget, endpoint=a.task == "q1")
    if a.task in ("q1", "q2"):
        return await leo(run, int(a.task[1]), model("planner", a.local), cloud)
    vision = model("judge", a.local)
    if a.task == "evaluate":
        return await evaluate(run, vision, a.labels)
    ids = FIVE if a.task == "five" else [a.id or "P001"]
    specs = {key: RECORDS[key] for key in ids}
    if a.request:
        specs = {
            "custom": dict(prompt="Isometric piping concept illustration. " + a.request.strip(), seed=42)
        }
    return await draw(
        run,
        specs,
        model("planner", a.local),
        vision,
        cloud,
        a.retries if cloud else 0,
        show=not a.text_planner,
    )


def main(argv=None):
    load_dotenv(ROOT / ".env", override=False)
    a = parse(argv)
    run = None
    try:
        if a.task == "q3":
            x = read_json(a.summary)
            if x.get("mode") != "Qwen H200" or x.get("question") != 2 or not x["generated"]:
                raise SetupError("Q3 needs completed Qwen Q2 GPU output. No replay cost.")
            (m,) = x["gpu_metrics"]
            result = estimate(m["wall_s"], m["rate_usd_hour"], x["generated"])
        elif a.task == "check":
            result = check()
        else:
            check()
            run = Run(a.task)
            print("Output", run.folder.relative_to(ROOT), flush=True)
            result = asyncio.run(execute(a, run))
        print(json.dumps(result, indent=2))
        return int(bool(result.get("errors")))
    except (Exception, KeyboardInterrupt) as exc:
        message = str(exc) if isinstance(exc, SetupError) else type(exc).__name__
        if run:
            run.log("aborted", error=message)
        print(
            "Stopped.",
            message,
            "Inspect the last log event and verify cleanup for any live run.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
