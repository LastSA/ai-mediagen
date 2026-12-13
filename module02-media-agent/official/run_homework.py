"""Module 2 homework, Q1-Q6, as one script. The official course setup, unchanged:
Sana on a spot H100 (Endpoint for Q1, Job for Q2/Q3), 832x480, the course worker image and seed,
GLM-5.3-Flash on Nebius Token Factory. Only the homework's own edits are applied.

The code below is the notebooks' cells (03-gpu-tools.ipynb, 04-judge-loop.ipynb) in order.
gen.py, agent_utils.py, gpu_utils.py and job_gen.py next to it are the course files, unchanged.

    python run_homework.py            # everything: Q1-Q3 start GPUs (about $0.30), then Q4-Q6
    python run_homework.py --judge    # only Q4-Q6, no GPU, a few cents of LLM tokens
    python run_homework.py --gpu      # only Q1-Q3

Needs .env next to this file: NEBIUS_API_KEY, BUCKET, S3_ENDPOINT_URL. And a working `nebius`
CLI profile plus the AWS CLI for the bucket, both from Module 1.
Writes results/answers.json and results/log.txt. Cleans up Endpoints and Jobs even on failure.
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
os.chdir(CODE)  # out/ and results/ go next to this script

import dotenv  # noqa: E402

dotenv.load_dotenv(CODE / ".env", override=True)  # before gpu_utils: it reads S3_ENDPOINT_URL

from pydantic import BaseModel, model_validator  # noqa: E402
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext  # noqa: E402

import agent_utils  # noqa: E402

RESULTS = CODE / "results"
RESULTS.mkdir(exist_ok=True)
answers: dict = {}


class Tee:
    """Print to the terminal and to results/log.txt."""

    def __init__(self, path):
        self.file, self.out = open(path, "a", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.out.flush()


sys.stdout = Tee(RESULTS / "log.txt")


def save():
    (RESULTS / "answers.json").write_text(json.dumps(answers, indent=2, default=str))


def heading(text):
    print(f"\n{'=' * 70}\n{text}  [{datetime.now():%H:%M:%S}]\n{'=' * 70}", flush=True)


IDEA = (  # the homework's idea, in place of Emma's
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
KEYFRAME_SIZE = (832, 480)


# =============================================================== 2.3 section 1: Endpoint (Q1)


async def q1(model):
    import nebius_serverless as ns
    from gen import ImageGenerator

    SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
    endpoints = {}
    running_since = {}
    images = []

    def start_endpoint(model: Literal["sana"]) -> str:
        """
        Start a GPU endpoint for the model and wait until it's ready.
        sana generates images. It takes several minutes. A running endpoint is reused.
        """
        endpoint = endpoints.get(model)
        if endpoint is None:
            name = f"agent-sana-{datetime.now():%Y%m%d-%H%M%S}"
            endpoint = ns.Endpoint(
                name=name,
                image="cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1",
                port=8000,
                gpu=os.getenv("GPU", "h100"),
                pricing="spot",
                disk="500Gi",
                shm="16Gi",
            ).create()
            endpoints[model] = endpoint
            running_since[model] = time.monotonic()
            print(f"Created {name}: {endpoint.id}")
        elif model not in running_since:
            endpoint.start()
            running_since[model] = time.monotonic()
        endpoint.wait("30m", probe="/v1/models")
        if endpoint.status != "RUNNING":
            raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
        return f"The {model} endpoint is ready"

    def stop_endpoint(model: Literal["sana"]) -> str:
        """
        Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
        start_endpoint starts it again.
        """
        if model not in running_since:
            return f"The {model} endpoint isn't running"
        endpoints[model].stop()
        endpoints[model].wait("10m", until="stopped")
        seconds = time.monotonic() - running_since.pop(model)
        print(f"Endpoint ran {seconds:.0f} s (about ${seconds / 3600 * 2.07:.3f})")
        answers.setdefault("q1_endpoint_seconds", []).append(round(seconds))
        return f"The {model} endpoint is stopped"

    def generate_image(prompt: str) -> str:
        """
        Generate an image with the sana endpoint, save it and return the path.
        """
        if "sana" not in running_since:
            raise ModelRetry("The sana endpoint isn't running. Call start_endpoint('sana') first.")
        endpoint = endpoints["sana"]
        generator = ImageGenerator(endpoint.url, SANA_MODEL, token=endpoint.token, size="832x480")
        path = generator.generate_image_tool(prompt)
        images.append((path, prompt))
        return path

    media_instructions = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()
    media_agent = Agent(
        name="media_agent",
        model=model,
        tools=[start_endpoint, stop_endpoint, generate_image],
        instructions=media_instructions,
    )
    callback = CountingCallback(media_agent)
    try:
        result = await media_agent.run(IDEA, event_stream_handler=callback)
        print(result.output)
    finally:
        for m in list(running_since):  # stop_endpoints()
            stop_endpoint(m)
        for m in list(endpoints):  # delete_endpoints()
            print(f"Deleting endpoint {endpoints[m].id}")
            endpoints.pop(m).delete()
        answers["q1_tool_calls"] = callback.calls
        answers["Q1"] = len(callback.calls)
        answers["q1_images"] = [p for p, _ in images]
        save()
    print(f"\n>>> Q1: {answers['Q1']} tool calls: {callback.calls}")


# =============================================================== 2.3 section 2: Job (Q2, Q3)


async def q2_q3(model):
    import nebius_serverless as ns
    from gpu_utils import s3

    WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
    BUCKET = os.environ.get("BUCKET")
    FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
    MAX_OPTIONS = 4
    jobs, options, job_runs = [], [], []

    def preempted(job) -> bool:
        details = job.record["status"].get("state_details") or {}
        return job.status == "ERROR" and details.get("code") == "Preempted"

    def generate_keyframe_options(prompts: list[str]) -> list[str]:
        """
        Generate one image per prompt with sana, all in one GPU Job, and return their paths.
        Send 2 to 4 different prompts for the same idea.
        The Job starts a GPU, loads the model once, makes the images and stops by itself.
        It takes several minutes.
        """
        if not 1 <= len(prompts) <= MAX_OPTIONS:
            print(f"(refused: {len(prompts)} prompts, no Job started)")
            raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")

        name = f"images-{datetime.now():%Y%m%d-%H%M%S}"
        local = Path("out/jobs") / name
        local.mkdir(parents=True, exist_ok=True)
        request = local / "request.json"
        width, height = KEYFRAME_SIZE
        request.write_text(
            json.dumps(
                {
                    "kind": "images",
                    "prompts": prompts,
                    "width": width,
                    "height": height,
                    "out": f"/data/jobs/{name}",
                }
            )
        )

        started = time.monotonic()
        for attempt in (1, 2):
            job = ns.Job(
                name=f"{name}-{attempt}",
                image=WORKER_IMAGE,
                command=["python", "/job/job_gen.py", "/job/request.json"],
                gpu=os.getenv("GPU", "h100"),
                pricing="spot",
                timeout="1h",
                disk="500Gi",
                volumes=[f"s3://{BUCKET}:/data"],
                inject_files=[
                    f"{CODE / 'job_gen.py'}:/job/job_gen.py",
                    f"{request.resolve()}:/job/request.json",
                ],
            ).create()
            jobs.append(job)
            job.wait()
            if not preempted(job):
                break
            print(f"Job {job.id} was preempted: creating it once more")
        seconds = time.monotonic() - started
        if job.status != "COMPLETED":
            raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")

        files = [f"image-{i}.png" for i in range(len(prompts))]
        for f in [*files, "metrics.json"]:
            s3("cp", f"s3://{BUCKET}/jobs/{name}/{f}", str(local / f))
        metrics = json.loads((local / "metrics.json").read_text())
        paths = [str(local / f) for f in files]
        options.extend(zip(paths, prompts, strict=True))
        # Q3, as the homework asks
        job_cost = seconds / 3600 * 2.07
        cost_per_image = job_cost / len(paths)
        job_runs.append(
            dict(job=job.id, seconds=round(seconds, 1), images=len(paths), job_cost=job_cost,
                 cost_per_image=cost_per_image, metrics=metrics)
        )
        print(f"Job seconds: {seconds:.0f}, images: {len(paths)}, job cost ${job_cost:.4f}, "
              f"per image ${cost_per_image:.4f}")
        return paths

    job_instructions = """
You make keyframe options for an animated Christmas card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()
    job_agent = Agent(
        name="job_agent",
        model=model,
        tools=[generate_keyframe_options],
        output_type=list[str],
        instructions=job_instructions,
    )
    callback = CountingCallback(job_agent)
    start = time.monotonic()
    try:
        result = await job_agent.run(IDEA, event_stream_handler=callback)
        print(result.output)
    finally:
        for job in jobs:  # cancel_job()
            job.get(quiet=True)
            if job.status not in FINAL:
                print(f"Cancelling job {job.id}")
                job.cancel()
        answers["q2_tool_calls"] = callback.calls
        answers["Q2"] = len(options)
        answers["q2_option_paths"] = [p for p, _ in options]
        answers["q3_jobs"] = job_runs
        answers["job_ids"] = [j.id for j in jobs]
        if job_runs:
            # The Q2 Job: the one that made the images (normally the only one)
            answers["Q3"] = round(job_runs[0]["cost_per_image"], 4)
        save()
    print(f"run took {time.monotonic() - start:.0f} s")
    print(f"\n>>> Q2: len(options) = {answers['Q2']}")
    print(f">>> Q3: ${answers.get('Q3')} per image")


def cleanup_all():
    """The 2.3 Clean up cell."""
    from gpu_utils import delete_agent_endpoints, delete_unfinished_jobs

    heading("Clean up")
    try:
        delete_agent_endpoints()
        delete_unfinished_jobs(answers.get("job_ids", []))
    except Exception as exc:  # never hide the answers because of cleanup
        print(f"Clean up error: {exc}. Run `nebius ai endpoint list` and `nebius ai job list`.")


# =============================================================== 2.4: judge (Q4, Q5, Q6)

FIXTURES = CODE / "judge-fixtures"
FULL_NOT = "Must not show: people or faces, readable text or letters, logos or brand names"
SHORT_NOT = "Must not show: people or faces"


def make_brief(must_not: str) -> str:
    return f"""
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
{must_not}

""".strip()


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def image_judge_for(model, brief) -> Agent:
    IMAGE_JUDGE = f"""
You review keyframes for an animated Christmas card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()
    return Agent(model=model, name="image_judge", output_type=Review, instructions=IMAGE_JUDGE)


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


CASES = {
    "02-first-image.png": "PASS",
    "2b_gift_under_stars.webp": "RETRY",
    "h100_k01_illustration.png": "RETRY",
}


async def q4(tf_model):
    image_judge = image_judge_for(tf_model, make_brief(SHORT_NOT))
    rows = []
    for name in CASES:
        r = (await judge(image_judge, FIXTURES / name)).output
        print(name, r.verdict, r.problems)
        rows.append(dict(image=name, verdict=r.verdict, problems=r.problems))
    answers["q4_reviews"] = rows
    answers["Q4"] = sum(r["verdict"] == "PASS" for r in rows)
    save()
    print(f"\n>>> Q4: {answers['Q4']} of 3 got PASS")


async def q5(tf_model):
    image_judge = image_judge_for(tf_model, make_brief(FULL_NOT))
    matches, rows = 0, []
    for name, expected in CASES.items():
        for _ in range(5):
            result = await judge(image_judge, FIXTURES / name)
            matches += result.output.verdict == expected
            print(name, result.output.verdict, "(reference", expected + ")")
            rows.append(dict(image=name, verdict=result.output.verdict, reference=expected))
    answers["q5_reviews"] = rows
    answers["Q5"] = int(matches)
    save()
    print(f"\n>>> Q5: {matches} of 15 match the reference")


async def q6(media_model, tf_model):
    brief = make_brief(FULL_NOT)
    image_judge = image_judge_for(tf_model, brief)
    KEYFRAME_BATCHES = [
        ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],
        ["02-first-image.png"],
    ]
    CLIP = "h100_k01_clip.mp4"

    @dataclass
    class Card:
        max_options: int = 4
        max_batches: int = 2
        batches: dict[tuple, list[str]] = field(default_factory=dict)
        reviews: dict[str, Review] = field(default_factory=dict)
        clips: list[str] | None = None

        def options(self) -> list[str]:
            return [name for batch in self.batches.values() for name in batch]

    def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
        """
        Generate one image per prompt as keyframe options for the card, and return their file names.
        Send different prompts for the same brief, then check each image with review_image.
        """
        card = ctx.deps
        if not 1 <= len(prompts) <= card.max_options:
            raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
        key = tuple(prompts)
        if key in card.batches:
            return card.batches[key]
        if len(card.batches) >= card.max_batches:
            return "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, or tell the user none did."
        card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
        return card.batches[key]

    async def review_image(ctx: RunContext[Card], image: str) -> Review:
        """
        Check a keyframe option against the brief before making a video from it.
        Pass one of the file names generate_keyframe_options returned.
        Returns PASS, or RETRY with the problems and a fix for the prompt.
        """
        card = ctx.deps
        if image not in card.options():
            raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
        if image not in card.reviews:
            card.reviews[image] = (await judge(image_judge, FIXTURES / image, usage=ctx.usage)).output
        return card.reviews[image]

    def gate(card: Card, keyframe: str) -> str | None:
        if card.clips is not None:
            return "This card already has its video. Tell the user its name and stop."
        if keyframe not in card.options():
            return f"{keyframe} isn't one of this card's keyframe options."
        review = card.reviews.get(keyframe)
        if review is None:
            return f"{keyframe} hasn't been reviewed. Check it with review_image first."
        if review.verdict != "PASS":
            return f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
        return None

    def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
        """
        Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name.
        The prompt says what moves in the clip.
        """
        card = ctx.deps
        refusal = gate(card, keyframe)
        if refusal:
            raise ModelRetry(refusal)
        card.clips = [CLIP]  # replay: no video is generated
        return CLIP

    media_instructions = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()
    media_agent = Agent(
        name="media_agent",
        model=media_model,
        deps_type=Card,
        tools=[generate_keyframe_options, review_image, generate_video],
        instructions=media_instructions,
    )
    card = Card(max_batches=1)
    callback = CountingCallback(media_agent)
    result = await media_agent.run(brief, deps=card, event_stream_handler=callback)
    print(result.output)
    answers["q6_tool_calls"] = callback.calls
    answers["q6_reviews"] = {k: v.model_dump() for k, v in card.reviews.items()}
    answers["q6_clips"] = card.clips
    answers["Q6"] = len(card.reviews)
    save()
    print(f"\n>>> Q6: {len(card.reviews)} reviews, card.clips = {card.clips}")


# =============================================================== shared

OPTIONS = {  # the homework's choices: pick the closest
    "Q1": [1, 3, 5, 7],
    "Q2": [0, 4, 6, 10],
    "Q3": [0.003, 0.03, 0.10, 0.30],
    "Q4": [0, 1, 2, 3],
    "Q5": [5, 9, 12, 15],
    "Q6": [1, 2, 3, 4],
}


class CountingCallback(agent_utils.NamedCallback):
    """NamedCallback (prints TOOL CALL lines), also counting them."""

    def __init__(self, agent):
        super().__init__(agent)
        self.calls = []

    async def print_function_calls(self, ctx, event):
        from pydantic_ai.messages import FunctionToolCallEvent

        if isinstance(event, FunctionToolCallEvent):
            self.calls.append(event.part.tool_name)
        return await super().print_function_calls(ctx, event)


def preflight(gpu: bool):
    problems = []
    for f in ["gen.py", "agent_utils.py", "gpu_utils.py", "job_gen.py", *(f"judge-fixtures/{n}" for n in CASES)]:
        if not (CODE / f).is_file():
            problems.append(f"missing {f}")
    if not os.getenv("NEBIUS_API_KEY"):
        problems.append("NEBIUS_API_KEY is not set in .env")
    if gpu:
        if not os.getenv("BUCKET"):
            problems.append("BUCKET is not set in .env")
        if not os.getenv("S3_ENDPOINT_URL"):
            problems.append("S3_ENDPOINT_URL is not set in .env (your bucket's region)")
        for cli in ("nebius", "aws"):
            if not shutil.which(cli):
                problems.append(f"the {cli} CLI is not installed or not on PATH")
        if shutil.which("nebius"):
            r = subprocess.run(["nebius", "iam", "whoami"], capture_output=True, text=True)
            if r.returncode:
                problems.append("`nebius iam whoami` failed: log in with your Module 1 profile")
    if problems:
        print("Fix these first:\n  - " + "\n  - ".join(problems))
        sys.exit(1)


async def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--gpu", action="store_true", help="only Q1-Q3")
    g.add_argument("--judge", action="store_true", help="only Q4-Q6 (no GPU)")
    p.add_argument("--yes", action="store_true", help="don't ask before starting GPUs")
    a = p.parse_args()
    do_gpu, do_judge = not a.judge, not a.gpu
    preflight(do_gpu)
    if (RESULTS / "answers.json").is_file():
        answers.update(json.loads((RESULTS / "answers.json").read_text()))

    if do_gpu and not a.yes:
        ok = input("Q1-Q3 start a spot H100 Endpoint and a Job (about $0.30 in total). Continue? [y/N] ")
        if ok.strip().lower() != "y":
            sys.exit("Stopped. Nothing was started.")

    model = agent_utils.lesson_model()
    tf_model = agent_utils.token_factory_model(agent_utils.MODEL_NAME)
    try:
        if do_gpu:
            heading("Q1: Endpoint agent (2.3 section 1)")
            try:
                await q1(model)
            except Exception as exc:
                print(f"Q1 failed: {type(exc).__name__}: {exc}")
            heading("Q2 + Q3: Job agent (2.3 section 2)")
            try:
                await q2_q3(model)
            except Exception as exc:
                print(f"Q2/Q3 failed: {type(exc).__name__}: {exc}")
    finally:
        if do_gpu:
            cleanup_all()
    if do_judge:
        for title, coro in [
            ("Q4: judge with the short brief", lambda: q4(tf_model)),
            ("Q5: judge consistency, 15 calls", lambda: q5(tf_model)),
            ("Q6: review loop with one batch", lambda: q6(model, tf_model)),
        ]:
            heading(title)
            try:
                await coro()
            except Exception as exc:
                print(f"{title} failed: {type(exc).__name__}: {exc}")

    heading("ANSWERS")
    for q, choices in OPTIONS.items():
        value = answers.get(q)
        if value is None:
            print(f"{q}: not run / failed, see the log above")
            continue
        pick = min(choices, key=lambda c: abs(c - value))
        shown = f"${value:.4f}" if q == "Q3" else value
        tick = f"${pick:g}" if q == "Q3" else pick
        print(f"{q}: measured {shown}  ->  select {tick}")
    print("\nSaved: results/answers.json and results/log.txt")
    if do_gpu:
        print("Check nothing is left: `nebius ai endpoint list` and `nebius ai job list`")


if __name__ == "__main__":
    asyncio.run(main())
