"""Course-faithful runs of the homework questions, with the course's own agent code.

Q4-Q6 are the official 2.4 notebook cells: GLM-5.3-Flash judge, Emma's fixtures, replayed
generation and video tools (no GPU, no video). Q1-Q2 are the official 2.3 notebook agents
(Leo's idea, course instructions and tool docstrings) with the GPU side simulated: the agent's
real tool calls are observed, but no Endpoint or Job starts, so no image and no Job time exist.

LLM transport: Nebius Token Factory when NEBIUS_API_KEY is set (the course setup). Otherwise
OpenRouter with the same model IDs, pinned to the Nebius provider where OpenRouter offers it.

    python official_runs.py q4|q5|q6|q1|q2 [--repeat N]
"""

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import FunctionToolCallEvent
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from course import lesson04 as L
from course.agent_utils import FALLBACK_NAMES, MODEL_NAME

ROOT = Path(__file__).resolve().parent
OPENROUTER = {  # Token Factory ID -> OpenRouter ID, provider pin (None = OpenRouter default)
    "zai-org/GLM-5.3-Flash": ("z-ai/glm-5.3-flash", "nebius"),
    "MiniMaxAI/MiniMax-M3.1-Flash": ("minimax/minimax-m3.1-flash", None),
    "nvidia/Nemotron-3.5-Super-VL": ("nvidia/nemotron-3.5-super-vl", "nebius"),
}


def token_factory_model(name: str) -> OpenAIChatModel:
    """agent_utils.token_factory_model, or the same model through OpenRouter."""
    if os.getenv("NEBIUS_API_KEY"):
        provider = OpenAIProvider(
            base_url="https://api.tokenfactory.nebius.com/v1/", api_key=os.environ["NEBIUS_API_KEY"]
        )
        return OpenAIChatModel(name, provider=provider)
    or_name, pin = OPENROUTER[name]
    # The session proxy injects the OpenRouter key; locally set OPENROUTER_API_KEY.
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY", "injected-by-proxy"),
        timeout=180,
    )
    settings = {"extra_body": {"provider": {"order": [pin], "allow_fallbacks": False}}} if pin else None
    return OpenAIChatModel(or_name, provider=OpenAIProvider(openai_client=client), settings=settings)


def lesson_model():
    return FallbackModel(*(token_factory_model(n) for n in (MODEL_NAME, *FALLBACK_NAMES)))


def _u(result):
    u = result.usage
    return u


def transport():
    return "nebius-token-factory" if os.getenv("NEBIUS_API_KEY") else "openrouter"


class Log:
    """NamedCallback plus a JSONL record of every tool call."""

    def __init__(self, folder: Path, agent_name: str):
        self.folder, self.agent_name, self.calls = folder, agent_name, []
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, **row):
        row["utc"] = datetime.now(timezone.utc).isoformat()
        with (self.folder / "events.jsonl").open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    async def __call__(self, ctx, events):
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                p = event.part
                self.calls.append(p.tool_name)
                print(f"TOOL CALL ({self.agent_name}): {p.tool_name}({p.args})", flush=True)
                self.write(event="tool_call", tool=p.tool_name, args=p.args)


# ---------------------------------------------------------------- Q4, Q5: the judge alone


async def judge_runs(q: int, folder: Path):
    short = q == 4
    image_judge = L.build_judge(token_factory_model(MODEL_NAME), short=short)
    log = Log(folder, "image_judge")
    log.write(event="config", question=q, judge=MODEL_NAME, transport=transport())
    rows = []
    for name, expected in L.CASES.items():
        for rep in range(1 if short else 5):
            t = time.monotonic()
            result = await L.judge(image_judge, L.FIXTURES / name)
            r = result.output
            row = dict(image=name, rep=rep + 1, verdict=r.verdict, reference=expected,
                       problems=r.problems, fix=r.fix, seconds=round(time.monotonic() - t, 2),
                       input_tokens=_u(result).input_tokens, output_tokens=_u(result).output_tokens)
            rows.append(row)
            log.write(event="review", **row)
            print(name, rep + 1, r.verdict, r.problems, flush=True)
    if short:
        answer = sum(r["verdict"] == "PASS" for r in rows)
        summary = dict(question=4, passes=answer, of=len(rows))
    else:
        answer = sum(r["verdict"] == r["reference"] for r in rows)
        summary = dict(question=5, matches=answer, of=len(rows))
    return summary | dict(judge=MODEL_NAME, transport=transport(), rows=rows)


# ---------------------------------------------------------------- Q6: one keyframe batch


async def q6(folder: Path):
    image_judge = L.build_judge(token_factory_model(MODEL_NAME))
    log = Log(folder, "media_agent")
    reviews_log = []

    async def logged_judge(agent, image, **kw):
        result = await L.judge(agent, image, **kw)
        reviews_log.append(dict(image=image.name, **result.output.model_dump()))
        log.write(event="review", image=image.name, **result.output.model_dump())
        return result

    media_agent = L.build_media(lesson_model(), image_judge, logged_judge)
    card = L.Card(max_batches=1)
    result = await media_agent.run(L.brief, deps=card, event_stream_handler=log)
    print(result.output)
    return dict(question=6, reviews=len(card.reviews), clips=card.clips, batches=len(card.batches),
                tool_calls=log.calls, review_detail={k: v.model_dump() for k, v in card.reviews.items()},
                output=result.output, judge=MODEL_NAME, transport=transport())


# ---------------------------------------------------------------- Q1, Q2: 2.3 agents, GPU simulated

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
MAX_OPTIONS = 4


async def q1(folder: Path):
    from typing import Literal

    running, images, stopped_by_finally = set(), [], []
    log = Log(folder, "media_agent")

    def start_endpoint(model: Literal["sana"]) -> str:
        """
        Start a GPU endpoint for the model and wait until it's ready.
        sana generates images. It takes several minutes. A running endpoint is reused.
        """
        running.add(model)  # SIMULATED: no Nebius Endpoint is created
        return f"The {model} endpoint is ready"

    def stop_endpoint(model: Literal["sana"]) -> str:
        """
        Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
        start_endpoint starts it again.
        """
        if model not in running:
            return f"The {model} endpoint isn't running"
        running.discard(model)
        return f"The {model} endpoint is stopped"

    def generate_image(prompt: str) -> str:
        """
        Generate an image with the sana endpoint, save it and return the path.
        """
        if "sana" not in running:
            raise ModelRetry("The sana endpoint isn't running. Call start_endpoint('sana') first.")
        path = f"out/quickstart/simulated_{len(images)}.png"  # SIMULATED: no pixels
        images.append((path, prompt))
        log.write(event="prompt", prompt=prompt)
        return path

    media_instructions = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()
    agent = Agent(name="media_agent", model=lesson_model(),
                  tools=[start_endpoint, stop_endpoint, generate_image], instructions=media_instructions)
    try:
        result = await agent.run(IDEA, event_stream_handler=log)
    finally:
        stopped_by_finally = sorted(running)  # stop_endpoints(): what the agent left running
        running.clear()
    return dict(question=1, tool_calls=log.calls, count=len(log.calls), images=len(images),
                left_running_for_finally=stopped_by_finally, output=result.output,
                gpu="simulated", transport=transport())


async def q2(folder: Path):
    options, refused = [], []
    log = Log(folder, "job_agent")

    def generate_keyframe_options(prompts: list[str]) -> list[str]:
        """
        Generate one image per prompt with sana, all in one GPU Job, and return their paths.
        Send 2 to 4 different prompts for the same idea.
        The Job starts a GPU, loads the model once, makes the images and stops by itself.
        It takes several minutes.
        """
        if not 1 <= len(prompts) <= MAX_OPTIONS:
            refused.append(len(prompts))
            log.write(event="model_retry", prompts=len(prompts), job_started=False)
            raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
        n = len(options)
        paths = [f"out/jobs/simulated/image-{n + i}.png" for i in range(len(prompts))]  # SIMULATED Job
        options.extend(zip(paths, prompts, strict=True))
        log.write(event="simulated_job", prompts=prompts)
        return paths

    job_instructions = """
You make keyframe options for an animated Christmas card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()
    agent = Agent(name="job_agent", model=lesson_model(), tools=[generate_keyframe_options],
                  output_type=list[str], instructions=job_instructions)
    result = await agent.run(IDEA, event_stream_handler=log)
    return dict(question=2, tool_calls=log.calls, refused_batch_sizes=refused,
                jobs=len(log.calls) - len(refused), images=len(options), output=result.output,
                gpu="simulated", transport=transport())


async def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    p = argparse.ArgumentParser()
    p.add_argument("q", choices=["q1", "q2", "q4", "q5", "q6"])
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    out = []
    for i in range(a.repeat):
        folder = ROOT / "evidence" / "official" / f"{a.q}-run{i + 1}"
        if folder.exists():
            raise SystemExit(f"{folder} exists: keep evidence, pick another run")
        t = time.monotonic()
        fn = {"q1": q1, "q2": q2, "q6": q6}.get(a.q)
        s = await (fn(folder) if fn else judge_runs(int(a.q[1]), folder))
        s["elapsed_s"] = round(time.monotonic() - t, 1)
        (folder / "summary.json").write_text(json.dumps(s, indent=2, default=str))
        print(json.dumps({k: v for k, v in s.items() if k not in ("rows", "review_detail")}, default=str))
        out.append(s)


if __name__ == "__main__":
    asyncio.run(main())
