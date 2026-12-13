"""Lesson 2.3 with Leo, Qwen and an optional zero-GPU lifecycle rehearsal."""

from typing import Literal

from pydantic_ai import Agent, ModelRetry, Tool, UsageLimits

from common import usage

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
MAX_OPTIONS = 4


async def leo(run, q, planner, cloud=None):
    if q not in (1, 2):
        raise ValueError("Use Q2 for Q3 as well.")
    active = used = False
    options, sizes = [], []
    run.log("leo", idea=IDEA, model=planner.model_name, gpu=cloud is not None)

    async def start_endpoint(model: Literal["qwen"]) -> str:
        """Start the Qwen image endpoint and wait until ready."""
        nonlocal active, used
        if used and not active:
            raise ModelRetry("Cannot restart a closed endpoint.")
        if not active:
            used = True
            if cloud:
                cloud.start()
            active = True
        return "Qwen is ready"

    async def generate_image(prompt: str) -> str:
        """Generate one image on the running Qwen endpoint and return its path."""
        if not active or options or not prompt.strip():
            raise ModelRetry("Start Qwen first. Only one image with a nonempty prompt is allowed.")
        slot = str(cloud.image(prompt).relative_to(run.folder)) if cloud else "dry-run/option-0.png"
        options.append(slot)
        return slot

    async def stop_endpoint(model: Literal["qwen"]) -> str:
        """Stop the Qwen endpoint after the image is ready."""
        nonlocal active
        if cloud:
            cloud.close()
        active = False
        return "Stopped"

    async def generate_keyframe_options(prompts: list[str]) -> list[str]:
        """Generate one image per prompt in one GPU Job. Send 2 to 4 different prompts."""
        sizes.append(len(prompts))
        if not 1 <= len(prompts) <= MAX_OPTIONS:
            run.log("model_retry", received=len(prompts), jobs_started_by_call=0)
            raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
        if options or not all(p.strip() for p in prompts):
            raise ModelRetry("Only one valid Job is authorized. Return existing options if produced.")
        items = [dict(prompt=p, seed=7 + i) for i, p in enumerate(prompts)]
        if cloud:
            options.extend(str(p.relative_to(run.folder)) for p in cloud.job(items, (832, 480)))
        else:
            options.extend(f"dry-run/option-{i}.png" for i in range(len(items)))
        return options

    if q == 1:
        instructions = (
            "You make the keyframe for an animated card based on the user's idea. "
            "Start the qwen endpoint, generate the image and stop the endpoint "
            "as soon as you have it. Answer with the path of the keyframe."
        )
        tools = [start_endpoint, stop_endpoint, generate_image]
    else:
        instructions = (
            "Write 6 different prompts for the idea and generate them with one call to "
            "generate_keyframe_options. The call runs a GPU Job that takes several "
            "minutes and costs money. Call it only once. Answer with the paths it returned."
        )
        tools = [generate_keyframe_options]
    agent = Agent(
        planner,
        instructions=instructions,
        output_type=str if q == 1 else list[str],
        tools=[Tool(t, sequential=True) for t in tools],
        retries=2,
    )
    try:
        result = await agent.run(
            IDEA, event_stream_handler=run.callback, usage_limits=UsageLimits(request_limit=8)
        )
    finally:
        if q == 1:
            try:
                if cloud:
                    cloud.close()
            finally:
                run.log("finally_stop", agent_left_active=active)
    costs = cloud.costs if cloud else []
    return run.save(
        question=q,
        mode="Qwen H200" if cloud else "simulated GPU tools",
        planner=planner.model_name,
        call_count=len(run.calls),
        batch_sizes=sizes,
        valid_options=len(options),
        generated=len(options) if cloud else 0,
        options=options,
        gpu_metrics=costs,
        q3_per_image_usd=costs[0]["per_image_usd"] if costs and q == 2 else None,
        output=result.output,
        usage=usage(result),
    )
