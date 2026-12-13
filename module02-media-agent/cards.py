"""Q4-Q6. Official fixture bytes and judge instructions. Optional CPU model comparison."""

import time

from pydantic_ai import UsageLimits

from common import digest, model, usage
from course.agent_utils import MODEL_NAME, lesson_model, token_factory_model
from course.lesson04 import CASES, FIXTURES, Card, brief, build_judge, build_media, judge


async def cards(run, q, local=False):
    if q not in (4, 5, 6):
        raise ValueError("Expected 4, 5 or 6")
    vision = model("judge", True) if local else token_factory_model(MODEL_NAME)
    reviewer = build_judge(vision, short=q == 4)
    meta = dict(
        question=q,
        mode="cpu_substitute" if local else "course_token_factory",
        judge=vision.model_name,
        short_brief=q == 4,
    )
    run.log("judge_config", **meta)

    async def recorded(agent, path, **kwargs):
        start = time.monotonic()
        # Q6 shares usage with the agent. Log differences, not cumulative totals.
        u = kwargs.get("usage")
        keys = ("input_tokens", "output_tokens", "requests")
        before = {k: getattr(u, k, 0) for k in keys}
        result = await judge(agent, path, **kwargs)
        stat = {k: v - before[k] for k, v in usage(result).items()}
        run.log(
            "review",
            file=path.name,
            sha256=digest(path.read_bytes()),
            seconds=time.monotonic() - start,
            review=result.output.model_dump(),
            **stat,
        )
        print(path.name, result.output.verdict, flush=True)
        return result

    if q == 6:
        card = Card(max_batches=1)
        media = build_media(vision if local else lesson_model(), reviewer, recorded)
        result = await media.run(
            brief, deps=card, event_stream_handler=run.callback, usage_limits=UsageLimits(request_limit=16)
        )
        return run.save(
            **meta,
            batches=len(card.batches),
            count=len(card.reviews),
            reviews={k: v.model_dump() for k, v in card.reviews.items()},
            clips=card.clips,
            output=result.output,
            usage=usage(result),
        )
    trials = []
    for name, ref in CASES.items():
        for rep in range(1 if q == 4 else 5):
            try:
                r = await recorded(reviewer, FIXTURES / name)
                trials.append(dict(name=name, rep=rep + 1, verdict=r.output.verdict, full_reference=ref))
            except Exception as exc:
                run.log("failure", file=name, rep=rep + 1, error=type(exc).__name__)
                run.save(**meta, count=None, partial=trials)
                raise
    count = sum(t["verdict"] == ("PASS" if q == 4 else t["full_reference"]) for t in trials)
    return run.save(**meta, count=count, denominator=len(trials), trials=trials)
