## Homework 2: Media Agent

In this homework, we'll give an agent a GPU. First we'll use a Serverless Endpoint and then a Serverless Job. After that, we'll test a judge and put it in the loop.

We'll use the code from lessons [2.1](../../../../02-multi-agent-media-workflows/01-environment-preparation.md) to [2.4](../../../../02-multi-agent-media-workflows/04-judge-loop.md). You can find all of them in [Module 2](../../../../02-multi-agent-media-workflows/README.md).

> It's possible that your answers won't match exactly. If it's the case, select the closest one.

> [!NOTE]
> Stop or delete every Endpoint and Job when you're done. A forgotten Endpoint bills while it's `RUNNING`.

## Setup

We'll start from the project folder you have after 2.3 and 2.4. It should contain `gen.py`, `agent_utils.py`, `gpu_utils.py` and `job_gen.py`, plus the `judge-fixtures/` folder and your `.env`.

We'll use the notebooks [`03-gpu-tools.ipynb`](../../../../02-multi-agent-media-workflows/code/03-gpu-tools.ipynb) and [`04-judge-loop.ipynb`](../../../../02-multi-agent-media-workflows/code/04-judge-loop.ipynb).

Keep their settings as they are, so don't change the spot H100, Sana, the 832×480 keyframe size and the seed in `gen.py`.

The videos don't show everything the questions use. `MAX_OPTIONS`, the reference verdicts in `CASES` and `Card(max_batches=...)` are only in the notebooks and the lesson pages, so read through the notebooks before you start.

In the 2.3 notebook, replace Emma's idea with this one:

```python
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
```

## Q1. Tool calls with an Endpoint

Let's run the media agent from section 1 of the 2.3 notebook with the new idea. Keep `finally: stop_endpoints()` around the run.

`NamedCallback` prints a `TOOL CALL` line for every tool call.

How many tool calls did the agent make?

- 1
- 3
- 5
- 7

## Q2. Images from a Job

The Job tool takes at most `MAX_OPTIONS = 4` prompts. Let's see what happens when we ask the agent for more.

In section 2 of the 2.3 notebook, change the first line of `job_instructions`:

```python
Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options.
```

Now run the Job agent with the new idea and watch the `TOOL CALL` lines. The tool refuses the first call with a `ModelRetry`, and no Job starts for it.

The Job tool adds every image it makes to the `options` list, so check `len(options)` after the run.

How many images did the Jobs make?

- 0
- 4
- 6
- 10

## Q3. Cost per image with a Job

`generate_keyframe_options` measures how long the Job ran and keeps it in `seconds`. Let's print this value.

A Job bills only while it runs, and the H100 spot price from 1.5 is $2.07 per hour.

Now we can compute the cost of one image:

```python
job_cost = seconds / 3600 * 2.07
cost_per_image = job_cost / len(paths)
```

What did one image from the Q2 Job cost, in USD?

- $0.003
- $0.03
- $0.10
- $0.30

## Q4. Judging with a shorter brief

Go back to the 2.4 notebook. The judge only checks what the brief says.

Remove "readable text or letters" and "logos or brand names" from the "Must not show" line of the brief:

```text
Must not show: people or faces
```

Run the cells from the brief down to the judge again, so `IMAGE_JUDGE` has the new brief.

We want everyone to use the same judge, so set it to the model from 2.2:

```python
image_judge = image_judge_for(token_factory_model(MODEL_NAME))
```

Run the judge once on each of the 3 test images in `CASES`.

How many of the 3 images got `PASS`?

- 0
- 1
- 2
- 3

## Q5. Judge consistency

Put the full "Must not show" line back into the brief, then run the cells from the brief down to the judge again. Set the judge to `MODEL_NAME` like we did in Q4.

Next, we'll run the judge 5 times on each of the 3 test images in `CASES`, which gives us 15 calls in total.

Let's count the verdicts that match the reference verdict in `CASES`:

```python
matches = 0
for name, expected in CASES.items():
    for _ in range(5):
        result = await judge(image_judge, FIXTURES / name)
        matches += result.output.verdict == expected
```

How many of the 15 verdicts match the reference?

- 5
- 9
- 12
- 15

## Q6. Reviews with one batch

For the last question, we'll run the review-and-retry loop from section 4 of the 2.4 notebook.

This time, give the card only one keyframe batch:

```python
card = Card(max_batches=1)
result = await media_agent.run(brief, deps=card, event_stream_handler=NamedCallback(media_agent))
```

With the replay, the first batch has the two images that break the brief. The tools refuse a second batch and refuse a video without a `PASS`.

How many reviews are in `card.reviews` after the run?

- 1
- 2
- 3
- 4

Check `card.clips` too and see if a video was made.

## Cleanup

When you're done, let's check that nothing is running:

```bash
nebius ai endpoint list
nebius ai job list
```

You should see that no Endpoint is `RUNNING` and no Job is unfinished. Delete what's left with the "Clean up" cell from 2.3.

## Learning in Public

After the questions, make the agent work for your own idea from Homework 1. Use your model as the GPU tool and give the judge your own brief.

Write a short post with your assets and something your judge caught or missed. Tag DataTalksClub and Nebius, and submit the post link with your homework. Don't share credentials, Endpoint tokens or bucket keys.

You can find more ideas in the [learning in public guide](https://datatalks.club/docs/courses/zoomcamp-logistics/learning-in-public/).

You can start from this example post for LinkedIn:

```text
Completed Module 2 of Production AI Agents for Generative Media!

I gave an agent its own GPU: it starts a serverless Endpoint, generates an image and stops it,
or runs a Job that makes several images and stops by itself. One image from a Job cost $<X>.

Then a separate judge checks each image against a brief before anything is kept.
On my own idea, the judge <caught / missed>: <one thing>.

My code: <LINK>

@DataTalksClub @Nebius
```

## Submit the results

When you have all the answers, submit them on the course platform:

* Submit your results in the [homework form](https://datatalks.club/courses/production-ai-agents-generative-media/2026/homework/module2)
* Add the link to your code, which is the notebooks with your runs
* It's possible that your answers won't match exactly. If it's the case, select the closest one.
