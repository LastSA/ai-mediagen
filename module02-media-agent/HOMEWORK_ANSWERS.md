# Module 2 · Homework answers

| Q | Answer | How it was obtained | Status |
|---|---|---|---|
| Q1 · Endpoint tool calls | **3** | Official 2.3 agent (Leo idea, course instructions and tool docstrings, `lesson_model()` = GLM-5.3-Flash + 2 fallbacks). 3 runs: `start_endpoint → generate_image → stop_endpoint` every time. | Agent behavior observed with a real LLM. GPU simulated (no Endpoint started). |
| Q2 · Images from a Job | **4** | Official 2.3 Job agent with "Write 6 different prompts…". 3 runs: call 1 had 6 prompts → `ModelRetry`, no Job; call 2 had 4 prompts → 1 Job, `len(options) == 4`. | Agent behavior observed with a real LLM. Job simulated. |
| Q3 · Cost per image | **$0.03** | Not measured: no Nebius Job ran here. The course's own run: Job 210 s for 4 images → 210/3600 × 2.07 / 4 = **$0.0302**. $0.03 stays the closest option for any Job time below ~450 s. | Expected value. Confirm with a live run (walkthrough in README) if you want your own number. |
| Q4 · Short brief | **2** | Official 2.4 judge, `MODEL_NAME` = GLM-5.3-Flash, short "Must not show" line. PASS: `02-first-image.png`, `h100_k01_illustration.png` (signature no longer forbidden). RETRY: `2b_gift_under_stars.webp` (child's face). | Live, real judge calls. |
| Q5 · Judge consistency | **15** | Same judge, full brief, 5 × 3 = 15 calls. All 15 match the reference; it found the signature in the corner all 5 times. | Live, real judge calls. |
| Q6 · Reviews with one batch | **2** | Official 2.4 loop, `Card(max_batches=1)`. 3 runs: both images of batch 1 got RETRY, the second batch was refused, `card.clips` is `None` (no video). | Live, real agent and judge calls. Generation and video are replays (as in the course). |

**Submit: Q1 = 3, Q2 = 4, Q3 = $0.03, Q4 = 2, Q5 = 15, Q6 = 2.**

## Evidence

All raw records are in [`evidence/official/`](evidence/official/): `events.jsonl` has every tool call
and every judge verdict with its problems, fix, time and tokens; `summary.json` has the count.
Reproduce with `python official_runs.py q1|q2|q4|q5|q6`.

| Run | Calls | Wall time |
|---|---|---|
| Q4 | 3 judge calls | 10 s |
| Q5 | 15 judge calls | 56 s |
| Q6 ×3 | 4 tool calls each (`generate_keyframe_options`, 2× `review_image`, refused 2nd batch) | 16–23 s |
| Q1 ×3 | 3 tool calls each | 5–6 s |
| Q2 ×3 | 2 tool calls each (6 refused, then 4) | 13–17 s |

LLM spend for all of this was a few cents at most (GLM-5.3-Flash is $0.074 per million input
tokens on OpenRouter).

## Differences from the prescribed setup (honest caveats)

1. **LLM transport.** The course calls Nebius Token Factory. No Token Factory key was available
   in this environment, so the same model IDs were called through OpenRouter, **pinned to the
   Nebius provider** for GLM-5.3-Flash (the judge) and Nemotron-3.5-Super-VL. MiniMax-M3.1-Flash has
   no Nebius route there; it was only a fallback and was never needed. Set `NEBIUS_API_KEY` and the
   same script uses Token Factory.
2. **Q1–Q2: no GPU started.** The tools are the course's tools with the GPU lines replaced by a
   simulation. The answers count the agent's tool calls and the options list, which do not depend
   on what the GPU draws. Sana and the spot H100 were not changed; they simply did not run.
3. **Q3 is not a measurement** from your account. It uses the course's published Job time.
4. **Q4–Q6 match the course exactly** (same notebook code, fixtures, brief and judge model). The
   only difference is item 1.
5. **Earlier local results** (`evidence/q4`, `evidence/q5`: Qwen3-VL-4B on CPU, 2/3 and 10/15)
   came from a substitute judge and are **not** the answers. They are kept as a comparison: the
   small model missed the signature every time; GLM-5.3-Flash caught it every time.

## Learning in public (draft)

```text
Completed Module 2 of Production AI Agents for Generative Media!

I gave an agent its own GPU tools: start an Endpoint, generate, stop it, or one Job that makes
several images and stops by itself. One image from a Job costs about $0.03.

Then a separate judge checks each image against a brief before anything becomes a video.
On my own project (industrial piping isometrics from Qwen-Image-2512), the judge caught a
closed ring where I asked for an open U-bend, but missed a loop where I asked for a Z-offset.

My code: <LINK>

@DataTalksClub @Nebius
```
