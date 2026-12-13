# Module 2 · Piping isometric drawings

> **Homework answers:** [HOMEWORK_ANSWERS.md](HOMEWORK_ANSWERS.md): Q1 3 · Q2 4 · Q3 $0.03 · Q4 2 · Q5 15 · Q6 2.
> Course-faithful runs (official notebook code, GLM-5.3-Flash judge): `python official_runs.py q1|q2|q4|q5|q6`,
> evidence in `evidence/official/`. Set `NEBIUS_API_KEY` to use Token Factory; without it the script
> uses OpenRouter (`OPENROUTER_API_KEY`) with the same models pinned to the Nebius provider.

## Run all six questions on Nebius in one go

See [`official/README.md`](official/README.md): `cd official`, fill `.env`, `python run_homework.py`.

## Optional: confirm Q1–Q3 on Nebius by hand in the course notebook

Only needed if you want your own measured Q3. Expected cost: about $0.15 (Endpoint) + $0.12 (Job),
spot H100 at $2.07/h. On your laptop, in the folder where you did lessons 2.1–2.3:

1. `nebius iam whoami` works and `.env` has `NEBIUS_API_KEY` and `BUCKET`.
2. Open the course `03-gpu-tools.ipynb`. Replace the `IDEA` cell with Leo's idea from the homework.
3. Run sections 0 and 1. Count the `TOOL CALL` lines (Q1).
4. In section 2 change the first line of `job_instructions` to "Write 6 different prompts…", add
   `print(seconds)` before `return paths` in `generate_keyframe_options`, run it. `len(options)` is Q2.
5. Q3 = `seconds / 3600 * 2.07 / len(paths)`.
6. Run the **Clean up** cell, then `nebius ai endpoint list` and `nebius ai job list`: nothing RUNNING.


Can a vision judge catch a routing mistake and help a Qwen image agent correct it? Start with [the executed notebook](Module_2.ipynb) for the observations and [the six answers](HOMEWORK_ANSWERS.md) for grading status. **A PASS means visual plausibility only.** A single image cannot certify pipe connectivity, dimensions, valve internals or fitness for fabrication.

## Run on a laptop

Use Python 3.12 in this directory. Windows PowerShell commands are below. On Linux or macOS activate with `source .venv/bin/activate` and use `cp` to copy the example.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py check
python -m unittest discover -s tests -v
Copy-Item .env.example .env
```

Skip the copy if you already have a local .env. The check verifies recorded-image paths and fingerprints and shows credential and CLI presence without printing values. The tests run offline with simulated transports and scripted PydanticAI responses. Install `jupyterlab` to rerun the notebook. Default cells only read evidence and run CPU tests. No weights are required.

## Agent and acceptance rules

1. The planner calls `generate_qwen` with a reinforcement for each original specification. Python preserves the original wording and seed. On retry it also appends the previous correction and rejects repeated prompts.
2. The worker runs Qwen-Image-2512 on a spot H200 using the Module 1 registry image, Diffusers, bfloat16, 50 steps and the original `true_cfg_scale=4.0` parameter. No negative prompt was added. All pending layouts share one model load. The GPU stops before the judge runs.
3. The planner receives the PNGs and calls `review_images`. The independent judge sees only the original specification and pixels in a fresh context. Use `--text-planner` if your planner cannot see images. In that mode inspection is delegated entirely to the judge.
4. Python requires five explicit booleans, a reason and a consistent verdict. Connectivity, fitting count, isometric view, absence of extras and brief adherence must all pass. An unclear check fails. A rejection requires a correction. Malformed output gets at most one schema repair, then the run stops. Within a run the same image and request cannot be rejudged to get a better vote.
5. Only passed bytes are copied to `accepted-ID.png`. Failed layouts alone enter another round, up to two retries. The planner's prose never authorizes acceptance. Inspect every accepted image against the specification.

## Judge first · no GPU

Set `NEBIUS_API_KEY` for Token Factory. Q4–Q6 always use the lesson judge without fallback. Q6 uses the course planner with its two fallbacks. For piping, the two contexts can share a vision model or use different pinned model IDs on the same provider. An alternate HTTPS provider needs its own `LLM_API_KEY`. Confirm access, vision and tool calling before GPU work.

```powershell
python main.py q4 --allow-api
python main.py q5 --allow-api
python main.py q6 --allow-api
python main.py evaluate --allow-api
python main.py replay --allow-api --id P002
```

Q4 and Q5 request 3 and 15 reviews. Validation, provider retries and Q6 may add requests. Q6 can return a recorded clip name if a flawed image passes. **No video tool generates or downloads video.** The piping replay ignores the proposed prompt and has no retries.

For the course's self-labelling requirement, independently inspect at least four originals including plausible and flawed designs. Copy `recorded/references.json` to `my-labels.json`, retain the hashes, edit verdicts and notes and remove unlabelled IDs. Run `python main.py evaluate --allow-api --labels my-labels.json`. References are withheld from the model. The included labels were drafted by the assistant, before scoring, and have not been endorsed by the student.

### Optional local substitute

Use [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) with the two [Qwen3-VL-4B-Instruct GGUF files](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF). In their directory start the server, then replace `--allow-api` with `--local`. Stop the server with Ctrl+C afterwards. Local mode bypasses Token Factory. With no GPU budget, Q1 and Q2 return virtual filenames only.

```text
llama-server -m Qwen3VL-4B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf --alias Qwen3-VL-4B-Instruct-Q4_K_M --host 127.0.0.1 --port 8081 -np 1 -t 7 -tb 8 -ngl 0 --jinja -c 12288 --temp 0.4 --no-webui
```

Sampling can change results. Qwen3-VL handles language and vision. The only image generator in this code is Qwen-Image-2512.

## Paid Qwen runs

Use the active Nebius CLI profile in the Module 1 project, the same accessible registry tag or digest, and the same region and bucket. Fill `QWEN_IMAGE`, `BUCKET`, `H200_USD_PER_HOUR` and the region settings in .env. The original worker used us-central1. Configure the AWS CLI for bucket reads. GPU writes use a Nebius bucket mount, so no local storage keys or judge credentials enter the GPU container. The local SDK injects `worker.py` and a per-Job JSON request. The container must still have `/app/src/qwen_worker.py`, CUDA and access to Hugging Face. No rebuild is required by design. Cloud execution is unverified.

Check [current spot prices](https://nebius.com/spot-prices), project credits, region, private image permissions and H200 availability first. Then run `python main.py check` for the GPU planning amounts. **Each command is a separate authorization.** The dollar amounts below are example approval limits, never measured charges. Start with only the command you need.

```powershell
# Five piping layouts, at most three Jobs, including retries
python main.py five --allow-api --gpu-budget 3.00
# Alternative single-layout smoke test with no retries
python main.py draw --allow-api --gpu-budget 1.00 --retries 0 --id P004
# Alternative free-form request
python main.py draw --allow-api --gpu-budget 3.00 --request "One straight run with one central tee and one vertical branch. No labels."
# Leo. Q1 alone uses a managed, token-authenticated Endpoint.
python main.py q1 --allow-api --gpu-budget 1.00
python main.py q2 --allow-api --gpu-budget 1.00
```

The GPU planning check reserves 20 minutes per start at the supplied hourly rate. Jobs have a server deadline and no automatic restart on failure or preemption. Q1 has a client-side time check only. Keep the terminal alive and monitor the Endpoint. The estimate cannot cap the invoice, cover changing prices or guarantee deletion during a network outage. Credits, token costs, storage and transfer are excluded.

## Evidence, cost and cleanup

Each run writes to a unique ignored `runs/` folder. Read `events.jsonl` for tool calls, prompts, decisions, token usage and timings. Read `history.json` for candidate paths, corrections and hashes, and `summary.json` for the outcome. Requests and prompts are logged. Use nonconfidential specifications. Do not publish raw cloud IDs, endpoint URLs or credentials. On an interrupted run inspect the event log for partial work and charges.

The five layouts cover an elbow, tee, valve, reducer and flange (P001, P004–P007). Compare first-pass and final passes divided by five. Candidate pass rate uses all generations. Cost per accepted asset sums the GPU estimates of all rounds and divides by accepted layouts. A zero denominator or replay gives null. Job estimates use creation-to-completion wall time, which can include provisioning and polling. Inference and model loading are separate in worker metrics. Fixed seeds help isolate feedback effects. A higher cumulative pass count alone cannot establish improved geometry. Check accepted drawings independently.

The program requests and verifies deletion by exact ID, including in failure paths. After any interruption, check the unique m02 name logged before creation. Cancel or delete only resources you created. The existing bucket and objects under `module02/` remain for recovery.

```powershell
nebius ai endpoint list
nebius ai job list
# Only if the matching resource still exists, replace the placeholders
nebius ai endpoint delete --id ENDPOINT_ID
nebius ai job cancel --id UNFINISHED_JOB_ID
nebius ai job delete --id FINISHED_JOB_ID
```

## GitHub and submission

From the parent of a fresh checkout, with the ZIP in the current folder, use PowerShell. If the repository already exists, omit the clone. Inspect the staged files before committing.

```powershell
git clone https://github.com/LastSA/ai-mediagen.git
Expand-Archive .\module02-media-agent.zip -DestinationPath .\ai-mediagen
cd ai-mediagen
git switch -c module02-piping-agent
git add -- module02-media-agent
git diff --cached --stat
git commit -m "Add Module 2 Qwen piping agent and judge experiments" -- module02-media-agent
git push -u origin module02-piping-agent
```

Save verified runs in the notebook before pushing. Submit the six selections, the [notebook URL after pushing](https://github.com/LastSA/ai-mediagen/blob/module02-piping-agent/module02-media-agent/Module_2.ipynb) and the link to your public post tagging DataTalksClub and Nebius in the [homework form](https://datatalks.club/courses/production-ai-agents-generative-media/2026/homework/module2). A post draft is included with the answers.

## Sources

[DataTalksClub Module 2](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/tree/main/02-multi-agent-media-workflows), lessons 2.1–2.4 and notebooks 03 and 04. Selected 2.4 cells are in `course/lesson04.py`, with judge and media construction wrapped in functions. The callback captures the same function-call events as NamedCallback. The three course images and agent utilities are included under [the course license](course/LICENSE). Source fingerprints are in `course/source_hashes.json`. The recorded PNGs and metrics are byte-identical copies from Module 1. No Module 1 file was edited.
