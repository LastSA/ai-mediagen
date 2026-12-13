# Module 2 homework: one script for all six questions

`run_homework.py` runs the course's own notebook code (2.3 and 2.4) with the homework's edits, in
one go. Official settings: Sana, spot H100, 832×480, the course worker image and seed, and the
GLM‑5.3‑Flash judge on Nebius Token Factory. At the end it prints Q1–Q6 and saves them.

| Part | What it starts | Cost (approx.) | Time |
|---|---|---|---|
| Q1 | Sana Endpoint on a spot H100: start → 1 image → stop → delete | ~$0.15 | 5–10 min |
| Q2, Q3 | 1 Sana Job on a spot H100 (4 images). The 6-prompt call is refused first, no Job. | ~$0.12 | 4–10 min |
| Q4–Q6 | No GPU. ~30 LLM calls on Token Factory | a few cents | 2–3 min |

Files: `run_homework.py` (the run), `gen.py`, `agent_utils.py`, `gpu_utils.py`, `job_gen.py`
(the course files, unchanged), `judge-fixtures/` (the course's three test images).

---

## Step by step (Windows PowerShell)

### 1. Open a terminal in this folder
Unzip, then in PowerShell:
```powershell
cd <where you unzipped>\module02-media-agent\official
```

### 2. Python environment (same as Module 1)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install "nebius-serverless>=0.2.1,<0.3" "pydantic-ai-slim[openai]>=2.70,<3" python-dotenv requests pillow
```

### 3. Nebius CLI: are you still logged in?
```powershell
nebius iam whoami
```
- Prints your user or tenant: good, go to step 4.
- Error, or `nebius` not found: install it, then log in again (it opens a browser):
  ```powershell
  # install (if missing), see https://docs.nebius.com/cli/install
  nebius profile create
  ```
  Choose the same project you used in Module 1 (the one with your bucket and registry).

Check the project is the right one:
```powershell
nebius config get parent-id
```

### 4. AWS CLI for the bucket (Module 1 setup)
```powershell
aws s3 ls s3://ai-mediagen-sa-outputs --endpoint-url https://storage.us-central1.nebius.cloud
```
- Lists your Module 1 files: good.
- Access error: run `aws configure` and paste your bucket's access key ID and secret key (the
  Object Storage keys from Module 1). Region: `us-central1`.

### 5. Token Factory key
Go to https://tokenfactory.nebius.com → API keys → create a key (or reuse your lesson 2.2 one).

### 6. Create `.env` in this folder
```powershell
notepad .env
```
Paste, fill in, save:
```
NEBIUS_API_KEY=<your Token Factory key>
BUCKET=ai-mediagen-sa-outputs
S3_ENDPOINT_URL=https://storage.us-central1.nebius.cloud
```
Never commit `.env` (it is in `.gitignore`).

### 7. Check prices (optional)
The homework uses $2.07/h (H100 spot, lesson 1.5) for Q3. Don't change it.

### 8. Run everything
```powershell
python run_homework.py
```
It checks your setup first and lists anything missing. Then it asks once before starting GPUs:
answer `y`. You'll see the `TOOL CALL` lines, Endpoint and Job states, and the judge's verdicts.
At the end:
```
ANSWERS
Q1: ...
Q2: ...
Q3: ...
Q4: ...
Q5: ...
Q6: ...
```
Everything is saved in `results/answers.json` and `results/log.txt`. Images are in `out/`.

### 9. Confirm nothing is still running
The script deletes the Endpoint and cleans up Jobs itself, even if something fails. Check anyway:
```powershell
nebius ai endpoint list
nebius ai job list
```
No Endpoint should be `RUNNING`, no Job unfinished. If one is, delete it:
```powershell
nebius ai endpoint delete --id <ID>
nebius ai job cancel --id <ID>
```

---

## If something goes wrong

| You see | Meaning | Do |
|---|---|---|
| `Fix these first: ...` | Setup is incomplete | Fix the listed item (steps 3–6), run again |
| `NotEnoughResources`, Job/Endpoint `ERROR` | No free spot H100 right now | Wait 10–15 min, run `python run_homework.py --gpu --yes` |
| `The sana endpoint is STOPPED` | Spot GPU taken back | Same: rerun with `--gpu` |
| `Q4..Q6 failed: ... 401` | Token Factory key wrong | Fix `NEBIUS_API_KEY`, run `python run_homework.py --judge` |
| `s3 ... AccessDenied` | Bucket keys or region wrong | Step 4 |

`--gpu` reruns only Q1–Q3, `--judge` only Q4–Q6. Earlier answers in `results/answers.json` are kept.

Expected (from a test run of this code with the GPU side simulated):
Q1 3 · Q2 4 · Q3 ≈ $0.03 · Q4 2 · Q5 15 · Q6 2. Submit what **your** run prints.
