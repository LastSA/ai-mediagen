
import json
import time
from pathlib import Path
import os
import boto3
import torch
from diffusers import QwenImagePipeline
from datetime import datetime, timezone
from botocore.config import Config
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "prompts" / "piping_layouts.json"
OUTPUT_DIR = BASE_DIR / "outputs" / "qwen"

MODEL_ID = "Qwen/Qwen-Image-2512"
BUCKET_NAME = "ai-mediagen-sa-outputs"
STORAGE_ENDPOINT = "https://storage.us-central1.nebius.cloud"


def create_storage_client():
    return boto3.client(
        "s3",
        endpoint_url=STORAGE_ENDPOINT,
        region_name="us-central1",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(
            retries={
                "max_attempts": 5,
                "mode": "standard",
            }
        ),
    )

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    layouts = data["layouts"]

    if len(layouts) != 10:
        raise ValueError("Expected exactly 10 piping layouts.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Connect to Nebius Object Storage
    storage = create_storage_client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    storage_prefix = f"qwen/{run_id}"

    print(f"Experiment run: {run_id}", flush=True)

    print(f"Loading {MODEL_ID}...", flush=True)
    load_start = time.perf_counter()

    pipe = QwenImagePipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    torch.cuda.synchronize()
    model_load_s = time.perf_counter() - load_start

    results = {
        "model": MODEL_ID,
        "model_load_s": model_load_s,
        "images": [],
    }

    for index, layout in enumerate(layouts):
        prompt = f"{data['image_style']}. {layout['prompt']}"
        seed = 42 + index
        generator = torch.Generator(device="cuda").manual_seed(seed)

        print(f"Generating {layout['id']}...", flush=True)

        torch.cuda.synchronize()
        start = time.perf_counter()

        image = pipe(
            prompt=prompt,
            width=1024,
            height=1024,
            num_inference_steps=50,
            true_cfg_scale=4.0,
            generator=generator,
        ).images[0]

        torch.cuda.synchronize()
        generation_s = time.perf_counter() - start

        # Save image locally
        image_path = OUTPUT_DIR / f"{layout['id']}.png"
        image.save(image_path)

        # Update benchmark results
        results["images"].append({
            "id": layout["id"],
            "seed": seed,
            "generation_s": generation_s,
            "prompt": prompt,
        })

        metrics_path = OUTPUT_DIR / "metrics.json"
        metrics_path.write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )

        # Upload image to Nebius Object Storage
        # Upload image
        storage.upload_file(
            str(image_path),
            BUCKET_NAME,
            f"{storage_prefix}/{layout['id']}.png",
        )

        # Upload metrics
        storage.upload_file(
            str(metrics_path),
            BUCKET_NAME,
            f"{storage_prefix}/metrics.json",
        )

        print(
            f"Uploaded {layout['id']} and metrics.",
            flush=True,
        )

    print("All 10 images generated and uploaded.", flush=True)



if __name__ == "__main__":
    main()
