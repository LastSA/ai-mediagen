
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from diffusers import SanaPipeline


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "prompts" / "piping_layouts.json"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_ID = "Efficient-Large-Model/Sana_1600M_512px_diffusers"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open(encoding="utf-8") as file:
        data = json.load(file)

    layouts = data["layouts"]

    if len(layouts) != 10:
        raise ValueError(f"Expected 10 layouts, found {len(layouts)}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Run this worker on a GPU.")

    print(f"Loading model: {MODEL_ID}", flush=True)

    load_start = time.perf_counter()

    pipe = SanaPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    torch.cuda.synchronize()
    model_load_s = time.perf_counter() - load_start

    print(f"Model loaded in {model_load_s:.2f} seconds", flush=True)

    metrics = {
        "model": MODEL_ID,
        "started_at": utc_now(),
        "model_load_s": round(model_load_s, 3),
        "assets": [],
    }

    try:
        for index, layout in enumerate(layouts):
            asset_id = layout["id"]
            prompt = f"{data['image_style']}. {layout['prompt']}"
            seed = 42 + index

            print(f"Generating {asset_id}...", flush=True)

            generator = torch.Generator(device="cuda").manual_seed(seed)

            torch.cuda.synchronize()
            start = time.perf_counter()

            image = pipe(
                prompt=prompt,
                height=512,
                width=512,
                num_inference_steps=20,
                guidance_scale=4.5,
                generator=generator,
            ).images[0]

            torch.cuda.synchronize()
            generation_s = time.perf_counter() - start

            image.save(OUTPUT_DIR / f"{asset_id}.png")

            metadata = {
                "id": asset_id,
                "name": layout["name"],
                "components": layout["components"],
                "nominal_diameter_mm": layout["nominal_diameter_mm"],
                "prompt": prompt,
                "seed": seed,
                "image_file": f"{asset_id}.png",
                "note": "Concept image only; geometry and dimensions are not verified.",
            }

            with (OUTPUT_DIR / f"{asset_id}.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(metadata, file, indent=2)

            metrics["assets"].append({
                "id": asset_id,
                "generation_s": round(generation_s, 3),
                "seed": seed,
            })

            print(
                f"{asset_id} completed in {generation_s:.2f} seconds",
                flush=True,
            )

    finally:
        metrics["finished_at"] = utc_now()

        with (OUTPUT_DIR / "metrics.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metrics, file, indent=2)

    print("Generation run completed.", flush=True)


if __name__ == "__main__":
    main()
