# Module 1 — Generative AI on a GPU

## Project: AI-Generated Industrial Piping Illustrations

This project explores generating black-and-white industrial piping illustrations using text-to-image AI. The prompts describe piping arrangements and components, including elbows, tees, valves, reducers, and flanges.

The goal is to investigate whether a generative image model can represent engineering-related components and layouts, while examining the limitations of visual accuracy and geometric consistency.

## Model and Infrastructure

- **Model:** Qwen/Qwen-Image-2512
- **Modality:** Text-to-image generation
- **Inference library:** Hugging Face Diffusers
- **GPU:** NVIDIA H200 (141 GB)
- **Cloud provider:** Nebius
- **Execution method:** GPU Job (preemptible)
- **Container:** Docker with PyTorch and CUDA
- **Output storage:** Nebius Object Storage

## Workflow

1. Prepare 10 text prompts describing different piping layouts.
2. Package the Python worker and its dependencies into a Docker image.
3. Upload the image to Nebius Container Registry.
4. Run the container as a Nebius GPU Job using an H200 GPU.
5. Download Qwen-Image-2512 from Hugging Face when the Job starts.
6. Generate 10 images sequentially at 1024 × 1024 resolution.
7. Record per-image inference time and upload images and metrics to Object Storage.

## Results

| Metric | Result |
|---|---|
| Images generated | 10 |
| Model loading time | 482.63 seconds |
| Median generation time | 9.98 seconds |
| Average generation time | Approximately 10.03 seconds |
| Generation resolution | 1024 × 1024 |
| Inference steps | 50 |
| Projected generation time for 1,000 images | Approximately 2.77 hours, excluding loading |

The model produced recognizable industrial components, but sometimes struggled to follow exact piping layouts, particularly complex routing and connectivity.

These results demonstrate the difference between visually plausible technical illustrations and geometrically accurate engineering drawings.

## Project Files

- `src/qwen_worker.py` — Image-generation worker and Object Storage uploads
- `prompts/piping_layouts.json` — Ten image-generation prompts
- `outputs/qwen/` — Generated images and benchmark metrics
- `Dockerfile` — GPU container configuration
- `requirements.txt` — Python dependencies
- `evaluation/` — Preliminary evaluation criteria

## Limitations and Future Work

The outputs are exploratory illustrations, not validated engineering drawings. Future work could compare additional image-generation models, improve prompt specification, and integrate structured geometry validation and deterministic rendering.