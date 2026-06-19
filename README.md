# ViTSaliency

This project contains a local deployment workflow for `Qwen/Qwen2.5-VL-7B-Instruct` on a laptop GPU, along with synthetic incomplete-graph test data generation for saliency and vision-language study.

## Included

- local runner scripts for Qwen2.5-VL-7B
- model download helper
- synthetic incomplete-graph dataset generator
- sample generated graph images and metadata

## Quick Start

Download the model:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_model.py
```

Run inference on an image:

```powershell
.\run_qwen_vl.cmd --image .\your_image.jpg --prompt "Describe this image in one paragraph."
```

Generate more incomplete-graph samples:

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_incomplete_graph_data.py --count 24
```

## Notes

- The repo does not include downloaded model weights.
- The repo does not include the local Python environment or local caches.
- See `README-local.md` for the fuller setup and usage notes.
