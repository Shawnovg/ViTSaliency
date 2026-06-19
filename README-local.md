# Local Qwen2.5-VL-7B setup

This workspace is configured to run `Qwen/Qwen2.5-VL-7B-Instruct` on the laptop GPU with a Miniconda-based local Python environment.

## Environment

- Python env: `.venv`
- GPU stack: CUDA PyTorch in the local env
- Default inference mode: 4-bit quantization to fit better on 8 GB VRAM

## 1. Download the model once

```powershell
.\.venv\Scripts\python.exe .\scripts\download_model.py
```

This will place the model under `.\models\Qwen2.5-VL-7B-Instruct`.

## 2. Run the model

```powershell
.\run_qwen_vl.cmd --image .\your_image.jpg --prompt "Describe this image in one paragraph."
```

If you prefer PowerShell, this also works even when script execution is restricted:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_qwen_vl.ps1 --image .\your_image.jpg --prompt "Describe this image in one paragraph."
```

## 3. Minimal entrance code

```python
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
import torch

model_name = r".\models\Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_name, max_pixels=512 * 28 * 28)
model = AutoModelForImageTextToText.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ),
)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": r".\your_image.jpg"},
            {"type": "text", "text": "What is happening in this image?"},
        ],
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=128)

answer = processor.batch_decode(
    [output_ids[0][len(inputs.input_ids[0]):]],
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)[0]
print(answer)
```

## 4. Generate synthetic incomplete-graph test data

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_incomplete_graph_data.py --count 24
```

This creates PNG samples plus labels under `.\synthetic_data\incomplete_graphs`.

- `graph_000.png`, `graph_001.png`, ...
- `metadata.jsonl`

Each metadata row contains:

- the image filename
- the full edge list
- which edges were intentionally broken
- which nodes were intentionally marked missing
- a simple prompt and target summary for evaluation

## Notes

- On this laptop, `Qwen2.5-VL-7B-Instruct` is near the edge of what an 8 GB RTX 4060 can handle. The default 4-bit mode and reduced `max_pixels` are important.
- If you still hit out-of-memory errors, use smaller images or reduce `--max-pixels`.
- First run can take a while because model weights are downloaded and cached.
- This repo intentionally does not include downloaded model weights or the local Python environment.
