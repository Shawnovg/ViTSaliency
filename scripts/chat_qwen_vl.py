from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info


SUPPRESSED_MARKERS = (
    "Qwen2_5_VLCausalLMOutputWithPast.__init__'s signature, but not documented",
)


def _print_filtered_output(buffer: io.StringIO) -> None:
    for line in buffer.getvalue().splitlines():
        if any(marker in line for marker in SUPPRESSED_MARKERS):
            continue
        print(line)


def import_transformers_objects():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    _print_filtered_output(buffer)
    return AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig


def call_with_filtered_output(func, *args, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        result = func(*args, **kwargs)

    _print_filtered_output(buffer)
    return result

    
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL-7B-Instruct locally.")
    parser.add_argument(
        "--model",
        default=str(Path("models") / "Qwen2.5-VL-7B-Instruct"),
        help="Local model directory or Hugging Face repo id.",
    )
    parser.add_argument("--image", required=True, help="Path to a local image file.")
    parser.add_argument("--prompt", required=True, help="Question or instruction for the model.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=512 * 28 * 28,
        help="Cap image resolution to reduce VRAM usage on 8 GB GPUs.",
    )
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="Disable 4-bit quantization. This usually needs much more VRAM.",
    )
    return parser.parse_args()


def build_model(model_name_or_path: str, use_4bit: bool):
    _, AutoModelForImageTextToText, BitsAndBytesConfig = import_transformers_objects()
    model_kwargs = {
        "device_map": "auto",
        "dtype": torch.float16,
        "low_cpu_mem_usage": True,
    }

    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    return call_with_filtered_output(
        AutoModelForImageTextToText.from_pretrained,
        model_name_or_path,
        **model_kwargs,
    )


def main() -> None:
    args = parse_args()
    AutoProcessor, _, _ = import_transformers_objects()

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    processor = call_with_filtered_output(
        AutoProcessor.from_pretrained,
        args.model,
        max_pixels=args.max_pixels,
    )
    model = build_model(args.model, use_4bit=not args.full_precision)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    trimmed_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    print(output_text.strip())


if __name__ == "__main__":
    main()
