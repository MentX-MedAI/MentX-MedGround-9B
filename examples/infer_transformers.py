#!/usr/bin/env python3
"""Minimal Transformers inference example for MentX-MedGround-9B.

Single-image lesion localization:
    python examples/infer_transformers.py --image chest_ct.png

Dual-frame longitudinal follow-up (pass the prior scan first, then the current scan):
    python examples/infer_transformers.py --image prior.png current.png --prompt-file examples/followup_prompt.txt
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_PROMPT = (
    "请查看这张医学影像，判断图中是否存在可见的病灶；若存在，请定位其位置。\n\n"
    "请只输出一个标准 JSON 对象，唯一字段为 \"lesions\"（数组）。\n"
    "若存在目标病灶，每个元素为 {\"bbox\": [xmin, ymin, xmax, ymax]}；\n"
    "若未见目标病灶，请输出 {\"lesions\": []}。\n"
    "坐标要求：bbox 相对于整张图像归一化到 0–1000 的整数坐标，左上角为原点，横坐标向右增大，纵坐标向下增大，"
    "顺序为 [xmin, ymin, xmax, ymax]，满足 0 <= xmin < xmax <= 1000 且 0 <= ymin < ymax <= 1000。\n"
    "不要在 JSON 对象之外附加任何解释、代码围栏或其他文字。"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MentX-MedGround-9B on 1 image (localization) or 2 images (follow-up).")
    parser.add_argument("--model", default="MentX-MedAI/MentX-MedGround-9B", help="HF model ID or local path")
    parser.add_argument("--image", required=True, nargs="+", help="1 image, or 2 images (prior, current) for follow-up")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", default=None, help="User prompt (defaults to a generic lesion-localization prompt)")
    group.add_argument("--prompt-file", default=None, help="Read the user prompt from a UTF-8 text file")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking mode (higher negative specificity)")
    args = parser.parse_args()

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    else:
        prompt = args.prompt or DEFAULT_PROMPT

    if any(key in prompt for key in ("{prior_mm_per_px}", "{current_mm_per_px}")):
        parser.error("Fill in both pixel spacings in mm/pixel in the follow-up prompt before running.")

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.generation_config.temperature = None  # greedy decoding; silence unused-flag warning

    content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in args.image]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=not args.no_thinking,
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

    text = processor.decode(generated_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    # In thinking mode the chat template pre-fills <think>, so the output is "<observation></think><answer>".
    if "</think>" in text:
        thinking, answer = text.split("</think>", 1)
        print(f"[Visual observation]\n{thinking.strip()}\n")
        print(f"[Answer]\n{answer.strip()}")
    else:
        print(f"[Answer]\n{text}")


if __name__ == "__main__":
    main()
