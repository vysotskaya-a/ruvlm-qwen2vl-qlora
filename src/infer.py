"""Демо-инференс: вопрос по картинке (файл или URL).

    python -m src.infer --adapter outputs/qwen2vl-2b-ru-qlora \
        --image cat.jpg --question "Что на фото?"
"""
from __future__ import annotations

import argparse
import io

import requests
from PIL import Image

from .model_utils import generate_answer, load_for_inference
from .prompts import build_vqa_messages


def load_image(src: str) -> Image.Image:
    if src.startswith("http://") or src.startswith("https://"):
        resp = requests.get(src, timeout=30)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    return Image.open(src).convert("RGB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--image", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--postprompt", default="")
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    image = load_image(args.image)
    model, processor = load_for_inference(args.base, args.adapter)
    messages = build_vqa_messages(args.question, answer=None, postprompt=args.postprompt)
    answer = generate_answer(model, processor, image, messages, args.max_new_tokens)

    print(f"\nВопрос:  {args.question}")
    print(f"Ответ:   {answer}")


if __name__ == "__main__":
    main()
