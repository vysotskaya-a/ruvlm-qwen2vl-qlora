"""Оценка на GQA-ru (testdev), метрика ExactMatch.

    python -m src.eval_gqa --adapter outputs/qwen2vl-2b-ru-qlora --limit 500
"""
from __future__ import annotations

import argparse
import json
import os

from tqdm import tqdm

from .data import get_gqa_image, load_gqa
from .metrics import accuracy, gqa_exact_match
from .model_utils import generate_answer, load_for_inference
from .prompts import GQA_POSTPROMPT, build_vqa_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--part", default="testdev", choices=["testdev", "train"])
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--out", default="results/gqa_ru.json")
    args = p.parse_args()

    instr, imgs, cols, id2idx = load_gqa(args.part)
    if args.limit and args.limit > 0:
        instr = instr.select(range(min(args.limit, len(instr))))
    if not cols["answer"]:
        raise ValueError("В GQA-сплите нет колонки с ответом.")

    model, processor = load_for_inference(args.base, args.adapter)

    flags, records = [], []
    for ex in tqdm(instr, desc="GQA-ru"):
        image = get_gqa_image(imgs, id2idx, cols, ex[cols["imageId"]])
        question = str(ex[cols["question"]])
        gold = str(ex[cols["answer"]])
        messages = build_vqa_messages(question, answer=None, postprompt=GQA_POSTPROMPT)
        pred = generate_answer(model, processor, image, messages, args.max_new_tokens)
        ok = gqa_exact_match(pred, gold)
        flags.append(ok)
        records.append({"question": question, "gold": gold, "pred": pred, "correct": ok})

    summary = {
        "benchmark": "GQA-ru",
        "metric": "ExactMatch",
        "base_model": args.base,
        "adapter": args.adapter,
        "n": len(flags),
        "exact_match": round(accuracy(flags), 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records[:50]}, f, ensure_ascii=False, indent=2)

    print("\n==== GQA-ru ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
