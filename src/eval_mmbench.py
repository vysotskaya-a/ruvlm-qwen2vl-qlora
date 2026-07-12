"""Оценка на MMBench-ru (dev), accuracy по букве A/B/C/D.

    python -m src.eval_mmbench --adapter outputs/qwen2vl-2b-ru-qlora --limit 500
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from tqdm import tqdm

from .data import _to_pil, load_mmbench
from .metrics import accuracy, mmbench_correct
from .model_utils import generate_answer, load_for_inference
from .prompts import build_mmbench_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--out", default="results/mmbench_ru.json")
    args = p.parse_args()

    ds = load_mmbench(args.split)
    if args.limit and args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    model, processor = load_for_inference(args.base, args.adapter)

    flags, records = [], []
    per_cat = defaultdict(list)
    for ex in tqdm(ds, desc="MMBench-ru"):
        image = _to_pil(ex["image"])
        options = {k: ex.get(k) for k in ["A", "B", "C", "D"]}
        messages = build_mmbench_messages(str(ex["question"]), options, hint=ex.get("hint"))
        pred = generate_answer(model, processor, image, messages, args.max_new_tokens)
        ok = mmbench_correct(pred, str(ex["answer"]))
        flags.append(ok)
        per_cat[ex.get("category", "unknown")].append(ok)
        records.append({"question": str(ex["question"]), "gold": str(ex["answer"]),
                        "pred": pred, "correct": ok, "category": ex.get("category")})

    summary = {
        "benchmark": "MMBench-ru",
        "metric": "Accuracy (ExactMatch по букве)",
        "base_model": args.base,
        "adapter": args.adapter,
        "n": len(flags),
        "accuracy": round(accuracy(flags), 2),
        "by_category": {c: round(accuracy(v), 2) for c, v in sorted(per_cat.items())},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records[:50]}, f, ensure_ascii=False, indent=2)

    print("\n==== MMBench-ru ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
