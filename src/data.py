"""Загрузка и форматирование данных deepvk.

GQA-ru разбит на два конфига (instructions с вопросами и images с картинками) —
склеиваем по imageId. MMBench-ru и LLaVA-Instruct-ru грузятся напрямую.
"""
from __future__ import annotations

import os
from typing import Optional

from datasets import load_dataset
from PIL import Image

_IMAGE_KEYS = ["image", "images", "img"]
_QUESTION_KEYS = ["question", "instruction", "query", "text"]
_ANSWER_KEYS = ["answer", "fullAnswer", "label", "response"]
_IMAGEID_KEYS = ["imageId", "image_id", "imgId", "imageid"]
_IMGKEY_KEYS = ["id", "imageId", "image_id"]


def _find(column_names: list[str], cands: list[str]) -> Optional[str]:
    for c in cands:
        if c in column_names:
            return c
    low = {n.lower(): n for n in column_names}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict) and "bytes" in img and img["bytes"]:
        import io
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
    if isinstance(img, str) and os.path.exists(img):
        return Image.open(img).convert("RGB")
    raise ValueError(f"Не удалось интерпретировать поле image типа {type(img)}")


def load_gqa(part: str = "testdev"):
    """Склеивает конфиги instructions + images. part: "train" или "testdev".

    Возвращает (instructions_ds, images_ds, cols, id2idx).
    """
    repo = "deepvk/GQA-ru"
    instr = load_dataset(repo, f"{part}_balanced_instructions", split=part)
    imgs = load_dataset(repo, f"{part}_balanced_images", split=part)

    cols = {
        "question": _find(instr.column_names, _QUESTION_KEYS),
        "answer": _find(instr.column_names, _ANSWER_KEYS),
        "imageId": _find(instr.column_names, _IMAGEID_KEYS),
        "image": _find(imgs.column_names, _IMAGE_KEYS),
        "img_id": _find(imgs.column_names, _IMGKEY_KEYS),
    }
    missing = [k for k in ("question", "imageId", "image", "img_id") if not cols[k]]
    if missing:
        raise RuntimeError(
            f"GQA-ru: не найдены колонки {missing}. "
            f"instructions={instr.column_names}, images={imgs.column_names}")

    id2idx = {v: i for i, v in enumerate(imgs[cols["img_id"]])}
    print(f"[data] GQA-ru[{part}]: {len(instr)} вопросов, {len(imgs)} картинок, cols={cols}")
    return instr, imgs, cols, id2idx


def get_gqa_image(imgs, id2idx: dict, cols: dict, image_id) -> Image.Image:
    return _to_pil(imgs[id2idx[image_id]][cols["image"]])


def load_mmbench(split: str = "dev"):
    ds = load_dataset("deepvk/MMBench-ru", split=split)
    print(f"[data] MMBench-ru загружен: split={split}, n={len(ds)}, cols={ds.column_names}")
    return ds


def load_llava_instruct(coco_root: str, split: str = "train"):
    """Требует локальные картинки COCO (см. scripts/download_coco.sh)."""
    ds = load_dataset("deepvk/LLaVA-Instruct-ru", split=split)

    def add_path(ex):
        ex["image_path"] = os.path.join(coco_root, ex["image"])
        return ex

    ds = ds.map(add_path).filter(lambda ex: os.path.exists(ex["image_path"]))
    print(f"[data] LLaVA-Instruct-ru: доступно {len(ds)} примеров с картинками COCO")
    return ds


def gqa_to_chat(example: dict, imgs, id2idx: dict, cols: dict, postprompt: str):
    from .prompts import build_vqa_messages
    img = get_gqa_image(imgs, id2idx, cols, example[cols["imageId"]])
    q = str(example[cols["question"]])
    a = str(example[cols["answer"]]) if cols["answer"] else ""
    return {"image": img, "messages": build_vqa_messages(q, a, postprompt)}


def llava_to_chat(example: dict):
    img = _to_pil(example["image_path"])
    messages = []
    first_user = True
    for turn in example["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        text = turn["value"].replace("<image>", "").strip()
        if role == "user" and first_user:
            content = [{"type": "image"}, {"type": "text", "text": text}]
            first_user = False
        else:
            content = [{"type": "text", "text": text}]
        messages.append({"role": role, "content": content})
    return {"image": img, "messages": messages}
