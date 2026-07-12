"""QLoRA-дообучение Qwen2-VL-2B-Instruct на данных deepvk (GQA-ru).

    python -m src.train --config configs/qwen2vl_2b_qlora.yaml
"""
from __future__ import annotations

import argparse
import os
from functools import partial

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from .data import gqa_to_chat, llava_to_chat, load_gqa, load_llava_instruct


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_dtype():
    # bf16 быстрый только на Ampere+ (CC>=8.0); на T4 он эмулируется -> fp16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    return torch.float16


class VLMCollator:
    """Батч для Qwen2-VL с маскировкой промпта в labels (учим только ответ)."""

    def __init__(self, processor, max_seq_length: int = 1024):
        self.processor = processor
        self.tok = processor.tokenizer
        self.max_seq_length = max_seq_length
        self.pad_id = self.tok.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tok.eos_token_id
            self.tok.pad_token_id = self.pad_id

    def _encode_one(self, image, messages):
        full_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)
        prompt_text = self.processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)

        enc_full = self.processor(text=[full_text], images=[image], return_tensors="pt")
        enc_prompt = self.processor(text=[prompt_text], images=[image], return_tensors="pt")
        prompt_len = enc_prompt["input_ids"].shape[1]

        input_ids = enc_full["input_ids"][0]
        labels = input_ids.clone()
        labels[:prompt_len] = -100

        mm = enc_full["mm_token_type_ids"][0] if "mm_token_type_ids" in enc_full else None

        if input_ids.shape[0] > self.max_seq_length:
            input_ids = input_ids[: self.max_seq_length]
            labels = labels[: self.max_seq_length]
            if mm is not None:
                mm = mm[: self.max_seq_length]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "mm_token_type_ids": mm,
            "pixel_values": enc_full["pixel_values"],
            "image_grid_thw": enc_full["image_grid_thw"],
        }

    def __call__(self, examples):
        encoded = [self._encode_one(ex["image"], ex["messages"]) for ex in examples]
        has_mm = encoded[0]["mm_token_type_ids"] is not None

        max_len = max(e["input_ids"].shape[0] for e in encoded)
        input_ids, labels, attn, mm_types = [], [], [], []
        for e in encoded:
            ids, lbl, mm = e["input_ids"], e["labels"], e["mm_token_type_ids"]
            pad = max_len - ids.shape[0]
            if pad > 0:
                ids = torch.cat([ids, torch.full((pad,), self.pad_id, dtype=ids.dtype)])
                lbl = torch.cat([lbl, torch.full((pad,), -100, dtype=lbl.dtype)])
                if has_mm:
                    mm = torch.cat([mm, torch.zeros((pad,), dtype=mm.dtype)])
            input_ids.append(ids)
            labels.append(lbl)
            attn.append((ids != self.pad_id).long())
            if has_mm:
                mm_types.append(mm)

        batch = {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attn),
            "pixel_values": torch.cat([e["pixel_values"] for e in encoded], dim=0),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encoded], dim=0),
        }
        if has_mm:
            batch["mm_token_type_ids"] = torch.stack(mm_types)
        return batch


class LazyChatDataset(torch.utils.data.Dataset):
    """Ленивый датасет: картинка декодируется в __getitem__, не держим всё в RAM."""

    def __init__(self):
        self._sources = []
        self._index = []

    def add_source(self, hf_dataset, converter):
        sid = len(self._sources)
        self._sources.append((hf_dataset, converter))
        self._index.extend((sid, i) for i in range(len(hf_dataset)))

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        sid, local = self._index[i]
        ds, converter = self._sources[sid]
        return converter(ds[local])


def build_train_dataset(cfg: dict):
    dataset = LazyChatDataset()

    instr, imgs, cols, id2idx = load_gqa(cfg.get("train_part", "train"))
    n = cfg.get("max_train_samples", -1)
    if n and n > 0:
        instr = instr.select(range(min(n, len(instr))))
    post = cfg.get("answer_postprompt", "Ответь одним словом.")
    dataset.add_source(
        instr, partial(gqa_to_chat, imgs=imgs, id2idx=id2idx, cols=cols, postprompt=post))
    print(f"[train] GQA-ru: {len(instr)} примеров")

    if cfg.get("use_llava_instruct"):
        lds = load_llava_instruct(cfg.get("coco_root", "data"))
        m = cfg.get("max_llava_samples", 10000)
        lds = lds.select(range(min(m, len(lds))))
        dataset.add_source(lds, llava_to_chat)
        print(f"[train] LLaVA-Instruct-ru: {len(lds)} примеров")

    print(f"[train] Итого обучающих примеров: {len(dataset)}")
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    torch.manual_seed(cfg.get("seed", 42))
    compute_dtype = pick_dtype()
    print(f"[train] compute_dtype = {compute_dtype}")

    processor = AutoProcessor.from_pretrained(
        cfg["base_model"],
        min_pixels=cfg.get("image_min_pixels", 3136),
        max_pixels=cfg.get("image_max_pixels", 262144),
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg.get("gradient_checkpointing", True))

    lora = LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg["lora_target_modules"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = build_train_dataset(cfg)
    collator = VLMCollator(processor, max_seq_length=cfg.get("max_seq_length", 1024))

    targs = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(cfg.get("learning_rate", 1e-4)),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        weight_decay=cfg.get("weight_decay", 0.0),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        max_grad_norm=cfg.get("max_grad_norm", 0.3),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=cfg.get("optim", "paged_adamw_8bit"),
        fp16=(compute_dtype == torch.float16),
        bf16=(compute_dtype == torch.bfloat16),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=cfg.get("seed", 42),
    )

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, data_collator=collator)
    trainer.train()

    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    print(f"[train] Готово. LoRA-адаптер сохранён в {out}")


if __name__ == "__main__":
    main()
