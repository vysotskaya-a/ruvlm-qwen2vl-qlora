"""Загрузка модели для инференса/оценки (база или база + LoRA-адаптер)."""
from __future__ import annotations

from typing import Optional

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration


def pick_dtype():
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    return torch.float16


def load_for_inference(base_model: str, adapter_path: Optional[str] = None,
                       load_in_4bit: bool = True,
                       min_pixels: int = 3136, max_pixels: int = 262144):
    """Возвращает (model, processor). adapter_path=None -> baseline."""
    dtype = pick_dtype()
    quant = None
    if load_in_4bit and torch.cuda.is_available():
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model, quantization_config=quant, torch_dtype=dtype, device_map="auto")

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"[model] Загружен LoRA-адаптер: {adapter_path}")

    model.eval()
    processor = AutoProcessor.from_pretrained(
        base_model, min_pixels=min_pixels, max_pixels=max_pixels)
    return model, processor


@torch.no_grad()
def generate_answer(model, processor, image, messages, max_new_tokens: int = 16) -> str:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = gen[:, inputs["input_ids"].shape[1]:]
    out = processor.batch_decode(trimmed, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)[0]
    return out.strip()
