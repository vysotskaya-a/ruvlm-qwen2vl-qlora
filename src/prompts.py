"""Шаблоны промптов для обучения и оценки (формат chat-template Qwen2-VL)."""
from __future__ import annotations

GQA_POSTPROMPT = "Ответь одним словом."

MMBENCH_INSTRUCTION = (
    "Внимательно посмотри на изображение и ответь на вопрос с вариантами ответа.\n"
    "В ответе укажи только одну букву правильного варианта (A, B, C или D)."
)


def build_vqa_messages(question: str, answer: str | None = None,
                       postprompt: str = GQA_POSTPROMPT) -> list[dict]:
    user_text = question.strip()
    if postprompt:
        user_text = f"{user_text}\n{postprompt}"
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": user_text}],
    }]
    if answer is not None:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": answer.strip()}],
        })
    return messages


def build_mmbench_messages(question: str, options: dict[str, str],
                           hint: str | None = None,
                           answer_letter: str | None = None) -> list[dict]:
    lines = []
    if hint and str(hint).strip() and str(hint).strip().lower() != "nan":
        lines.append(f"Контекст: {hint.strip()}")
    lines.append(f"Вопрос: {question.strip()}")
    lines.append("Варианты ответа:")
    for letter in ["A", "B", "C", "D"]:
        val = options.get(letter)
        if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
            lines.append(f"{letter}. {str(val).strip()}")
    lines.append(MMBENCH_INSTRUCTION)
    user_text = "\n".join(lines)

    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": user_text}],
    }]
    if answer_letter is not None:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": answer_letter.strip()}],
        })
    return messages
