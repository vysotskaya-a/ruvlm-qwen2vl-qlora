"""Метрики: ExactMatch для GQA-ru и accuracy по букве для MMBench-ru."""
from __future__ import annotations

import re
import string

_PUNCT = string.punctuation + "«»—–… "
_TRANS = str.maketrans({c: " " for c in _PUNCT})
_YESNO = {"yes": "да", "no": "нет", "да": "да", "нет": "нет"}


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    text = str(text).lower().strip().translate(_TRANS)
    text = re.sub(r"\s+", " ", text).strip()
    first = text.split(" ")[0] if text else ""
    return _YESNO.get(first, text)


def gqa_exact_match(pred: str, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not g:
        return False
    if p == g:
        return True
    # gold — одно слово; засчитываем, если оно есть среди слов предсказания
    if " " not in g:
        return g in p.split(" ")
    return False


_LATIN_RE = re.compile(r"[A-Da-d]")
# кириллические двойники A/B/C/D — только как отдельный токен (иначе поймаем "Д" в слове)
_CYR_STANDALONE_RE = re.compile(r"(?<![А-Яа-яЁё])[АВСД](?![А-Яа-яЁё])")
_CYR2LAT = {"А": "A", "В": "B", "С": "C", "Д": "D"}


def parse_choice_letter(text: str) -> str | None:
    if not text:
        return None
    m = _LATIN_RE.search(text)
    if m:
        return m.group(0).upper()
    m = _CYR_STANDALONE_RE.search(text)
    if m:
        return _CYR2LAT[m.group(0)]
    return None


def mmbench_correct(pred_text: str, gold_letter: str) -> bool:
    pred = parse_choice_letter(pred_text)
    gold = parse_choice_letter(gold_letter)
    return pred is not None and pred == gold


def accuracy(flags: list[bool]) -> float:
    return 100.0 * sum(1 for f in flags if f) / max(1, len(flags))
