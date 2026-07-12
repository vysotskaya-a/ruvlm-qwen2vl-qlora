#!/usr/bin/env bash
# End-to-end: baseline -> обучение -> оценка дообученной модели.
# Требует CUDA GPU (T4+). Запускать из корня репозитория.
set -euo pipefail

BASE="Qwen/Qwen2-VL-2B-Instruct"
ADAPTER="outputs/qwen2vl-2b-ru-qlora"
LIMIT="${1:-500}"   # число примеров для оценки (по умолчанию 500)

echo "=== [1/4] Baseline: GQA-ru + MMBench-ru (без дообучения) ==="
python -m src.eval_gqa     --base "$BASE" --limit "$LIMIT" --out results/gqa_baseline.json
python -m src.eval_mmbench --base "$BASE" --limit "$LIMIT" --out results/mmbench_baseline.json

echo "=== [2/4] Обучение QLoRA ==="
python -m src.train --config configs/qwen2vl_2b_qlora.yaml

echo "=== [3/4] Оценка дообученной модели ==="
python -m src.eval_gqa     --base "$BASE" --adapter "$ADAPTER" --limit "$LIMIT" --out results/gqa_finetuned.json
python -m src.eval_mmbench --base "$BASE" --adapter "$ADAPTER" --limit "$LIMIT" --out results/mmbench_finetuned.json

echo "=== [4/4] Готово. Результаты в results/*.json ==="
