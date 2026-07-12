# Результаты

Сюда скрипты оценки пишут метрики. После прогона здесь появятся:

- `gqa_baseline.json` / `gqa_finetuned.json` — ExactMatch на GQA-ru (+ примеры ответов).
- `mmbench_baseline.json` / `mmbench_finetuned.json` — Accuracy на MMBench-ru (+ разбивка по категориям).
- `comparison.csv` — итоговая таблица baseline vs дообученная модель.

Числа из `comparison.csv` переносятся в таблицу [docs/SOLUTION.md](../docs/SOLUTION.md#результаты).
