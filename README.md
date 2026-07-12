# RuVLM — русскоязычная Vision-Language модель на данных VK/deepvk

Дообучение компактной визуально-языковой модели (**VLM**) понимать русский язык
на открытых данных **VK/deepvk** и достижение высоких метрик на бенчмарках
**GQA-ru** и **MMBench-ru**.

> Проект выполнен в рамках практики VK. Базовая модель — `Qwen/Qwen2-VL-2B-Instruct`,
> метод адаптации — **QLoRA** (4-bit), обучающие данные — коллекция
> [deepvk/Vision-Language-Modeling](https://huggingface.co/collections/deepvk/vision-language-modeling-664dd7e4c257cc78e740f6bc).
> Всё воспроизводится на бесплатной **Google Colab T4**.

## Кратко

| | |
|---|---|
| **Цель** | Адаптировать открытую VLM к русскому языку и максимизировать метрики на GQA-ru / MMBench-ru |
| **Базовая модель** | `Qwen/Qwen2-VL-2B-Instruct` (2.2B, мультиязычная) |
| **Метод** | QLoRA (4-bit NF4) — обучаем ~1% параметров |
| **Данные (обучение)** | `deepvk/GQA-ru` (train), опц. `deepvk/LLaVA-Instruct-ru` |
| **Данные (оценка)** | `deepvk/GQA-ru` (testdev), `deepvk/MMBench-ru` (dev) |
| **Железо** | 1× GPU T4 16 ГБ (Colab / Kaggle) |
| **Метрики** | GQA-ru: ExactMatch; MMBench-ru: Accuracy по букве |

Подробности — в [docs/PROJECT.md](docs/PROJECT.md) (цель/задачи/результаты) и
[docs/SOLUTION.md](docs/SOLUTION.md) (полное описание решения).

## Быстрый старт (Google Colab)

Самый простой путь : [notebooks/colab_train_eval.ipynb](notebooks/colab_train_eval.ipynb)
в Colab (Runtime → GPU → T4) и выполнить ячейки сверху вниз: baseline → обучение → оценка → демо.


## Структура проекта

```
.
├── configs/
│   └── qwen2vl_2b_qlora.yaml     # все гиперпараметры обучения
├── src/
│   ├── data.py                   # загрузка/форматирование данных deepvk (автоопределение колонок)
│   ├── prompts.py                # шаблоны промптов (VQA / multiple-choice)
│   ├── metrics.py                # ExactMatch (GQA) + парсинг буквы (MMBench)
│   ├── train.py                  # QLoRA-обучение + коллатор с маскировкой промпта
│   ├── model_utils.py            # загрузка модели (база / база+LoRA), генерация
│   ├── eval_gqa.py               # оценка на GQA-ru
│   ├── eval_mmbench.py           # оценка на MMBench-ru
│   └── infer.py                  # демо-инференс по одной картинке
├── notebooks/
│   └── colab_train_eval.ipynb    # end-to-end пайплайн для Colab
├── scripts/
│   ├── run_all.sh                # baseline → обучение → оценка
│   └── download_coco.sh          # опц. картинки COCO для LLaVA-Instruct-ru
├── docs/
│   ├── PROJECT.md                # цель, задачи, ожидаемые результаты, актуальность
│   ├── SOLUTION.md               # подробное описание решения (методология)
│   └── PRESENTATION.md           # план презентации
└── results/                      # сюда пишутся метрики (json/csv)
```

## Результаты

Оценка на 300 примерах каждого бенчмарка. Обучение: QLoRA, 2000 примеров
GQA-ru train, 1 эпоха, ~29 мин на бесплатной T4.

| Модель | GQA-ru (EM) | MMBench-ru (Acc) |
|---|---|---|
| Qwen2-VL-2B-Instruct (baseline) | 31.67% | 65.33% |
| **RuVLM (QLoRA на deepvk)** | **43.33%** | **68.67%** |
| **Δ** | **+11.66 п.п.** | **+3.34 п.п.** |

Подробный разбор (в т.ч. по категориям MMBench): в [docs/SOLUTION.md](docs/SOLUTION.md#6-результаты).

## 🔗 Использованные открытые данные VK/deepvk

- [deepvk/GQA-ru](https://huggingface.co/datasets/deepvk/GQA-ru) — VQA, перевод GQA на русский, ответ одним словом.
- [deepvk/MMBench-ru](https://huggingface.co/datasets/deepvk/MMBench-ru) — multiple-choice бенчмарк на русском.
- [deepvk/LLaVA-Instruct-ru](https://huggingface.co/datasets/deepvk/LLaVA-Instruct-ru) — инструкции для VLM (опц.).
- Baseline-модели для сравнения: [deepvk/llava-saiga-8b](https://huggingface.co/deepvk/llava-saiga-8b),
  [deepvk/llava-gemma-2b-lora](https://huggingface.co/deepvk/llava-gemma-2b-lora).
