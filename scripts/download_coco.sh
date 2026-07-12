#!/usr/bin/env bash
# Опционально: скачать картинки COCO train2017 для deepvk/LLaVA-Instruct-ru.
# ~19 ГБ. Нужно только если use_llava_instruct: true в конфиге.
set -euo pipefail

DEST="${1:-data}"
mkdir -p "$DEST/coco"
cd "$DEST/coco"

echo "Скачиваю COCO train2017 (~19 ГБ)..."
wget -c http://images.cocodataset.org/zips/train2017.zip
echo "Распаковываю..."
unzip -q -n train2017.zip
rm -f train2017.zip

echo "Готово. Картинки в $DEST/coco/train2017/"
echo "В configs/*.yaml укажи: use_llava_instruct: true и coco_root: $DEST"
