"""
Конвертирует data/processed/negatives_16k/ (нарезки YouTube-негативов)
в один parquet-файл. Все строки здесь и так label=0 (это YouTube-речь,
не содержащая "Акылай") - фильтровать нечего, в отличие от
tts_api_metadata.csv, где вперемешку были и хард-негативы, и немного
позитивов.

Формат колонок - как в export_tts_parquet.py / HF-датасете:
  audio: {"bytes": <wav-байты>, "path": <имя файла>}
  label: 0
  + duration_ms, source_video для прозрачности

Запуск:
    python export_negatives_parquet.py
"""

import os
import csv

import pandas as pd

METADATA_CSV = "data/metadata/negatives_metadata.csv"
AUDIO_DIR = "data/processed/negatives_16k"
OUTPUT_PARQUET = "data/exports/youtube_negatives.parquet"

os.makedirs("data/exports", exist_ok=True)

rows = []
skipped_missing = 0

with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        audio_path = os.path.join(AUDIO_DIR, row["filename"])
        if not os.path.exists(audio_path):
            skipped_missing += 1
            continue

        with open(audio_path, "rb") as af:
            audio_bytes = af.read()

        rows.append({
            "audio": {"bytes": audio_bytes, "path": row["filename"]},
            "label": int(row["label"]),
            "duration_ms": int(row["duration_ms"]),
            "source_video": row.get("source_video", ""),
        })

print(f"Пропущено (файл не найден): {skipped_missing}")
print(f"Строк в итоговом parquet: {len(rows)}")

df = pd.DataFrame(rows)
df.to_parquet(OUTPUT_PARQUET, index=False)

print(f"\nГотово! Сохранено: {OUTPUT_PARQUET}")
print(f"Размер файла: {os.path.getsize(OUTPUT_PARQUET) / 1024 / 1024:.2f} MB")
print(f"\nПроверка меток (все должны быть 0):")
print(df["label"].value_counts())
