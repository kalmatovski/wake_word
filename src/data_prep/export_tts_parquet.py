"""
Конвертирует data/processed/tts_api_16k/ (сгенерированные через API
хард-негативы + немного позитивов "Акылай") в один parquet-файл -
БЕЗ вариантов "Акылай" (оставляем только хард-негативы, label=0).

Формат колонок повторяет структуру HF-датасета
(KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2):
  audio: {"bytes": <wav-байты>, "path": <имя файла>}
  label: 0 (все строки - хард-негативы)
  + немного своих колонок (word, voice_id, duration_ms) для прозрачности

Запуск:
    pip install pandas pyarrow
    python export_tts_parquet.py
"""

import os
import csv

import pandas as pd

METADATA_CSV = "data/metadata/tts_api_metadata.csv"
AUDIO_DIR = "data/processed/tts_api_16k"
OUTPUT_PARQUET = "data/exports/tts_hard_negatives.parquet"

os.makedirs("data/exports", exist_ok=True)

rows = []
skipped_akylai = 0
skipped_missing = 0

with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        word, voice_id = row["source"].split("::")

        if word == "Акылай":
            skipped_akylai += 1
            continue

        audio_path = os.path.join(AUDIO_DIR, row["filename"])
        if not os.path.exists(audio_path):
            skipped_missing += 1
            continue

        with open(audio_path, "rb") as af:
            audio_bytes = af.read()

        rows.append({
            "audio": {"bytes": audio_bytes, "path": row["filename"]},
            "label": int(row["label"]),
            "word": word,
            "voice_id": voice_id,
            "duration_ms": int(row["duration_ms"]),
        })

print(f"Пропущено (слово 'Акылай'): {skipped_akylai}")
print(f"Пропущено (файл не найден): {skipped_missing}")
print(f"Строк в итоговом parquet: {len(rows)}")

df = pd.DataFrame(rows)
df.to_parquet(OUTPUT_PARQUET, index=False)

print(f"\nГотово! Сохранено: {OUTPUT_PARQUET}")
print(f"Размер файла: {os.path.getsize(OUTPUT_PARQUET) / 1024 / 1024:.2f} MB")
print(f"\nПроверка меток (все должны быть 0):")
print(df["label"].value_counts())
