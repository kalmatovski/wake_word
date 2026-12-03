"""
Импортирует parquet-датасет хард-негативов от другого разработчика
(hard_negatives_from_aikol.parquet) в наш пайплайн: распаковывает
audio-байты в wav-файлы и пишет metadata.csv в нашем формате, чтобы
make_split.py мог подхватить его как обычный источник.

Все строки там и так label=0 - фильтровать не нужно (отдельно
проверили, что самого слова "Акылай" там нет, только производные:
Акыл, Акылбек, Акылбай и т.д.)

Запуск:
    python import_aikol_dataset.py
"""

import os
import csv
import io

import pandas as pd
import soundfile as sf

INPUT_PARQUET = "data/exports/hard_negatives_from_aikol.parquet"
OUTPUT_DIR = "data/processed/aikol_hard_negatives_16k"
METADATA_CSV = "data/metadata/aikol_hard_negatives_metadata.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_parquet(INPUT_PARQUET)
print(f"Строк во входном parquet: {len(df)}")

file_exists = os.path.exists(METADATA_CSV)
csv_file = open(METADATA_CSV, "w", newline="", encoding="utf-8")  # перезаписываем с нуля - источник неизменный
writer = csv.DictWriter(csv_file, fieldnames=[
    "filename", "label", "duration_ms",
    "wake_word_start_ms", "wake_word_end_ms", "source",
])
writer.writeheader()

written = 0
for i, row in df.iterrows():
    audio_bytes = row["audio"]["bytes"]
    data, sr = sf.read(io.BytesIO(audio_bytes))

    filename = f"aikol_{i:05d}_{row['word']}.wav"
    out_path = os.path.join(OUTPUT_DIR, filename)
    sf.write(out_path, data, sr, subtype="PCM_16")

    writer.writerow({
        "filename": filename,
        "label": int(row["label"]),
        "duration_ms": int(row["duration_ms"]),
        "wake_word_start_ms": "",
        "wake_word_end_ms": "",
        "source": f"aikol::{row['word']}::{row['voice_id']}",
    })
    written += 1

csv_file.close()

print(f"Готово! Записано файлов: {written}")
print(f"Аудио: {OUTPUT_DIR}/")
print(f"Метаданные: {METADATA_CSV}")
