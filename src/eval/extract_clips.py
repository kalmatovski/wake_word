"""
Вырезает короткие аудио-клипы вокруг самых подозрительных сегментов
из fpph_results.csv (топ-N по вероятности), чтобы прослушать их и
убедиться, что модель не поймала настоящее "Акылай" в "негативном"
видео (это бы означало, что источник на самом деле не чисто
негативный и его надо исключить из FPPH-теста).

Требует ffmpeg в PATH.

Запуск:
    python extract_clips.py
"""

import os
import csv
import subprocess

RESULTS_CSV = "data/exports/fpph_results.csv"
RAW_DIR = "data/raw/raw_youtube_audio"
OUT_DIR = "data/exports/fpph_suspicious_clips"
TOP_N = 15
PADDING_SEC = 1.0

os.makedirs(OUT_DIR, exist_ok=True)

with open(RESULTS_CSV, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

rows = rows[:TOP_N]  # уже отсортированы по убыванию вероятности

print(f"Вырезаю {len(rows)} клипов в {OUT_DIR}/...\n")

for i, row in enumerate(rows):
    prob = float(row["probability"])
    fname = row["file"]
    start = max(0.0, float(row["start_sec"]) - PADDING_SEC)
    end = float(row["end_sec"]) + PADDING_SEC
    duration = end - start

    src_path = os.path.join(RAW_DIR, fname)
    out_name = f"{i+1:02d}_p{prob:.3f}_{os.path.splitext(fname)[0]}_{int(start)}s.wav"
    out_path = os.path.join(OUT_DIR, out_name)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(start), "-i", src_path, "-t", str(duration),
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[{i+1}] ОШИБКА на {fname}: {result.stderr[:200]}")
        continue

    print(f"[{i+1}] prob={prob:.3f} | {fname} [{start:.1f}s-{end:.1f}s] -> {out_name}")

print(f"\nГотово! Открой папку {OUT_DIR} и прослушай клипы по очереди.")
print("Если где-то реально слышно 'Акылай' - это видео надо исключить из")
print("FPPH-подсчёта (не чисто-негативный источник), а не считать это FP.")
