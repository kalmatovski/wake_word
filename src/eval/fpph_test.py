"""
FPPH-тест (False Positives Per Hour) - честная метрика "как часто
модель будет ложно срабатывать за час реального использования",
в отличие от FAR на коротких нарезанных клипах.

Логика: прогоняем ВСЕ исходные (ещё не нарезанные) YouTube-записи
целиком через VAD (как на реальном устройстве - модель вызывается
только когда есть речь), на каждом найденном речевом сегменте
считаем вероятность wake word. Поскольку в этих видео "Акылай" не
звучит (мы уже проверяли при отборе источников), ЛЮБОЕ срабатывание
выше порога - это false positive.

Запуск:
    python fpph_test.py
"""

import os
import glob
import time

import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, CRNN

CHECKPOINT = "models/akylai_kws_trained.pth"
RAW_DIR = "data/raw/raw_youtube_audio"
THRESHOLDS = [0.80, 0.95]
MIN_SEGMENT_MS = 200
RESULTS_CSV = "data/exports/fpph_results.csv"

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = CRNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

print("Загружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False,
)
(get_speech_timestamps, _, read_audio, _, _) = vad_utils


def get_proba(audio: torch.Tensor) -> float:
    energy = torch.norm(audio)
    if energy < 1e-6:
        return 0.0
    alpha = config.target_energy / energy
    tensor_audio = (alpha * audio).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    return F.softmax(output, dim=-1).squeeze()[1].item()


files = sorted(glob.glob(os.path.join(RAW_DIR, "*.wav")))
print(f"Файлов для обработки: {len(files)}\n")

total_duration_sec = 0.0
total_segments = 0
fp_counts = {t: 0 for t in THRESHOLDS}
all_results = []  # (prob, file, start_sec, end_sec)

start_time = time.time()

for i, path in enumerate(files):
    fname = os.path.basename(path)
    try:
        info = sf.info(path)
        file_duration = info.frames / info.samplerate
    except Exception as e:
        print(f"[{i+1}/{len(files)}] {fname}: не удалось прочитать ({e}), пропускаю")
        continue

    print(f"[{i+1}/{len(files)}] {fname} ({file_duration/60:.1f} мин)...", end=" ", flush=True)

    audio = read_audio(path, sampling_rate=16000)
    timestamps = get_speech_timestamps(audio, vad_model, sampling_rate=16000)

    file_fp = {t: 0 for t in THRESHOLDS}
    for seg in timestamps:
        seg_len_ms = (seg["end"] - seg["start"]) / 16000 * 1000
        if seg_len_ms < MIN_SEGMENT_MS:
            continue
        segment_audio = audio[seg["start"]:seg["end"]]
        prob = get_proba(segment_audio)
        total_segments += 1

        start_sec = seg["start"] / 16000
        end_sec = seg["end"] / 16000
        all_results.append((prob, fname, start_sec, end_sec))

        for t in THRESHOLDS:
            if prob >= t:
                fp_counts[t] += 1
                file_fp[t] += 1

    total_duration_sec += file_duration
    print(f"сегментов речи: {len(timestamps)}, FP@0.80={file_fp[0.80]}, FP@0.95={file_fp[0.95]}")

elapsed = time.time() - start_time
total_hours = total_duration_sec / 3600

print(f"\n{'=' * 60}")
print(f"ИТОГО обработано: {total_hours:.2f} часов аудио, {total_segments} речевых сегментов")
print(f"Время обработки: {elapsed/60:.1f} мин")
print(f"\n{'Порог':>8} | {'False Positives':>16} | {'FPPH (FP/час)':>15}")
print("-" * 46)
for t in THRESHOLDS:
    fpph = fp_counts[t] / total_hours if total_hours > 0 else float("nan")
    print(f"{t:>8.2f} | {fp_counts[t]:>16} | {fpph:>15.2f}")

# Сохраняем все результаты для разбора
import csv
os.makedirs("data/exports", exist_ok=True)
with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["probability", "file", "start_sec", "end_sec"])
    for row in sorted(all_results, key=lambda x: -x[0]):
        writer.writerow(row)

print(f"\nВсе результаты сохранены в {RESULTS_CSV} (отсортированы по вероятности, убывание)")
print("\nТоп-10 самых подозрительных сегментов (для проверки на слух):")
for prob, fname, start_sec, end_sec in sorted(all_results, key=lambda x: -x[0])[:10]:
    print(f"  {prob:.3f} | {fname} [{start_sec:.1f}s - {end_sec:.1f}s]")
