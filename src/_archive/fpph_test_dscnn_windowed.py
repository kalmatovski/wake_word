"""
Проверка гипотезы: DS-CNN даёт много ложных срабатываний на реальном
длинном аудио (fpph_test_dscnn.py) из-за global average pooling,
который получает карты признаков другого размера, чем на тренировке
(там вход всегда был фиксированной длины WINDOW_SAMPLES=16640).

Фикс без переобучения: внутри каждого найденного VAD-сегмента речи
скользим тем же окном 1.04с, на котором модель училась (как раньше
в live_test.py), и берём МАКСИМУМ вероятности по окнам - модель
никогда не видит вход другого размера, чем на тренировке.

Если гипотеза верна - FPPH должен упасть примерно до уровня CRNN.

Запуск:
    python fpph_test_dscnn_windowed.py
"""

import os
import glob
import time

import torch
import torch.nn.functional as F
import soundfile as sf

from train import TaskConfig, LogMelspec, WINDOW_SAMPLES
from train_dscnn import DSCNN

CHECKPOINT = "models/akylai_dscnn.pth"
RAW_DIR = "data/raw/raw_youtube_audio"
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
MIN_SEGMENT_MS = 200
HOP_SAMPLES = WINDOW_SAMPLES // 2  # 50% перекрытие окон внутри сегмента
RESULTS_CSV = "data/exports/fpph_results_dscnn_windowed.csv"

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = DSCNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

print("Загружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False,
)
(get_speech_timestamps, _, read_audio, _, _) = vad_utils


def get_proba(window: torch.Tensor) -> float:
    """window должен быть ровно WINDOW_SAMPLES длиной - как на тренировке."""
    energy = torch.norm(window)
    if energy < 1e-6:
        return 0.0
    alpha = config.target_energy / energy
    tensor_audio = (alpha * window).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    return F.softmax(output, dim=-1).squeeze()[1].item()


def evaluate_segment(audio: torch.Tensor) -> float:
    """Скользим окном WINDOW_SAMPLES по сегменту (любой длины),
    берём максимум вероятности по всем окнам."""
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        pad = WINDOW_SAMPLES - n
        left = pad // 2
        right = pad - left
        padded = F.pad(audio, (left, right))
        return get_proba(padded)

    probs = []
    start = 0
    while start + WINDOW_SAMPLES <= n:
        probs.append(get_proba(audio[start:start + WINDOW_SAMPLES]))
        start += HOP_SAMPLES
    if start - HOP_SAMPLES + WINDOW_SAMPLES < n:
        # последнее окно, прижатое к концу сегмента, чтобы не терять хвост
        probs.append(get_proba(audio[n - WINDOW_SAMPLES:n]))
    return max(probs)


files = sorted(glob.glob(os.path.join(RAW_DIR, "*.wav")))
print(f"Файлов для обработки: {len(files)}\n")

total_duration_sec = 0.0
total_segments = 0
fp_counts = {t: 0 for t in THRESHOLDS}
all_results = []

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
        prob = evaluate_segment(segment_audio)
        total_segments += 1

        start_sec = seg["start"] / 16000
        end_sec = seg["end"] / 16000
        all_results.append((prob, fname, start_sec, end_sec))

        for t in THRESHOLDS:
            if prob >= t:
                fp_counts[t] += 1
                file_fp[t] += 1

    total_duration_sec += file_duration
    print(f"сегментов речи: {len(timestamps)}, FP@0.85={file_fp[0.85]}, FP@0.95={file_fp[0.95]}")

elapsed = time.time() - start_time
total_hours = total_duration_sec / 3600

print(f"\n{'=' * 60}")
print(f"ИТОГО (DS-CNN, windowed) обработано: {total_hours:.2f} часов, {total_segments} сегментов")
print(f"Время обработки: {elapsed/60:.1f} мин")
print(f"\n{'Порог':>8} | {'False Positives':>16} | {'FPPH (FP/час)':>15}")
print("-" * 46)
for t in THRESHOLDS:
    fpph = fp_counts[t] / total_hours if total_hours > 0 else float("nan")
    print(f"{t:>8.2f} | {fp_counts[t]:>16} | {fpph:>15.2f}")

import csv
os.makedirs("data/exports", exist_ok=True)
with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["probability", "file", "start_sec", "end_sec"])
    for row in sorted(all_results, key=lambda x: -x[0]):
        writer.writerow(row)

print(f"\nВсе результаты сохранены в {RESULTS_CSV}")
print("\nСравни с fpph_results_dscnn.csv (без скользящего окна) - если FPPH")
print("тут заметно ниже, гипотеза про global average pooling подтверждена.")
