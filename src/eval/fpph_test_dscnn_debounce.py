"""
Второй заход на фикс DS-CNN под переменную длину входа.

Первая попытка (fpph_test_dscnn_windowed.py: скользящее окно +
максимум по всем окнам) стала только хуже - потому что максимум по
множеству перекрывающихся окон статистически завышает шанс случайного
срабатывания (чем длиннее сегмент речи, тем больше "попыток" зацепиться
за случайный шум - проблема "multiple testing", а не только размера
входа).

Фикс: debounce - требуем, чтобы ДВА ПОДРЯД идущих перекрывающихся окна
(со сдвигом HOP_SAMPLES) дали вероятность выше порога, а не одно.
Логика: если в сегменте реально звучит "Акылай", то соседние
(сдвинутые всего на ~0.5с) окна тоже должны захватывать существенную
часть слова и давать высокую вероятность. Случайный шумовой всплеск
в одном окне с гораздо меньшей вероятностью повторится в соседнем.

Запуск:
    python fpph_test_dscnn_debounce.py
"""

import os
import glob
import time

import torch
import torch.nn.functional as F
import soundfile as sf

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, WINDOW_SAMPLES
from train_dscnn import DSCNN

CHECKPOINT = "models/akylai_dscnn.pth"
RAW_DIR = "data/raw/raw_youtube_audio"
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
MIN_SEGMENT_MS = 200
HOP_SAMPLES = WINDOW_SAMPLES // 2
RESULTS_CSV = "data/exports/fpph_results_dscnn_debounce.csv"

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
    energy = torch.norm(window)
    if energy < 1e-6:
        return 0.0
    alpha = config.target_energy / energy
    tensor_audio = (alpha * window).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    return F.softmax(output, dim=-1).squeeze()[1].item()


def window_probs(audio: torch.Tensor):
    """Возвращает список вероятностей по скользящим окнам внутри сегмента."""
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        pad = WINDOW_SAMPLES - n
        left = pad // 2
        right = pad - left
        padded = F.pad(audio, (left, right))
        return [get_proba(padded)]

    probs = []
    start = 0
    while start + WINDOW_SAMPLES <= n:
        probs.append(get_proba(audio[start:start + WINDOW_SAMPLES]))
        start += HOP_SAMPLES
    if start - HOP_SAMPLES + WINDOW_SAMPLES < n:
        probs.append(get_proba(audio[n - WINDOW_SAMPLES:n]))
    return probs


def debounced_trigger(probs, threshold):
    """True, если есть 2 ПОДРЯД идущих окна выше порога. Для сегментов
    с одним окном (короче WINDOW_SAMPLES) debounce невозможен -
    используем это единственное окно как есть."""
    if len(probs) == 1:
        return probs[0] >= threshold
    for i in range(len(probs) - 1):
        if probs[i] >= threshold and probs[i + 1] >= threshold:
            return True
    return False


files = sorted(glob.glob(os.path.join(RAW_DIR, "*.wav")))
print(f"Файлов для обработки: {len(files)}\n")

total_duration_sec = 0.0
total_segments = 0
fp_counts = {t: 0 for t in THRESHOLDS}
all_results = []  # (max_prob, file, start_sec, end_sec) - для ручной проверки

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
        probs = window_probs(segment_audio)
        total_segments += 1

        start_sec = seg["start"] / 16000
        end_sec = seg["end"] / 16000
        all_results.append((max(probs), fname, start_sec, end_sec))

        for t in THRESHOLDS:
            if debounced_trigger(probs, t):
                fp_counts[t] += 1
                file_fp[t] += 1

    total_duration_sec += file_duration
    print(f"сегментов речи: {len(timestamps)}, FP@0.85={file_fp[0.85]}, FP@0.95={file_fp[0.95]}")

elapsed = time.time() - start_time
total_hours = total_duration_sec / 3600

print(f"\n{'=' * 60}")
print(f"ИТОГО (DS-CNN, debounce) обработано: {total_hours:.2f} часов, {total_segments} сегментов")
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
    writer.writerow(["max_probability", "file", "start_sec", "end_sec"])
    for row in sorted(all_results, key=lambda x: -x[0]):
        writer.writerow(row)

print(f"\nВсе результаты сохранены в {RESULTS_CSV}")
print("\nСравни с прошлыми результатами:")
print("  fpph_test_dscnn.py (целый сегмент разом): 2.67 / 2.13 / 1.36 на 0.85/0.90/0.95")
print("  fpph_test_dscnn_windowed.py (макс по окнам): стало хуже (отменено рано)")
print("  Если debounce ближе к CRNN (1.45/1.02/0.53) - гипотеза подтверждена.")
