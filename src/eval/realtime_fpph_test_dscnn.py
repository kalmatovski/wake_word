"""
То же самое, что realtime_fpph_test.py, но для DS-CNN вместо CRNN -
точная копия потоковой логики app.py (окно 16640 семплов = 13 чанков
по 1280, VAD-гейт, шаг 80мс), один-в-один тот же WINDOW_SAMPLES, что
и при обучении DS-CNN (train.py: WINDOW_SAMPLES = 13*1280), так что
сравнение с CRNN честное - отличается только сама модель.

Запуск (из корня проекта):
    python src/eval/realtime_fpph_test_dscnn.py                       # финальная модель, старые 34 видео
    python src/eval/realtime_fpph_test_dscnn.py --raw-dir data/raw/youtube_fpph_new \
        --checkpoint models/akylai_dscnn_final.pth --tag new_final           # новые видео, любая модель
"""

import os
import glob
import time

import torch
import torch.nn.functional as F
import soundfile as sf
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import TaskConfig, LogMelspec
from train_dscnn import DSCNN

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="models/akylai_dscnn_final.pth")
parser.add_argument("--raw-dir", default="data/raw/raw_youtube_audio")
parser.add_argument("--tag", default="", help="суффикс имени CSV с результатами")
args = parser.parse_args()
CHECKPOINT = args.checkpoint
RAW_DIR = args.raw_dir

RATE = 16000
CHUNK = 1280
WW_BUFFER_SIZE = 13          # 13*1280 = 16640 семплов = наше окно
THRESHOLD_VAD = 0.7
THRESHOLD_WW_LIST = [0.80, 0.85, 0.90, 0.95, 0.97, 0.99]
DEBOUNCE_N_LIST = [1, 2, 3]  # 1 = без debounce
HOLD_COUNT = 13
TIME_RESET_VAD = 10
NUM_ITER_RESET_VAD = TIME_RESET_VAD * RATE // CHUNK

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = DSCNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()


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


print("Загружаю Silero VAD...")
vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
vad_model.eval()


def load_raw(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == RATE, f"ожидался {RATE}Hz, получено {sr}"
    return torch.from_numpy(audio).float()


files = sorted(glob.glob(os.path.join(RAW_DIR, "*.wav")))
print(f"Файлов для обработки: {len(files)}\n")

fp_counts = {(t, n): 0 for t in THRESHOLD_WW_LIST for n in DEBOUNCE_N_LIST}
total_duration_sec = 0.0
max_probs = []

t_start = time.time()

for fi, path in enumerate(files):
    audio = load_raw(path)
    n = len(audio)
    dur_sec = n / RATE
    total_duration_sec += dur_sec

    vad_model.reset_states()
    buffer = []
    speech_detected_counter = 0
    num_iter_reset_vad = NUM_ITER_RESET_VAD
    already_triggered = {(t, n): False for t in THRESHOLD_WW_LIST for n in DEBOUNCE_N_LIST}
    consec_above = {t: 0 for t in THRESHOLD_WW_LIST}
    file_fp = {(t, n): 0 for t in THRESHOLD_WW_LIST for n in DEBOUNCE_N_LIST}

    n_chunks = n // CHUNK
    for ci in range(n_chunks):
        chunk = audio[ci * CHUNK:(ci + 1) * CHUNK]
        buffer.append(chunk)
        if len(buffer) > WW_BUFFER_SIZE:
            buffer.pop(0)
        if len(buffer) < WW_BUFFER_SIZE:
            continue

        with torch.no_grad():
            sub_probs = []
            for s in range(0, CHUNK - 512 + 1, 512):
                sub = chunk[s:s + 512]
                sub_probs.append(vad_model(sub.unsqueeze(0), RATE).item())
            vad_prob = max(sub_probs) if sub_probs else 0.0

        if vad_prob > THRESHOLD_VAD or speech_detected_counter > 0:
            num_iter_reset_vad = NUM_ITER_RESET_VAD
            if speech_detected_counter == 0:
                speech_detected_counter = HOLD_COUNT

            waveform = torch.cat(buffer)
            prob_true = get_proba(waveform)
            max_probs.append((prob_true, os.path.basename(path), ci * CHUNK / RATE))

            for t in THRESHOLD_WW_LIST:
                if prob_true >= t:
                    consec_above[t] += 1
                else:
                    consec_above[t] = 0
                for n in DEBOUNCE_N_LIST:
                    if consec_above[t] >= n and not already_triggered[(t, n)]:
                        file_fp[(t, n)] += 1
                        already_triggered[(t, n)] = True
        else:
            already_triggered = {(t, n): False for t in THRESHOLD_WW_LIST for n in DEBOUNCE_N_LIST}
            consec_above = {t: 0 for t in THRESHOLD_WW_LIST}
            if num_iter_reset_vad < 0:
                num_iter_reset_vad = NUM_ITER_RESET_VAD
                vad_model.reset_states()
            else:
                num_iter_reset_vad -= 1

        if speech_detected_counter > 0:
            speech_detected_counter -= 1

    for key in fp_counts:
        fp_counts[key] += file_fp[key]

    print(f"[{fi+1}/{len(files)}] {os.path.basename(path)} ({dur_sec/60:.1f} мин)... "
          + " ".join(f"FP@{t}/db{n}={file_fp[(t,n)]}" for t in THRESHOLD_WW_LIST for n in DEBOUNCE_N_LIST))

elapsed_min = (time.time() - t_start) / 60
total_hours = total_duration_sec / 3600

print("\n" + "=" * 60)
print(f"ИТОГО (потоковый, DS-CNN {CHECKPOINT}, {RAW_DIR}): обработано {total_hours:.2f} часов аудио")
print(f"Время обработки: {elapsed_min:.1f} мин\n")

header = f"{'Порог':>6} | " + " | ".join(f"debounce={n}" for n in DEBOUNCE_N_LIST)
print(header)
print("-" * len(header))
for t in THRESHOLD_WW_LIST:
    vals = [fp_counts[(t, n)] / total_hours for n in DEBOUNCE_N_LIST]
    print(f"{t:>6.2f} | " + " | ".join(f"{v:>11.2f}" for v in vals))

max_probs.sort(key=lambda x: -x[0])
print("\nТоп-10 самых подозрительных моментов:")
for prob, fname, sec in max_probs[:10]:
    print(f"  {prob:.3f} | {fname} [{sec:.1f}s]")

import csv
OUT_CSV = f"data/exports/realtime_fpph_probs_dscnn{('_' + args.tag) if args.tag else ''}.csv"
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["probability", "filename", "second"])
    for prob, fname, sec in max_probs:
        w.writerow([prob, fname, sec])
import json
with open(OUT_CSV.replace(".csv", "_meta.json"), "w", encoding="utf-8") as f:
    json.dump({"total_hours": total_hours, "checkpoint": CHECKPOINT, "raw_dir": RAW_DIR}, f)
print(f"\nВсе вычисленные вероятности сохранены в {OUT_CSV}")
