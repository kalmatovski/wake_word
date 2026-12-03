"""
Проверка: не убивает ли debounce-правило (2 подряд идущих окна выше
порога) recall на настоящих позитивных ("Акылай") сэмплах?

В отличие от val-оценки в find_threshold_dscnn.py (там каждый клип
насильно приводится к ровно WINDOW_SAMPLES - debounce там фактически
никогда не включается), здесь берём ИСХОДНУЮ длину каждого позитивного
файла как есть - так же, как reальный VAD-сегмент на инференсе.

Считаем recall двумя способами на одних и тех же файлах:
  - "max"      - как в fpph_test_dscnn_windowed.py (максимум по окнам)
  - "debounce" - как в fpph_test_dscnn_debounce.py (2 окна подряд)

Если debounce-recall заметно ниже max-recall - debounce небезопасен
для реальных позитивов, несмотря на то что он хорошо убирает FP.

Запуск:
    python recall_debounce_test_dscnn.py
"""

import pandas as pd
import torch
import torch.nn.functional as F
import soundfile as sf
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, WINDOW_SAMPLES, VAL_MANIFEST
from train_dscnn import DSCNN

CHECKPOINT = "models/akylai_dscnn.pth"
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
HOP_SAMPLES = WINDOW_SAMPLES // 2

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


def load_raw(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return torch.from_numpy(audio).float()


def window_probs(audio: torch.Tensor):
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
    if len(probs) == 1:
        return probs[0] >= threshold
    for i in range(len(probs) - 1):
        if probs[i] >= threshold and probs[i + 1] >= threshold:
            return True
    return False


def max_trigger(probs, threshold):
    return max(probs) >= threshold


df = pd.read_csv(VAL_MANIFEST)
pos_df = df[df["label"] == 1].drop_duplicates(subset=["filepath"])
print(f"Позитивных сэмплов в val (исходная длина, без принудительного кропа): {len(pos_df)}\n")

n_multi_window = 0
all_probs_per_file = []

for i, path in enumerate(pos_df["filepath"]):
    audio = load_raw(path)
    probs = window_probs(audio)
    if len(probs) > 1:
        n_multi_window += 1
    all_probs_per_file.append(probs)
    if (i + 1) % 500 == 0:
        print(f"  обработано {i+1}/{len(pos_df)}...")

print(f"\nСэмплов длиннее одного окна (где debounce реально включается): "
      f"{n_multi_window}/{len(pos_df)} ({100*n_multi_window/len(pos_df):.1f}%)\n")

print(f"{'Порог':>6} | {'Recall (max)':>13} | {'Recall (debounce)':>18} | {'Разница':>8}")
print("-" * 56)

for t in THRESHOLDS:
    max_hits = sum(max_trigger(p, t) for p in all_probs_per_file)
    deb_hits = sum(debounced_trigger(p, t) for p in all_probs_per_file)
    max_recall = max_hits / len(all_probs_per_file)
    deb_recall = deb_hits / len(all_probs_per_file)
    print(f"{t:>6.2f} | {max_recall:>13.4f} | {deb_recall:>18.4f} | {max_recall-deb_recall:>8.4f}")

print("\nЕсли 'Recall (debounce)' заметно ниже 'Recall (max)' - debounce")
print("действительно портит отзывчивость на реальные позитивы, и его")
print("нельзя использовать как бесплатный фикс FPPH.")
