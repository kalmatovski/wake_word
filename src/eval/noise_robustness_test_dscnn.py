"""
Тест устойчивости к шуму для DS-CNN + debounce (финальная модель),
по методологии, похожей на то, что прислал другой разработчик:
подмешиваем шум на контролируемых уровнях SNR (10, 5, 0 дБ) и
усредняем результат по ним - в отличие от FPPH (реальный, но
неконтролируемый по громкости шум), здесь можно явно откалибровать,
насколько громкий шум модель ещё выдерживает.

Источник шума - уже собранные YouTube-негативы (тот же пул, что и в
аугментации при обучении) - реальный фоновый шум/речь, не синтетика.

Считаем recall (на позитивах) и FAR (на негативах) в исходной длине
(не обрезая клипы под окно) через debounce-логику:
  - "чисто" (без шума) - для сравнения
  - на каждом из SNR 10/5/0 дБ
  - усреднённо по трём SNR ("в шуме", как в таблице коллеги)

Запуск:
    python noise_robustness_test_dscnn.py
"""

import random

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
SNR_LEVELS_DB = [10, 5, 0]
RANDOM_SEED = 42

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = DSCNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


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


def mix_at_snr(clean: torch.Tensor, noise_paths: list, snr_db: float) -> torch.Tensor:
    """Подмешивает случайный кусок шума к clean на заданном SNR (дБ)."""
    noise_path = random.choice(noise_paths)
    noise = load_raw(noise_path)
    n = len(clean)
    if len(noise) >= n:
        start = random.randint(0, len(noise) - n)
        noise = noise[start:start + n]
    else:
        pad = n - len(noise)
        left = random.randint(0, pad)
        noise = F.pad(noise, (left, pad - left))

    signal_power = torch.mean(clean ** 2) + 1e-10
    noise_power = torch.mean(noise ** 2) + 1e-10
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    noise = noise * torch.sqrt(target_noise_power / noise_power)
    return clean + noise


df = pd.read_csv(VAL_MANIFEST)
pos_df = df[df["label"] == 1].drop_duplicates(subset=["filepath"])
neg_df = df[df["label"] == 0].drop_duplicates(subset=["filepath"])
noise_paths = neg_df["filepath"].tolist()  # пул для подмешивания шума

print(f"Позитивов: {len(pos_df)}, негативов: {len(neg_df)}\n")

print("Считаю на чистых сэмплах (без шума)...")
pos_probs_clean = [window_probs(load_raw(p)) for p in pos_df["filepath"]]
neg_probs_clean = [window_probs(load_raw(p)) for p in neg_df["filepath"]]

snr_results = {}  # snr -> (pos_probs_list, neg_probs_list)
for snr in SNR_LEVELS_DB:
    print(f"Считаю на SNR={snr}дБ...")
    pos_probs = []
    for p in pos_df["filepath"]:
        audio = load_raw(p)
        noisy = mix_at_snr(audio, noise_paths, snr)
        pos_probs.append(window_probs(noisy))
    neg_probs = []
    for p in neg_df["filepath"]:
        audio = load_raw(p)
        noisy = mix_at_snr(audio, noise_paths, snr)
        neg_probs.append(window_probs(noisy))
    snr_results[snr] = (pos_probs, neg_probs)

print(f"\n{'Порог':>6} | {'Recall (чисто)':>15} | {'FAR (чисто)':>12} | "
      f"{'Recall (в шуме)':>16} | {'FAR (в шуме)':>13}")
print("-" * 72)

for t in THRESHOLDS:
    clean_recall = sum(debounced_trigger(p, t) for p in pos_probs_clean) / len(pos_probs_clean)
    clean_far = sum(debounced_trigger(p, t) for p in neg_probs_clean) / len(neg_probs_clean)

    noisy_recalls = []
    noisy_fars = []
    for snr in SNR_LEVELS_DB:
        pos_probs, neg_probs = snr_results[snr]
        noisy_recalls.append(sum(debounced_trigger(p, t) for p in pos_probs) / len(pos_probs))
        noisy_fars.append(sum(debounced_trigger(p, t) for p in neg_probs) / len(neg_probs))
    avg_noisy_recall = sum(noisy_recalls) / len(noisy_recalls)
    avg_noisy_far = sum(noisy_fars) / len(noisy_fars)

    print(f"{t:>6.2f} | {clean_recall:>15.4f} | {clean_far:>12.4f} | "
          f"{avg_noisy_recall:>16.4f} | {avg_noisy_far:>13.4f}")

print("\n'в шуме' = усреднено по SNR 10/5/0 дБ (так же, как в таблице коллеги).")
print("Шум - реальные клипы из уже собранных YouTube-негативов, не синтетика.")
