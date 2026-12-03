"""
Считает FAR для DS-CNN + debounce на val-негативах (исходная длина,
без принудительного кропа) - чтобы дополнить recall-тест и получить
полную картину FAR/FRR для debounce-версии, а не только recall.

Запуск:
    python far_debounce_test_dscnn.py
"""

import pandas as pd
import torch
import torch.nn.functional as F
import soundfile as sf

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


df = pd.read_csv(VAL_MANIFEST)
neg_df = df[df["label"] == 0].drop_duplicates(subset=["filepath"])
print(f"Негативных сэмплов в val (исходная длина): {len(neg_df)}\n")

all_probs_per_file = []
for i, path in enumerate(neg_df["filepath"]):
    audio = load_raw(path)
    probs = window_probs(audio)
    all_probs_per_file.append(probs)
    if (i + 1) % 500 == 0:
        print(f"  обработано {i+1}/{len(neg_df)}...")

print(f"\n{'Порог':>6} | {'FAR (debounce)':>15}")
print("-" * 26)
for t in THRESHOLDS:
    hits = sum(debounced_trigger(p, t) for p in all_probs_per_file)
    far = hits / len(all_probs_per_file)
    print(f"{t:>6.2f} | {far:>15.4f}")
