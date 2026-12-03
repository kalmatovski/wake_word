"""
Считает FAR/FRR на val-сете при разных порогах THRESHOLD_WW, чтобы
выбрать рабочую точку осознанно, а не полагаться на дефолт 0.95 из
чужого репозитория (который был подобран под ИХ модель, а не под
нашу дообученную).

Запуск:
    python find_threshold.py
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, CRNN, WakeWordDataset, VAL_MANIFEST

CHECKPOINT = "models/akylai_kws_trained.pth"
THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.95, 0.97, 0.99]

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = CRNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

val_ds = WakeWordDataset(VAL_MANIFEST, config, train=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

print(f"Считаю вероятности на {len(val_ds)} val-сэмплах...")

all_probs = []
all_labels = []
with torch.no_grad():
    for audio, labels in val_loader:
        mel = melspec(audio)
        logits = model(mel)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)
pos_mask = all_labels == 1
neg_mask = all_labels == 0

print(f"Позитивов: {pos_mask.sum()}, негативов: {neg_mask.sum()}\n")
print(f"{'Порог':>6} | {'FAR':>8} | {'FRR':>8} | {'Accuracy':>9}")
print("-" * 40)

for t in THRESHOLDS:
    preds = (all_probs >= t).astype(int)
    far = (preds[neg_mask] == 1).mean()
    frr = (preds[pos_mask] == 0).mean()
    acc = (preds == all_labels).mean()
    print(f"{t:>6.2f} | {far:>8.4f} | {frr:>8.4f} | {acc:>9.4f}")

print("\nПодсказка: FAR - доля посторонних звуков, ошибочно принятых за")
print("wake word (ниже = меньше случайных срабатываний). FRR - доля")
print("реальных 'Акылай', которые модель пропустила (ниже = отзывчивее).")
print("Ищи порог, где оба значения приемлемы для твоего сценария -")
print("для умной колонки обычно важнее низкий FAR (не триггериться зря),")
print("но слишком высокий порог делает её 'глухой'.")
