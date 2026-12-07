"""
Проверка на СИНТЕТИКЕ (TTS) — по словам компании, бенчмарк в основном
синтетический. Берём val-сплит (data/splits/val_manifest.csv): TTS-«Акылай»
и негативы (TTS похожих слов, YouTube-нарезки), которые не участвовали
в обучении.

Каждый клип обрабатывается как в predict() из src/model.py: тишина по
краям, окно 1.04 с, шаг 80 мс. Считаем для нескольких порогов и правил:
  recall — доля TTS-«Акылай», где сработало бы
  FA     — доля негативов, где сработало бы (отдельно: похожие слова и прочие)

Запуск (из корня проекта, ~10-20 мин на модель):
    python src/eval/synthetic_test.py
    python src/eval/synthetic_test.py models/akylai_dscnn_final.pth models/akylai_dscnn.pth
"""

import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import CHUNK, SAMPLE_RATE, TARGET_ENERGY, WINDOW_SAMPLES, LogMelspec, load_model

MODELS = sys.argv[1:] or ["models/akylai_dscnn_final.pth", "models/akylai_dscnn.pth"]
THRESHOLDS = [0.80, 0.85, 0.87, 0.90, 0.91, 0.93, 0.95, 0.97]
RULES = [1, 3, 5]

val = pd.read_csv("data/splits/val_manifest.csv").drop_duplicates("filepath").reset_index(drop=True)
labels = val["label"].to_numpy()
hard = val["is_hard"].astype(str).str.lower().eq("true").to_numpy()
print(f"val: {len(val)} клипов — {int((labels == 1).sum())} TTS-«Акылай», "
      f"{int(((labels == 0) & hard).sum())} похожих слов, {int(((labels == 0) & ~hard).sum())} прочих негативов")

# клипы с тишиной по краям; окна нарезаются на лету (все сразу не влезут в память)
pad = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
clips = []
for p in val["filepath"]:
    a, sr = sf.read(p, dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE, f"{p}: {sr} Гц"
    clips.append(np.concatenate([pad, a.mean(axis=1), pad]))
owner = np.concatenate([np.full((len(x) - WINDOW_SAMPLES) // CHUNK + 1, i)
                        for i, x in enumerate(clips)])
print(f"окон: {len(owner)}\n")

melspec = LogMelspec()


@torch.no_grad()
def probs_for(model):
    out, batch = [], []

    def flush():
        w = torch.from_numpy(np.stack(batch))
        e = torch.norm(w, dim=1, keepdim=True)
        x = (TARGET_ENERGY / e.clamp_min(1e-6) * w).clamp(-1, 1)
        p = F.softmax(model(melspec(x)), dim=-1)[:, 1]
        out.append(torch.where(e.squeeze(1) < 1e-6, torch.zeros_like(p), p).numpy())
        batch.clear()

    for k, x in enumerate(clips):
        for s in range(0, len(x) - WINDOW_SAMPLES + 1, CHUNK):
            batch.append(x[s:s + WINDOW_SAMPLES])
            if len(batch) == 512:
                flush()
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(clips)} клипов...")
    if batch:
        flush()
    return np.concatenate(out)


def max_runs(p, t):
    """Для каждого клипа — максимум окон подряд >= t."""
    above = (p >= t).astype(np.int64)
    reset = (above == 0) | np.r_[True, owner[1:] != owner[:-1]]
    grp = np.cumsum(reset)
    c = np.cumsum(above)
    first = np.r_[True, grp[1:] != grp[:-1]]
    base = np.zeros(grp.max() + 2, dtype=np.int64)
    base[grp[first]] = (c - above)[first]
    run = c - base[grp]
    res = np.zeros(len(val), dtype=np.int64)
    np.maximum.at(res, owner, run)
    return res


rows = []
for path in MODELS:
    model = load_model(path)
    p = probs_for(model)
    name = os.path.basename(path)
    print(f"=== {name} ===")
    print(f"{'правило':<9} {'порог':>6} | {'recall TTS':>10} | {'FA похожие':>10} | {'FA прочие':>9}")
    for n in RULES:
        for t in THRESHOLDS:
            fired = max_runs(p, t) >= n
            r = fired[labels == 1].mean()
            fh = fired[(labels == 0) & hard].mean()
            fo = fired[(labels == 0) & ~hard].mean()
            rows.append((name, n, t, r, fh, fo))
            rule = "1 окно" if n == 1 else f"{n} подряд"
            print(f"{rule:<9} {t:>6.2f} | {r:>10.1%} | {fh:>10.1%} | {fo:>9.1%}")
    print()

pd.DataFrame(rows, columns=["model", "rule", "threshold", "recall_tts", "fa_hard", "fa_other"]).to_csv(
    "data/exports/synthetic_test.csv", index=False)
print("Таблица: data/exports/synthetic_test.csv")
