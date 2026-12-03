"""
Диагностика: не вносит ли какой-то конкретный источник позитивов
(HF-датасет vs TTS API, и конкретные voice_id внутри них)
систематически "неправильное" ударение для "Акылай" (в кыргызском -
на последний слог "-ай", то есть энергия должна нарастать к концу
слова).

Для каждого сэмпла считаем долю энергии, приходящуюся на вторую
половину слова (energy_tail_ratio): чем ближе к 1.0, тем сильнее
энергия/акцент смещены к концу (= правильное для кыргызского
ударение). Если у какого-то источника эта доля систематически
ниже - там, вероятно, неправильное (смещённое к началу) ударение,
и это "загрязняет" обучающую выборку.

Запуск:
    python audit_stress_by_source.py
"""

import glob
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import soundfile as sf

MANIFEST = "data/splits/train_manifest.csv"
N_PER_SOURCE_CAP = 1500  # не считаем больше N на источник, чтобы не тормозить

df = pd.read_csv(MANIFEST)
pos_df = df[df["label"] == 1].copy()
print(f"Всего позитивных сэмплов в train_manifest: {len(pos_df)}")


def source_group(source: str) -> str:
    """Группируем по источнику: hf_dataset, tts_api::voice_id, аникой и т.д."""
    if "::" in str(source):
        parts = str(source).split("::")
        # для tts_api обычно формат tts_api::word::voice_id - берём voice_id
        return parts[0] + "::" + parts[-1]
    return str(source)


KNOWN_FOLDERS = [
    "hf_dataset_16k",
    "tts_api_16k",
    "aikol_hard_negatives_16k",
    "hard_negatives_16k",
    "negatives_16k",
]


def group_by_known_folder(path: str) -> str:
    # ищем известное имя папки внутри пути, не полагаясь на разделитель
    # (Windows-пути вперемешку с "/" и "\\" ломают простой split)
    normalized = str(path).replace("\\", "/")
    for folder in KNOWN_FOLDERS:
        if folder in normalized:
            return folder
    return "unknown"


if "source" not in pos_df.columns:
    print("В манифесте нет колонки 'source' - группирую по известным папкам данных")
    pos_df["group"] = pos_df["filepath"].apply(group_by_known_folder)
else:
    pos_df["group"] = pos_df["source"].apply(source_group)

# отбрасываем дубликаты (от oversampling) - дублированные hard negative
# строки не относятся к позитивам, но на всякий случай
pos_df = pos_df.drop_duplicates(subset=["filepath"])


def energy_tail_ratio(path: str) -> float:
    try:
        audio, sr = sf.read(path, dtype="float32")
    except Exception:
        return np.nan
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < 10:
        return np.nan

    # обрезаем тишину по краям простым порогом, чтобы не искажать результат паузами
    energy_profile = audio ** 2
    threshold = energy_profile.max() * 0.02
    nonsilent = np.where(energy_profile > threshold)[0]
    if len(nonsilent) < 10:
        return np.nan
    audio = audio[nonsilent[0]:nonsilent[-1] + 1]

    half = len(audio) // 2
    if half < 5:
        return np.nan
    e_first = np.sum(audio[:half] ** 2)
    e_second = np.sum(audio[half:] ** 2)
    total = e_first + e_second
    if total < 1e-10:
        return np.nan
    return e_second / total  # >0.5 = энергия смещена к концу (правильно для "-ай")


results = defaultdict(list)

for group, sub in pos_df.groupby("group"):
    sub = sub.sample(n=min(len(sub), N_PER_SOURCE_CAP), random_state=42)
    for path in sub["filepath"]:
        ratio = energy_tail_ratio(path)
        if not np.isnan(ratio):
            results[group].append(ratio)

print(f"\n{'Источник':<30} | {'N':>5} | {'mean tail_ratio':>16} | {'% front-loaded (<0.40)':>22}")
print("-" * 82)

rows = []
for group, ratios in sorted(results.items(), key=lambda kv: np.mean(kv[1])):
    ratios = np.array(ratios)
    mean_ratio = ratios.mean()
    pct_front = (ratios < 0.40).mean() * 100
    rows.append((group, len(ratios), mean_ratio, pct_front))
    print(f"{group:<30} | {len(ratios):>5} | {mean_ratio:>16.3f} | {pct_front:>21.1f}%")

print("\nПояснение: tail_ratio > 0.5 значит энергия слова смещена ко второй")
print("половине - это ожидаемо для корректного кыргызского ударения на '-ай'.")
print("Если у какого-то источника mean сильно ниже 0.5 и/или много сэмплов")
print("с tail_ratio < 0.40 - это кандидат на 'неправильное ударение' (ударение")
print("на первый слог), который стоит либо проверить на слух выборочно, либо")
print("понизить вес / исключить при следующем обучении.")
