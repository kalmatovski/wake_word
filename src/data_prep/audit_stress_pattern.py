"""
Диагностика: проверяем, есть ли у позитивных "Акылай"-клипов в
HF-датасете систематический перекос ударения к первому слогу
(вместо правильного кыргызского - на последний "-ай").

Прокси для "ударения" (мы не можем услышать на слух программно):
  - где во времени пик RMS-энергии внутри слова (в долях от длительности,
    0 = самое начало, 1 = самый конец)
  - где во времени пик высоты тона (F0)

Если у большинства клипов пик энергии/тона приходится на первую треть
слова (<0.33) - это говорит о систематическом смещении к началу,
т.е. о неправильном (не кыргызском) ударении.

Запуск:
    pip install librosa numpy pandas
    python audit_stress_pattern.py
"""

import os
import random
import csv

import numpy as np
import pandas as pd
import librosa

HF_METADATA = "data/metadata/hf_dataset_metadata.csv"
HF_AUDIO_DIR = "data/processed/hf_dataset_16k"
SAMPLE_SIZE = 200
RANDOM_SEED = 42
OUTPUT_CSV = "data/exports/stress_audit_results.csv"

os.makedirs("data/exports", exist_ok=True)


def analyze_clip(path):
    audio, sr = librosa.load(path, sr=16000, mono=True)

    # Обрезаем тишину по краям, чтобы анализировать только само слово
    trimmed, _ = librosa.effects.trim(audio, top_db=25)
    if len(trimmed) < sr * 0.1:  # меньше 100мс после обрезки - мусор
        return None

    duration = len(trimmed) / sr

    # --- Пик энергии (RMS) ---
    hop = 160  # 10мс, как в фич-экстракторе модели
    rms = librosa.feature.rms(y=trimmed, hop_length=hop)[0]
    energy_peak_frac = np.argmax(rms) / max(len(rms) - 1, 1)

    # --- Пик высоты тона (F0) через pyin ---
    try:
        f0, voiced_flag, _ = librosa.pyin(
            trimmed, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sr, hop_length=hop,
        )
        voiced_f0 = np.where(voiced_flag, f0, np.nan)
        if np.all(np.isnan(voiced_f0)):
            pitch_peak_frac = np.nan
        else:
            pitch_peak_frac = np.nanargmax(voiced_f0) / max(len(voiced_f0) - 1, 1)
    except Exception:
        pitch_peak_frac = np.nan

    return duration, energy_peak_frac, pitch_peak_frac


def main():
    df = pd.read_csv(HF_METADATA)
    positives = df[df["label"] == 1]
    print(f"Всего позитивов в HF-датасете: {len(positives)}")

    random.seed(RANDOM_SEED)
    sample = positives.sample(n=min(SAMPLE_SIZE, len(positives)), random_state=RANDOM_SEED)

    results = []
    for _, row in sample.iterrows():
        path = os.path.join(HF_AUDIO_DIR, row["filename"])
        if not os.path.exists(path):
            continue
        res = analyze_clip(path)
        if res is None:
            continue
        duration, energy_frac, pitch_frac = res
        results.append({
            "filename": row["filename"],
            "duration_s": round(duration, 3),
            "energy_peak_frac": round(energy_frac, 3),
            "pitch_peak_frac": round(pitch_frac, 3) if not np.isnan(pitch_frac) else None,
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nПроанализировано клипов: {len(result_df)}")
    print(f"\n=== Пик ЭНЕРГИИ (доля от длительности слова, 0=начало, 1=конец) ===")
    print(result_df["energy_peak_frac"].describe())
    early = (result_df["energy_peak_frac"] < 0.33).mean()
    late = (result_df["energy_peak_frac"] > 0.66).mean()
    print(f"\nДоля клипов с пиком энергии в ПЕРВОЙ трети: {early:.1%}")
    print(f"Доля клипов с пиком энергии в ПОСЛЕДНЕЙ трети: {late:.1%}")

    valid_pitch = result_df.dropna(subset=["pitch_peak_frac"])
    if len(valid_pitch) > 0:
        print(f"\n=== Пик ТОНА (F0), по {len(valid_pitch)} клипам с различимым голосом ===")
        print(valid_pitch["pitch_peak_frac"].describe())
        early_p = (valid_pitch["pitch_peak_frac"] < 0.33).mean()
        late_p = (valid_pitch["pitch_peak_frac"] > 0.66).mean()
        print(f"\nДоля клипов с пиком тона в ПЕРВОЙ трети: {early_p:.1%}")
        print(f"Доля клипов с пиком тона в ПОСЛЕДНЕЙ трети: {late_p:.1%}")

    print(f"\nПодробности сохранены в {OUTPUT_CSV}")
    print("\nДля проверки на слух - вот 5 клипов с САМЫМ РАННИМ пиком энергии "
          "(подозрение на неправильное ударение):")
    for fn in result_df.nsmallest(5, "energy_peak_frac")["filename"]:
        print(f"  {HF_AUDIO_DIR}/{fn}")

    print("\nИ 5 клипов с САМЫМ ПОЗДНИМ пиком (похоже на правильное ударение):")
    for fn in result_df.nlargest(5, "energy_peak_frac")["filename"]:
        print(f"  {HF_AUDIO_DIR}/{fn}")


if __name__ == "__main__":
    main()
