"""
Объединяет все источники данных в единый манифест и делает
стратифицированный train/val split.

Источники:
  - hf_dataset_16k/        + hf_dataset_metadata.csv      (HF-датасет: позитивы+негативы)
  - negatives_16k/         + negatives_metadata.csv       (YouTube-негативы)
  - hard_negatives_16k/    + hard_negatives_metadata.csv  (хард-негативы: Алтынай,
                                                            Абылай и т.д. - слова,
                                                            которые модель путала с
                                                            "Акылай")

Зачем стратификация: если разбить случайно, может так получиться,
что в val-выборке окажется непропорционально много/мало негативов -
тогда метрики (FAR/FRR) будут нерепрезентативны. Стратификация
гарантирует одинаковую долю label=0/label=1 в train и val.

Зачем oversampling хард-негативов: их всего ~139 против 70000+
остальных данных. Если просто смешать как есть, модель за эпоху
увидит их так редко, что градиент от них потеряется в шуме - она
их не "заметит". Поэтому хард-негативы ПОСЛЕ разбиения (!) дублируются
в train-выборке в HARD_NEG_OVERSAMPLE раз. Дублируем именно после
split, а не до - иначе одна и та же запись может оказаться и в train,
и в val одновременно, и val перестанет быть честной оценкой (data leakage).

Запускать там же, где лежат все данные:
    pip install scikit-learn pandas
    python make_split.py
"""

import os
import csv
import json

import pandas as pd
from sklearn.model_selection import train_test_split

VAL_SIZE = 0.1               # 10% в валидацию
RANDOM_STATE = 42            # для воспроизводимости разбиения
HARD_NEG_OVERSAMPLE = 5      # во сколько раз дублировать хард-негативы в train
                              # (было 8 под 803 записи; теперь хард-негативов
                              # 803+1094=1897 (добавился датасет от другого
                              # разраба) - снижаем множитель ещё раз)

SOURCES = [
    # (папка с аудио, csv с метаданными, это_хард_негативы)
    ("data/processed/hf_dataset_16k", "data/metadata/hf_dataset_metadata.csv", False),
    ("data/processed/negatives_16k", "data/metadata/negatives_metadata.csv", False),
    ("data/processed/hard_negatives_16k", "data/metadata/hard_negatives_metadata.csv", True),
    ("data/processed/tts_api_16k", "data/metadata/tts_api_metadata.csv", True),
    ("data/processed/aikol_hard_negatives_16k", "data/metadata/aikol_hard_negatives_metadata.csv", True),
]

# =========================================================
# ШАГ 1: СОБИРАЕМ ВСЁ В ОДИН DATAFRAME
# =========================================================
all_rows = []

for audio_dir, csv_path, is_hard in SOURCES:
    if not os.path.exists(csv_path):
        print(f"ПРОПУСКАЮ (нет файла): {csv_path}")
        continue
    df = pd.read_csv(csv_path)
    df["filepath"] = df["filename"].apply(lambda f: os.path.join(audio_dir, f))
    # Проверяем, что файлы реально существуют на диске
    exists_mask = df["filepath"].apply(os.path.exists)
    missing = (~exists_mask).sum()
    if missing > 0:
        print(f"  ВНИМАНИЕ: в {csv_path} есть {missing} строк, "
              f"для которых аудио-файл не найден на диске - исключаю их")
    df = df[exists_mask]
    df["is_hard"] = is_hard
    all_rows.append(df[["filepath", "label", "duration_ms", "is_hard"]])
    print(f"{csv_path}: {len(df)} валидных строк" + (" (хард-негативы)" if is_hard else ""))

full_df = pd.concat(all_rows, ignore_index=True)

print(f"\nВсего строк после объединения: {len(full_df)}")
print(full_df["label"].value_counts())

# =========================================================
# ШАГ 2: СТРАТИФИЦИРОВАННЫЙ РАЗБИЕНИЕ (хард-негативы участвуют как
# обычные строки с label=0 - делим ОДИН раз, без дублей)
# =========================================================
train_df, val_df = train_test_split(
    full_df,
    test_size=VAL_SIZE,
    stratify=full_df["label"],
    random_state=RANDOM_STATE,
)

n_hard_train = train_df["is_hard"].sum()
n_hard_val = val_df["is_hard"].sum()
print(f"\nХард-негативов до oversampling: train={n_hard_train}, val={n_hard_val}")

# =========================================================
# ШАГ 2.5: OVERSAMPLING ХАРД-НЕГАТИВОВ (только в train!)
# =========================================================
hard_rows = train_df[train_df["is_hard"]]
if len(hard_rows) > 0:
    oversampled = pd.concat([hard_rows] * (HARD_NEG_OVERSAMPLE - 1), ignore_index=True)
    train_df = pd.concat([train_df, oversampled], ignore_index=True)
    train_df = train_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"После oversampling (x{HARD_NEG_OVERSAMPLE}): "
          f"хард-негативов в train = {train_df['is_hard'].sum()}")

print(f"\nTrain: {len(train_df)} строк")
print(train_df["label"].value_counts(normalize=True).round(3))
print(f"\nVal: {len(val_df)} строк")
print(val_df["label"].value_counts(normalize=True).round(3))

train_df.to_csv("data/splits/train_manifest.csv", index=False)
val_df.to_csv("data/splits/val_manifest.csv", index=False)

# =========================================================
# ШАГ 3: ВЕСА КЛАССОВ ДЛЯ CrossEntropyLoss (компенсация дисбаланса)
# =========================================================
# Логика: вес класса обратно пропорционален его доле в train-выборке.
# Если негативов меньше - им присваивается больший вес, чтобы ошибки
# на негативах "весили" в loss-функции столько же, сколько ошибки
# на позитивах, несмотря на то что их физически меньше.
label_counts = train_df["label"].value_counts().sort_index()
n_total = len(train_df)
n_classes = len(label_counts)

class_weights = {
    int(label): round(n_total / (n_classes * count), 4)
    for label, count in label_counts.items()
}

print(f"\nВеса классов для CrossEntropyLoss(weight=...): {class_weights}")

with open("data/splits/class_weights.json", "w", encoding="utf-8") as f:
    json.dump(class_weights, f, ensure_ascii=False, indent=2)

print("\nГотово! Файлы:")
print("  data/splits/train_manifest.csv")
print("  data/splits/val_manifest.csv")
print("  data/splits/class_weights.json")
