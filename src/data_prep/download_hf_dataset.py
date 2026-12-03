"""
Скачивает датасет KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2
с Hugging Face целиком (аудио + метки) и сохраняет локально в формате,
совместимом с negatives_metadata.csv (для будущего объединения источников).

Почему через bytes, а не через обычное decode=True:
Если просто итерироваться по датасету как обычно, библиотека datasets
попытается ДЕКОДИРОВАТЬ аудио в тензор прямо на лету - а для этого ей
нужен пакет torchcodec, которого у нас нет (с этим мы уже сталкивались
в check_balance.py). Нам декодирование не нужно - нам нужны оригинальные
байты файла, чтобы просто сохранить их на диск. Поэтому отключаем
декодирование (Audio(decode=False)) и работаем с сырыми bytes.

Запускать в своём venv (том же, где стоят torch/torchaudio):
    pip install datasets soundfile librosa
    python download_hf_dataset.py
"""

import os
import csv
import io

from datasets import load_dataset, Audio
import soundfile as sf
import librosa

# =========================================================
# НАСТРОЙКИ
# =========================================================
DATASET_NAME = "KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2"
RAW_DIR = "data/raw/hf_dataset_raw"          # сюда падают файлы как есть (любой sr)
OUTPUT_DIR = "data/processed/hf_dataset_16k" # сюда - уже ресемплированные в 16kHz моно
METADATA_CSV = "data/metadata/hf_dataset_metadata.csv"
TARGET_SR = 16000

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# ШАГ 1: СМОТРИМ, ЧТО УЖЕ СКАЧАНО (чтобы можно было продолжить при обрыве)
# =========================================================
already_done = set()
if os.path.exists(METADATA_CSV):
    with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            already_done.add(row["filename"])

print(f"Уже обработано ранее: {len(already_done)} файлов")

# =========================================================
# ШАГ 2: СТРИМИМ ДАТАСЕТ БЕЗ ДЕКОДИРОВАНИЯ АУДИО
# =========================================================
print(f"\nПодключаюсь к {DATASET_NAME} (streaming)...")
ds = load_dataset(DATASET_NAME, split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

# Проверим реальные названия колонок (вдруг не label/audio, а по-другому)
first_row = next(iter(ds))
print(f"Колонки в датасете: {list(first_row.keys())}")

# Пересоздаём итератор заново (next() выше "съел" первую строку)
ds = load_dataset(DATASET_NAME, split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

# =========================================================
# ШАГ 3: ОБРАБАТЫВАЕМ КАЖДУЮ СТРОКУ
# =========================================================
file_exists = os.path.exists(METADATA_CSV)
csv_file = open(METADATA_CSV, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=[
    "filename", "label", "duration_ms",
    "wake_word_start_ms", "wake_word_end_ms", "source",
])
if not file_exists:
    writer.writeheader()

processed = 0
skipped = 0
errors = 0

for i, row in enumerate(ds):
    audio_info = row["audio"]
    label = row["label"]

    # Определяем расширение исходного файла по пути в датасете
    orig_path = audio_info.get("path") or "unknown.wav"
    ext = os.path.splitext(orig_path)[1] or ".wav"

    raw_filename = f"hf_{i:06d}{ext}"
    final_filename = f"hf_{i:06d}.wav"

    if final_filename in already_done:
        skipped += 1
        continue

    raw_path = os.path.join(RAW_DIR, raw_filename)
    final_path = os.path.join(OUTPUT_DIR, final_filename)

    try:
        # Сохраняем оригинальные байты как есть
        audio_bytes = audio_info["bytes"]
        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        # Узнаём длительность/sample rate БЕЗ полного декодирования
        # через torchcodec - soundfile читает заголовок файла напрямую
        info = sf.info(raw_path)

        if info.samplerate != TARGET_SR or info.channels != 1:
            # Нужен ресемплинг - вот тут уже читаем сами сэмплы
            audio_data, sr = librosa.load(raw_path, sr=TARGET_SR, mono=True)
            sf.write(final_path, audio_data, TARGET_SR, subtype="PCM_16")
            duration_ms = int(len(audio_data) / TARGET_SR * 1000)
        else:
            # Уже в нужном формате - просто копируем
            audio_data, sr = sf.read(raw_path)
            sf.write(final_path, audio_data, TARGET_SR, subtype="PCM_16")
            duration_ms = int(info.frames / info.samplerate * 1000)

        writer.writerow({
            "filename": final_filename,
            "label": label,
            "duration_ms": duration_ms,
            "wake_word_start_ms": "",
            "wake_word_end_ms": "",
            "source": "hf_dataset",
        })

        processed += 1

        # Удаляем "сырой" файл - он нам больше не нужен, место экономим
        os.remove(raw_path)

    except Exception as e:
        errors += 1
        print(f"  Ошибка на строке {i} ({orig_path}): {e}")

    if (i + 1) % 1000 == 0:
        csv_file.flush()
        print(f"  Обработано: {i + 1} строк (новых: {processed}, "
              f"пропущено: {skipped}, ошибок: {errors})")

csv_file.close()

print(f"\nГотово!")
print(f"Новых файлов сохранено: {processed}")
print(f"Пропущено (уже было): {skipped}")
print(f"Ошибок: {errors}")
print(f"Аудио: {OUTPUT_DIR}/")
print(f"Метаданные: {METADATA_CSV}")
