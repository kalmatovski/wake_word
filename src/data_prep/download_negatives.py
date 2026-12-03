"""
Скачивает аудио из YouTube-видео, находит в нём речь через Silero VAD,
нарезает на короткие клипы (~0.5-1.5 сек) и сохраняет как негативы
(label=0) в формате, совместимом с датасетом KaniTTS wake-word.

ВАЖНО: выбирай видео без личных разговоров/имён (новости, техобзоры,
научпоп) — иначе рискуешь попасть на кого-то по имени "Акылай" и
испортить разметку (это частое кыргызское имя).
"""

import os
import csv
import random
import subprocess
import glob

import torch
import soundfile as sf
import numpy as np

# =========================================================
# НАСТРОЙКИ
# =========================================================
VIDEO_URLS = [
    # Вставь сюда ссылки на кыргызские YouTube-видео (новости, подкасты
    # на нейтральные темы, техобзоры и т.д.) - минимум 5-10 для разнообразия
    "https://www.youtube.com/watch?v=XXXXXXXXXXX",
]

RAW_AUDIO_DIR = "data/raw/raw_youtube_audio"
OUTPUT_DIR = "data/processed/negatives_16k"
METADATA_CSV = "data/metadata/negatives_metadata.csv"
TARGET_SR = 16000

MIN_CLIP_MS = 400   # минимальная длина клипа
MAX_CLIP_MS = 1500  # максимальная длина клипа (под распределение датасета)
MAX_CLIPS_PER_VIDEO = 300  # чтобы один видео-источник не доминировал в данных

os.makedirs(RAW_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# ШАГ 1: СКАЧИВАЕМ АУДИО ЧЕРЕЗ yt-dlp
# =========================================================
def download_audio(url, out_dir):
    """Скачивает только аудио-дорожку, сразу в 16kHz моно WAV."""
    cmd = [
        "yt-dlp",
        "-x",  # извлечь только аудио
        "--audio-format", "wav",
        "--postprocessor-args", f"-ar {TARGET_SR} -ac 1",  # 16kHz, моно сразу
        "-o", os.path.join(out_dir, "%(id)s.%(ext)s"),
        url,
    ]
    print(f"Скачиваю: {url}")
    subprocess.run(cmd, check=True)


def extract_video_id(url):
    """Достаёт ID видео из ссылки (после v=), чтобы проверить, скачано ли уже."""
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    return url.rstrip("/").split("/")[-1]


for url in VIDEO_URLS:
    video_id = extract_video_id(url)
    expected_path = os.path.join(RAW_AUDIO_DIR, f"{video_id}.wav")
    if os.path.exists(expected_path):
        print(f"Уже скачано, пропускаю: {url}")
        continue
    try:
        download_audio(url, RAW_AUDIO_DIR)
    except subprocess.CalledProcessError as e:
        print(f"  Не удалось скачать {url}: {e}")

# =========================================================
# ШАГ 2: ЗАГРУЖАЕМ SILERO VAD
# =========================================================
print("\nЗагружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False,
)
(get_speech_timestamps, _, read_audio, _, _) = vad_utils

# =========================================================
# ШАГ 3: ДЛЯ КАЖДОГО ФАЙЛА - НАХОДИМ РЕЧЬ И РЕЖЕМ НА КЛИПЫ
# =========================================================
rows = []

# Продолжаем нумерацию с того места, где остановились в прошлый раз,
# и не трогаем видео, которые уже были обработаны раньше (смотрим в CSV)
already_processed_videos = set()
clip_counter = 0

if os.path.exists(METADATA_CSV):
    with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            already_processed_videos.add(row["source_video"])
            # filename вида negative_000123.wav -> достаём число 123
            num = int(row["filename"].replace("negative_", "").replace(".wav", ""))
            clip_counter = max(clip_counter, num + 1)

if clip_counter > 0:
    print(f"Продолжаю нумерацию с negative_{clip_counter:06d}.wav "
          f"(уже обработанных видео: {len(already_processed_videos)})")

wav_files = glob.glob(os.path.join(RAW_AUDIO_DIR, "*.wav"))
print(f"\nНайдено скачанных файлов: {len(wav_files)}")

for wav_path in wav_files:
    if os.path.basename(wav_path) in already_processed_videos:
        print(f"\nУже нарезано ранее, пропускаю: {os.path.basename(wav_path)}")
        continue
    print(f"\nОбрабатываю: {os.path.basename(wav_path)}")

    audio = read_audio(wav_path, sampling_rate=TARGET_SR)

    # Находим тайм-коды, где есть речь (в семплах)
    speech_timestamps = get_speech_timestamps(
        audio, vad_model, sampling_rate=TARGET_SR
    )
    print(f"  Найдено речевых сегментов: {len(speech_timestamps)}")

    clips_from_this_video = 0

    for segment in speech_timestamps:
        if clips_from_this_video >= MAX_CLIPS_PER_VIDEO:
            break

        start_sample = segment["start"]
        end_sample = segment["end"]
        segment_audio = audio[start_sample:end_sample]
        segment_len_ms = len(segment_audio) / TARGET_SR * 1000

        # Режем длинный речевой сегмент на несколько коротких клипов
        pos_ms = 0
        while pos_ms < segment_len_ms and clips_from_this_video < MAX_CLIPS_PER_VIDEO:
            clip_dur_ms = random.randint(MIN_CLIP_MS, MAX_CLIP_MS)
            clip_start_sample = int(pos_ms / 1000 * TARGET_SR)
            clip_end_sample = int((pos_ms + clip_dur_ms) / 1000 * TARGET_SR)

            if clip_end_sample > len(segment_audio):
                break  # остаток сегмента короче минимального клипа - пропускаем

            clip = segment_audio[clip_start_sample:clip_end_sample]

            clip_filename = f"negative_{clip_counter:06d}.wav"
            clip_path = os.path.join(OUTPUT_DIR, clip_filename)
            sf.write(clip_path, clip.numpy(), TARGET_SR, subtype="PCM_16")

            rows.append({
                "filename": clip_filename,
                "label": 0,
                "duration_ms": clip_dur_ms,
                "wake_word_start_ms": "",
                "wake_word_end_ms": "",
                "source_video": os.path.basename(wav_path),
            })

            clip_counter += 1
            clips_from_this_video += 1
            pos_ms += clip_dur_ms

    print(f"  Нарезано клипов из этого видео: {clips_from_this_video}")

# =========================================================
# ШАГ 4: ДОПИСЫВАЕМ МЕТАДАННЫЕ (не перезаписываем старые строки)
# =========================================================
file_exists = os.path.exists(METADATA_CSV)

with open(METADATA_CSV, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "filename", "label", "duration_ms",
        "wake_word_start_ms", "wake_word_end_ms", "source_video",
    ])
    if not file_exists:
        writer.writeheader()
    writer.writerows(rows)

# Считаем итог по всему файлу, а не только по этому запуску
total_rows = 0
if os.path.exists(METADATA_CSV):
    with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
        total_rows = sum(1 for _ in csv.DictReader(f))

print(f"\nГотово! Добавлено новых клипов в этом запуске: {len(rows)}")
print(f"Всего негативных клипов в {METADATA_CSV}: {total_rows}")
print(f"Аудио: {OUTPUT_DIR}/")
