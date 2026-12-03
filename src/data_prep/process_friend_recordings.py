"""
Берёт голосовые от друзей (любой формат - ogg/m4a/mp3/wav, в них
подряд произнесены похожие на "Акылай" слова) и нарезает на отдельные
хард-негативные клипы через Silero VAD (та же модель, что в
download_negatives.py).

Положи все присланные голосовые в папку friend_recordings/ (любые
имена файлов) и запусти:

    python process_friend_recordings.py

Нужен ffmpeg в PATH (он уже должен быть установлен - ставили для
GigaAM) - через него librosa сможет прочитать m4a/ogg.
"""

import os
import csv
import glob

import torch
import librosa
import soundfile as sf

RAW_DIR = "data/raw/friend_recordings"
OUTPUT_DIR = "data/processed/hard_negatives_16k"          # тот же, что и у record_hard_negatives.py
METADATA_CSV = "data/metadata/hard_negatives_metadata.csv"  # тот же CSV - просто допишем туда
TARGET_SR = 16000

MIN_CLIP_MS = 300    # слова короче отбрасываем (скорее всего мусор/вдох)
MAX_CLIP_MS = 2500   # на случай, если друг сказал слово медленно/с растяжкой

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Загружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False,
)
(get_speech_timestamps, _, _, _, _) = vad_utils

existing = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".wav")]
counter = len(existing)
if counter > 0:
    print(f"Уже есть клипов в {OUTPUT_DIR}: {counter} - продолжаю нумерацию")

file_exists = os.path.exists(METADATA_CSV)
csv_file = open(METADATA_CSV, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=[
    "filename", "label", "duration_ms",
    "wake_word_start_ms", "wake_word_end_ms", "source",
])
if not file_exists:
    writer.writeheader()

audio_files = []
for ext in ("*.wav", "*.ogg", "*.m4a", "*.mp3", "*.opus", "*.aac", "*.flac"):
    audio_files.extend(glob.glob(os.path.join(RAW_DIR, ext)))

print(f"\nНайдено файлов в {RAW_DIR}/: {len(audio_files)}")

new_clips = 0

for path in audio_files:
    print(f"\nОбрабатываю: {os.path.basename(path)}")
    try:
        audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  Не удалось прочитать: {e}")
        continue

    audio_tensor = torch.from_numpy(audio)
    speech_timestamps = get_speech_timestamps(audio_tensor, vad_model, sampling_rate=TARGET_SR)
    print(f"  Найдено сегментов речи: {len(speech_timestamps)}")

    for seg in speech_timestamps:
        start, end = seg["start"], seg["end"]
        clip = audio[start:end]
        dur_ms = int(len(clip) / TARGET_SR * 1000)

        if dur_ms < MIN_CLIP_MS:
            continue
        if dur_ms > MAX_CLIP_MS:
            clip = clip[: int(MAX_CLIP_MS / 1000 * TARGET_SR)]
            dur_ms = MAX_CLIP_MS

        filename = f"hardneg_friend_{counter:04d}.wav"
        sf.write(os.path.join(OUTPUT_DIR, filename), clip, TARGET_SR, subtype="PCM_16")

        writer.writerow({
            "filename": filename,
            "label": 0,
            "duration_ms": dur_ms,
            "wake_word_start_ms": "",
            "wake_word_end_ms": "",
            "source": f"friend_voice_{os.path.basename(path)}",
        })

        counter += 1
        new_clips += 1

csv_file.close()

print(f"\nГотово! Новых хард-негативов из голосовых друзей: {new_clips}")
print(f"Всего клипов в {OUTPUT_DIR}/: {counter}")
