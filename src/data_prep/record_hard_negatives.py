"""
Записывает через микрофон "хард-негативы" - слова, похожие по звучанию
на "Акылай" (похожая слоговая структура, окончание на "-ай"), которые
модель сейчас путает с wake word (обнаружено в live_test.py).

Список слов продиктован тем, что реально вызвало ложное срабатывание
(Алтынай, Абылай, Николай, Нагимай) + похожие по звучанию добавки.

Запуск:
    python record_hard_negatives.py

Для каждого слова скрипт попросит нажать Enter, потом у тебя будет
окно ~1.5 сек, чтобы его произнести. Повторяем по несколько раз на
слово для разнообразия интонации/громкости.
"""

import os
import csv

import pyaudio
import numpy as np
import soundfile as sf

WORDS = [
    "Алтынай", "Абылай", "Асылай", "Айымай", "Барамай",
    "Бурулай", "Жанымай", "Эркинай", "Жайылай",
    "Николай", "Ахалай",
    "чай", "май", "сарай", "трамвай", "каравай",
]
REPEATS_PER_WORD = 5

RATE = 16000
CHUNK = 1280
RECORD_SECONDS = 1.5
OUTPUT_DIR = "data/processed/hard_negatives_16k"
METADATA_CSV = "data/metadata/hard_negatives_metadata.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

audio_api = pyaudio.PyAudio()

existing = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".wav")]
counter = len(existing)
if counter > 0:
    print(f"Уже записано ранее: {counter} клипов - продолжаю нумерацию")

file_exists = os.path.exists(METADATA_CSV)
csv_file = open(METADATA_CSV, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=[
    "filename", "label", "duration_ms",
    "wake_word_start_ms", "wake_word_end_ms", "source",
])
if not file_exists:
    writer.writeheader()

n_chunks = int(RATE / CHUNK * RECORD_SECONDS)

for word in WORDS:
    for rep in range(REPEATS_PER_WORD):
        input(f"\n[{word}] повтор {rep + 1}/{REPEATS_PER_WORD} - нажми Enter и сразу говори...")
        stream = audio_api.open(
            format=pyaudio.paFloat32, channels=1,
            rate=RATE, input=True, frames_per_buffer=CHUNK,
        )
        frames = []
        for _ in range(n_chunks):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(np.frombuffer(data, dtype=np.float32).copy())
        stream.stop_stream()
        stream.close()

        audio = np.concatenate(frames)
        filename = f"hardneg_{counter:04d}.wav"
        sf.write(os.path.join(OUTPUT_DIR, filename), audio, RATE, subtype="PCM_16")

        writer.writerow({
            "filename": filename,
            "label": 0,
            "duration_ms": int(len(audio) / RATE * 1000),
            "wake_word_start_ms": "",
            "wake_word_end_ms": "",
            "source": f"mic_hardneg_{word}",
        })
        csv_file.flush()
        counter += 1
        print(f"  Сохранено: {filename}")

csv_file.close()
audio_api.terminate()
print(f"\nГотово! Всего хард-негативов: {counter}")
print(f"Аудио: {OUTPUT_DIR}/")
print(f"Метаданные: {METADATA_CSV}")
