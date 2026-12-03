"""
Генерирует через AkylAI TTS API (Pro-доступ):
  1) расширенный набор хард-негативов - слова, похожие по звучанию на
     "Акылай" (collected из того, что реально путало модель + похожие
     кыргызские имена), в НЕСКОЛЬКИХ разных голосах
  2) само слово "Акылай" в тех же голосах - для разнообразия дикторов
     среди позитивов (не ограничено голосами из HF-датасета)

Почему через API, а не руками в студии: один и тот же список слов
нужно прогнать через много голосов - вручную кликать 30 слов x N
голосов нереально, а квота в 750 мин/месяц это более чем покрывает
(каждое слово - меньше секунды аудио).

Перед запуском (PowerShell):
    $env:AKYLAI_API_KEY="sk_live_..."
    pip install requests soundfile librosa

Запуск:
    python generate_tts_batch.py
"""

import os
import csv
import time
import uuid

import requests
import librosa
import soundfile as sf

BASE = "https://akylai.com/api/v1"
API_KEY = os.environ.get("AKYLAI_API_KEY")
if not API_KEY:
    raise SystemExit(
        "Не задан AKYLAI_API_KEY.\n"
        'PowerShell: $env:AKYLAI_API_KEY="sk_live_..."'
    )

session = requests.Session()
session.headers["Authorization"] = f"Bearer {API_KEY}"

# Слова, похожие на "Акылай" по звучанию (окончание на "-ай", похожая
# слоговая структура) - объединение того, что реально путало модель
# (Алтынай/Абылай/Николай/Нагимай из live_test.py) + похожих имён,
# которые наговорили друзья + дополнительные кыргызские имена/слова
# с тем же окончанием.
HARD_NEGATIVE_WORDS = [
    "Алтынай", "Абылай", "Нурай", "Канай", "Таалай",
    "Бурулай", "Самай", "Данай", "Жумай", "Николай", "Нагимай",
    "Эркинай", "Жайылай", "Жанылай", "Ахалай", "Асылай", "Айымай",
    "Алыбай", "Акимай", "Алимай", "Амилай", "Амирай",
    "Канымай", "Жанымай", "Канышай",
    "чай", "май", "сарай", "трамвай", "каравай",
]

POSITIVE_WORD = "Акылай"

RAW_DIR = "data/raw/tts_api_batch"
OUTPUT_DIR = "data/processed/tts_api_16k"
METADATA_CSV = "data/metadata/tts_api_metadata.csv"
TARGET_SR = 16000

MIN_DELAY_BETWEEN_TTS = 2.2  # лимит 30 TTS-запросов/мин на аккаунт -> запас по времени

# ВАЖНО: на практике 1 запрос к TTS API списывает с квоты ~1 минуту
# аудио-бюджета НЕЗАВИСИМО от реальной длины слова (видимо минимальный
# тариф за вызов). Поэтому голосов используем немного и заранее
# ограничиваем общее число новых запросов за этот прогон - иначе
# легко случайно сжечь всю месячную квоту (750 мин).
N_VOICES_TO_USE = 7       # сколько голосов реально использовать (не все 67!)
MAX_NEW_CALLS_THIS_RUN = 160  # жёсткий потолок новых запросов за один запуск скрипта

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_kyrgyz_voices():
    resp = session.get(f"{BASE}/voices", params={"language": "ky"})
    resp.raise_for_status()
    data = resp.json()
    voices = data["voices"] if isinstance(data, dict) and "voices" in data else data
    return [v for v in voices if v.get("available", True)]


def pick_diverse_voices(voices, n):
    """Берёт n голосов, стараясь чередовать пол (male/female/neutral),
    чтобы разнообразие дикторов было максимальным при малом числе голосов."""
    buckets = {}
    for v in voices:
        buckets.setdefault(v.get("gender", "unknown"), []).append(v)
    picked = []
    bucket_names = list(buckets.keys())
    i = 0
    while len(picked) < n and any(buckets.values()):
        bucket = buckets[bucket_names[i % len(bucket_names)]]
        if bucket:
            picked.append(bucket.pop(0))
        i += 1
    return picked[:n]


def wait_job(job, every=1.5):
    job_id = job["id"]
    while job["status"] in ("queued", "processing"):
        time.sleep(every)
        r = session.get(f"{BASE}/tts/{job_id}")
        r.raise_for_status()
        job = r.json()
    if job["status"] != "succeeded":
        raise RuntimeError(f"Job {job_id} failed: {job.get('error')}")
    return job


def generate_tts(text, voice_id, retries=3):
    resp = session.post(
        f"{BASE}/tts",
        json={"text": text, "voiceId": voice_id},
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    if resp.status_code == 429 and retries > 0:
        retry_after = int(resp.headers.get("Retry-After", 5))
        print(f"    Rate limited, жду {retry_after}с...")
        time.sleep(retry_after)
        return generate_tts(text, voice_id, retries=retries - 1)
    resp.raise_for_status()
    job = wait_job(resp.json())
    return job["result"]["audioUrl"]


def download_and_resample(url, raw_path, final_path):
    r = session.get(url, stream=True)
    r.raise_for_status()
    with open(raw_path, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            f.write(chunk)

    audio, sr = librosa.load(raw_path, sr=TARGET_SR, mono=True)
    sf.write(final_path, audio, TARGET_SR, subtype="PCM_16")
    os.remove(raw_path)
    return int(len(audio) / TARGET_SR * 1000)


def main():
    print("Получаю список кыргызских голосов...")
    all_voices = get_kyrgyz_voices()
    print(f"Доступно голосов всего: {len(all_voices)}")

    voices = pick_diverse_voices(all_voices, N_VOICES_TO_USE)
    print(f"Использую {len(voices)} голосов (разнообразных по полу):")
    for v in voices:
        print(f"  {v['id']} - {v['name']} ({v.get('gender', '?')})")

    already_done = set()
    if os.path.exists(METADATA_CSV):
        with open(METADATA_CSV, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                already_done.add((row["source"].split("::")[0], row["source"].split("::")[1]))

    file_exists = os.path.exists(METADATA_CSV)
    csv_file = open(METADATA_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "filename", "label", "duration_ms",
        "wake_word_start_ms", "wake_word_end_ms", "source",
    ])
    if not file_exists:
        writer.writeheader()

    # Порядок ГОЛОС-снаружи, СЛОВО-внутри (round-robin): так все 30 слов
    # покрываются уже после первого полного прохода по одному голосу,
    # и если скрипт опять прервётся/упрётся в лимит - у нас будет
    # покрытие ПО ВСЕМ словам, а не только по первым нескольким (как
    # получилось в прошлый раз из-за обратного порядка).
    entries = [(w, 0) for w in HARD_NEGATIVE_WORDS] + [(POSITIVE_WORD, 1)]
    tasks = []
    for v in voices:
        for word, label in entries:
            tasks.append((word, v["id"], label))
    tasks = [(w, vid, lbl) for w, vid, lbl in tasks if (w, vid) not in already_done]

    if len(tasks) > MAX_NEW_CALLS_THIS_RUN:
        print(f"\nЗадач {len(tasks)}, но лимит на этот запуск "
              f"MAX_NEW_CALLS_THIS_RUN={MAX_NEW_CALLS_THIS_RUN} - "
              f"сделаю только первые {MAX_NEW_CALLS_THIS_RUN}, "
              f"остальное - в следующий раз (просто перезапусти скрипт).")
        tasks = tasks[:MAX_NEW_CALLS_THIS_RUN]

    print(f"\nЗадач к выполнению в этом запуске: {len(tasks)} "
          f"(уже сделано ранее: {len(already_done)})")
    print(f"Это ~{len(tasks)} минут квоты (по ~1 мин/запрос)")

    counter = len(already_done)
    for i, (word, voice_id, label) in enumerate(tasks):
        print(f"[{i + 1}/{len(tasks)}] '{word}' голосом {voice_id}...")
        try:
            audio_url = generate_tts(word, voice_id)
            filename = f"tts_{counter:04d}_{word}.wav"
            raw_path = os.path.join(RAW_DIR, filename)
            final_path = os.path.join(OUTPUT_DIR, filename)
            duration_ms = download_and_resample(audio_url, raw_path, final_path)

            writer.writerow({
                "filename": filename,
                "label": label,
                "duration_ms": duration_ms,
                "wake_word_start_ms": "",
                "wake_word_end_ms": "",
                "source": f"{word}::{voice_id}",
            })
            csv_file.flush()
            counter += 1
        except Exception as e:
            print(f"  ОШИБКА: {e}")

        time.sleep(MIN_DELAY_BETWEEN_TTS)

    csv_file.close()
    print(f"\nГотово! Всего клипов: {counter}")
    print(f"Аудио: {OUTPUT_DIR}/")
    print(f"Метаданные: {METADATA_CSV}")


if __name__ == "__main__":
    main()
