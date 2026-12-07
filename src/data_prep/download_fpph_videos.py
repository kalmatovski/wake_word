"""
Скачивает НОВЫЕ видео только для честного FPPH-теста (16kHz моно WAV).
Эти видео никогда не нарезаются в обучение - иначе тест снова
"подглядывает" в train, как старые 34.

1. Вставь ссылки в data/raw/fpph_new_urls.txt (по одной на строку,
   строки с # пропускаются).
2. Запусти (из корня проекта, нужен yt-dlp и ffmpeg):
       python src/data_prep/download_fpph_videos.py
3. Аудио ляжет в data/raw/youtube_fpph_new/<id>.wav

Что выбирать: кыргызская речь, разные голоса и жанры (новости, подкасты,
интервью, влоги, ток-шоу, немного музыки/ТВ-фона), другие каналы, чем в
старых 34. Избегай видео, где могут звать кого-то "Акылай" (частое имя) -
это будет не ложное, а настоящее срабатывание.
"""

import os
import re
import subprocess

URLS_FILE = "data/raw/fpph_new_urls.txt"
OUT_DIR = "data/raw/youtube_fpph_new"
OLD_DIR = "data/raw/raw_youtube_audio"

os.makedirs(OUT_DIR, exist_ok=True)
if not os.path.exists(URLS_FILE):
    open(URLS_FILE, "w", encoding="utf-8").write("# ссылки на новые видео, по одной на строку\n")
    raise SystemExit(f"Создан {URLS_FILE} - вставь туда ссылки и запусти снова")

urls = [u.strip() for u in open(URLS_FILE, encoding="utf-8")
        if u.strip() and not u.strip().startswith("#")]
old_ids = {os.path.splitext(f)[0] for f in os.listdir(OLD_DIR)} if os.path.isdir(OLD_DIR) else set()

for url in urls:
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    vid = m.group(1) if m else None
    if vid in old_ids:
        print(f"ПРОПУСК {url}: это видео уже среди старых 34 (оно в обучении)")
        continue
    if vid and os.path.exists(os.path.join(OUT_DIR, f"{vid}.wav")):
        print(f"уже скачано: {vid}")
        continue
    print(f"Скачиваю: {url}")
    r = subprocess.run(["yt-dlp", "--no-playlist", "-x", "--audio-format", "wav",
                        "--postprocessor-args", "-ar 16000 -ac 1",
                        "-o", os.path.join(OUT_DIR, "%(id)s.%(ext)s"), url])
    if r.returncode:
        print(f"  ОШИБКА на {url}")

files = [f for f in os.listdir(OUT_DIR) if f.endswith(".wav")]
total_sec = 0.0
try:
    import soundfile as sf
    total_sec = sum(sf.info(os.path.join(OUT_DIR, f)).duration for f in files)
except Exception:
    pass
print(f"\nВ {OUT_DIR}: {len(files)} файлов, {total_sec / 3600:.2f} ч")
