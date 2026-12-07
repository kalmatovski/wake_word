"""
Нарезает записи коллег (каждый сказал "Акылай" несколько раз подряд)
на отдельные произнесения.

Как ищем слова: огибающая громкости по 10мс, "речь" = громче фона на
порог; провалы короче MERGE_GAP_MS склеиваем (внутри "Акылай" есть
короткая пауза на смычке "к" - это не граница слов); куски короче
MIN_WORD_MS выкидываем как щелчки. Каждый кусок режем с запасом PAD_MS
по краям, но не дальше середины паузы до соседнего слова.

Вход:  data/raw/colleagues_16k/<Имя>.wav   (16 кГц моно, из m4a через ffmpeg)
Выход: data/processed/colleagues_16k/<Имя>_<N>.wav
       data/metadata/colleagues_metadata.csv
       data/exports/colleagues_cuts.png - спектрограммы с границами (для проверки)

Запуск (из корня проекта, torch не нужен):
    python src/data_prep/cut_colleagues.py
"""

import glob
import os

import numpy as np
import pandas as pd
import soundfile as sf

IN_DIR = "data/raw/colleagues_16k"
OUT_DIR = "data/processed/colleagues_16k"
META = "data/metadata/colleagues_metadata.csv"
PNG = "data/exports/colleagues_cuts.png"
FRAME_MS = 10
MERGE_GAP_MS = 160
MIN_WORD_MS = 200
PAD_MS = 150
N_WORDS = 3            # каждый сказал "Акылай" ровно 3 раза (проверено на слух)
# Ручные границы слов (секунды) там, где автоматика ошиблась - проверено на слух:
#   Самара: в первом авто-куске было 2 слова подряд, последний кусок - не "Акылай"
OVERRIDES = {
    "Самара": [(0.38, 1.05), (1.32, 1.70), (2.38, 2.64)],
}

if os.path.isdir(OUT_DIR) and os.listdir(OUT_DIR):
    k = 1
    while os.path.exists(f"{OUT_DIR}_old{k}"):
        k += 1
    os.rename(OUT_DIR, f"{OUT_DIR}_old{k}")   # прошлую нарезку не удаляем, а откладываем
os.makedirs(OUT_DIR, exist_ok=True)


def find_words(a, sr):
    fr = int(sr * FRAME_MS / 1000)
    n = len(a) // fr
    e = np.sqrt(np.mean(a[:n * fr].reshape(n, fr) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(e)
    db = np.convolve(db, np.ones(3) / 3, mode="same")
    floor, peak = np.percentile(db, 10), np.percentile(db, 99)
    thr = floor + max(12.0, 0.35 * (peak - floor))
    act = db > thr
    segs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and (s[0] - merged[-1][1]) * FRAME_MS < MERGE_GAP_MS:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    # Каждый сказал слово ровно N_WORDS раз, в ритме. Ищем N_WORDS самых
    # сильных "горбов" громкости (сглаживание 250мс склеивает слоги одного
    # слова в один горб; горбы не ближе 0.45с друг к другу), границы слов -
    # самые тихие места между соседними горбами, края - где речь кончается.
    smooth = np.convolve(10 ** (db / 10), np.ones(25) / 25, mode="same")
    order = np.argsort(smooth)[::-1]
    peaks = []
    for idx in order:
        if not act[max(0, idx - 5):idx + 6].any():
            continue
        if all(abs(idx - p) * FRAME_MS >= 450 for p in peaks):
            peaks.append(int(idx))
        if len(peaks) == N_WORDS:
            break
    peaks.sort()
    bounds = [int(peaks[k] + np.argmin(smooth[peaks[k]:peaks[k + 1]]))
              for k in range(len(peaks) - 1)]
    merged = []
    for k, pk in enumerate(peaks):
        lo = bounds[k - 1] if k > 0 else 0
        hi = bounds[k] if k < len(bounds) else n
        idx = np.where(act[lo:hi])[0]
        # речь внутри своего промежутка: от первого до последнего активного
        # кадра, но мелкий мусор далеко от горба (> 0.7с) не берём
        idx = idx[np.abs(idx + lo - pk) * FRAME_MS <= 700]
        if len(idx):
            merged.append([lo + int(idx[0]), lo + int(idx[-1]) + 1])
    words = [(s * FRAME_MS / 1000, e * FRAME_MS / 1000) for s, e in merged]
    return words, thr


rows, plots = [], []
for p in sorted(glob.glob(os.path.join(IN_DIR, "*.wav"))):
    name = os.path.splitext(os.path.basename(p))[0]
    a, sr = sf.read(p, dtype="float32")
    a = a.mean(axis=1) if a.ndim > 1 else a
    words, thr = find_words(a, sr)
    if name in OVERRIDES:
        words = OVERRIDES[name]
    dur = len(a) / sr
    cuts = []
    for k, (s, e) in enumerate(words):
        left = max(0.0, s - PAD_MS / 1000)
        right = min(dur, e + PAD_MS / 1000)
        if k > 0:
            left = max(left, (words[k - 1][1] + s) / 2)
        if k + 1 < len(words):
            right = min(right, (e + words[k + 1][0]) / 2)
        fn = f"{name}_{k + 1}.wav"
        sf.write(os.path.join(OUT_DIR, fn), a[int(left * sr):int(right * sr)], sr)
        cuts.append((left, right))
        rows.append({"filename": fn, "label": 1, "speaker": name,
                     "duration_ms": int((right - left) * 1000),
                     "word_ms": int((e - s) * 1000),
                     "src_start_s": round(left, 3), "src_end_s": round(right, 3)})
    plots.append((name, a, sr, words, cuts))
    print(f"{name:<10} {dur:4.1f}с -> {len(words)} слов: "
          + ", ".join(f"{s:.2f}-{e:.2f}" for s, e in words))

pd.DataFrame(rows).to_csv(META, index=False, encoding="utf-8")
print(f"\nВсего {len(rows)} клипов от {len(plots)} человек -> {OUT_DIR}/, {META}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    fig, ax = plt.subplots(len(plots), 1, figsize=(12, 1.9 * len(plots)))
    for k, (name, a, sr, words, cuts) in enumerate(plots):
        f, t, S = spectrogram(a, sr, nperseg=400, noverlap=240)
        ax[k].pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-110, vmax=-30, cmap="magma")
        for s, e in words:
            ax[k].axvspan(s, e, ymin=0.92, ymax=1.0, color="lime")
        for l, r in cuts:
            ax[k].axvline(l, color="cyan", lw=1)
            ax[k].axvline(r, color="cyan", lw=1, ls="--")
        ax[k].set_ylim(0, 6000)
        ax[k].set_xlim(0, 7)
        ax[k].set_yticks([])
        ax[k].set_ylabel(name, rotation=0, labelpad=35)
    ax[-1].set_xlabel("секунды (зелёное - найденное слово, голубое - границы нарезки)")
    plt.tight_layout()
    plt.savefig(PNG, dpi=70)
    print(f"Картинка для проверки: {PNG}")
except ImportError:
    print("(matplotlib нет - картинку пропускаю)")
