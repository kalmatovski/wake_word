"""
Честное сравнение чекпоинтов: у дообученных моделей другая "шкала"
уверенности, поэтому сравнивать их при одном пороге 0.95 нельзя.
Для каждой модели перебираем порог и смотрим recall на живых голосах
(val_real, логика колонки) при ОДИНАКОВОМ числе ложных вспышек
на FP-пробе (трудные окна YouTube).

Окна val_real и FP-пробы строятся один раз (VAD) и кэшируются в
data/exports/sweep_cache.pt - повторные запуски занимают секунды
на модель.

Запуск (из корня проекта):
    python src/eval/sweep_checkpoints.py            # akylai_dscnn.pth + все models/ft_dscnn_*.pth
    python src/eval/sweep_checkpoints.py models/ft_dscnn_A_e2.pth   # выбранные
DS-CNN или CRNN определяется по имени файла ("dscnn" в имени -> DS-CNN).
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import CRNN, LogMelspec, TaskConfig, WINDOW_SAMPLES
from train_dscnn import DSCNN

RATE, CHUNK, WW_BUFFER_SIZE, THRESHOLD_VAD, HOLD_COUNT = 16000, 1280, 13, 0.7, 13
CACHE = "data/exports/sweep_cache_dscnn.pt"
EXPORTS = "data/exports"
PROBE_CSVS = [f"{EXPORTS}/realtime_fpph_probs_dscnn_base.csv", f"{EXPORTS}/realtime_fpph_probs_dscnn_newdata.csv",
              f"{EXPORTS}/realtime_fpph_probs_crnn_company.csv"]
RAW_YT = "data/raw/raw_youtube_audio"
THRESHOLDS = np.r_[np.arange(0.30, 0.95, 0.01), np.arange(0.95, 0.9995, 0.001)]
FP_TARGETS = [200, 100, 50, 25, 10]

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)


def load(path):
    a, _ = sf.read(path, dtype="float32")
    return (a.mean(axis=1) if a.ndim > 1 else a).astype(np.float32)


def build_cache():
    print("Строю кэш окон (один раз, ~2-3 мин)...")
    vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
    vad_model.eval()
    val = pd.read_csv("data/splits/finetune_realvoice/val_real.csv")
    rng = np.random.default_rng(0)
    pad = np.zeros(int(1.5 * RATE), dtype=np.float32)
    W, clip = [], []
    for k, p in enumerate(val["filepath"]):
        a = load(p)
        s = np.concatenate([pad, a, pad])
        rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
        s = torch.from_numpy((s + rng.normal(0, rms * 10 ** (-30 / 20) + 1e-9, len(s))).astype(np.float32))
        vad_model.reset_states()
        counter = 0
        for ci in range(len(s) // CHUNK):
            chunk = s[ci * CHUNK:(ci + 1) * CHUNK]
            with torch.no_grad():
                vp = max(vad_model(chunk[j:j + 512].unsqueeze(0), RATE).item()
                         for j in range(0, CHUNK - 512 + 1, 512))
            if ci + 1 < WW_BUFFER_SIZE:
                continue
            if vp > THRESHOLD_VAD or counter > 0:
                if counter == 0:
                    counter = HOLD_COUNT
                W.append(s[(ci - WW_BUFFER_SIZE + 1) * CHUNK:(ci + 1) * CHUNK])
                clip.append(k)
            if counter > 0:
                counter -= 1

    base = pd.read_csv(PROBE_CSVS[0]).sort_values(["filename", "second"]).reset_index(drop=True)
    new = (base["filename"] != base["filename"].shift()) | (base["second"].diff() > 0.12)
    base["burst"] = new.cumsum()
    hard_mask = base["probability"] >= 0.9
    for k, extra in enumerate(PROBE_CSVS[1:]):
        other = pd.read_csv(extra).rename(columns={"probability": f"p{k}"})
        base = base.merge(other, on=["filename", "second"], how="left")
        hard_mask = hard_mask | (base[f"p{k}"] >= 0.9)
    hard = base[hard_mask]
    if len(hard) > 3000:
        hard = hard.sample(3000, random_state=0)
    PW, PB = [], []
    for fn, g in hard.sort_values(["filename", "second"]).groupby("filename"):
        for sec, b in zip(g["second"], g["burst"]):
            end = int(round((sec + 0.08) * RATE))
            w, _ = sf.read(os.path.join(RAW_YT, fn), start=end - WINDOW_SAMPLES, stop=end, dtype="float32")
            w = w.mean(axis=1) if w.ndim > 1 else w
            if len(w) == WINDOW_SAMPLES:
                PW.append(torch.from_numpy(w))
                PB.append(int(b))
    cache = {"val_w": torch.stack(W), "val_clip": torch.tensor(clip),
             "val_label": torch.tensor(val["label"].to_numpy()),
             "probe_w": torch.stack(PW), "probe_burst": torch.tensor(PB)}
    torch.save(cache, CACHE)
    return cache


cache = torch.load(CACHE) if os.path.exists(CACHE) else build_cache()
val_clip = cache["val_clip"].numpy()
val_label = cache["val_label"].numpy()
probe_burst = cache["probe_burst"].numpy()
n_val = len(val_label)
print(f"val_real: {n_val} клипов ({val_label.sum()} 'Акылай'), FP-проба: "
      f"{len(probe_burst)} окон / {len(set(probe_burst))} вспышек\n")


@torch.no_grad()
def predict(model, windows):
    out = []
    for i in range(0, len(windows), 256):
        w = windows[i:i + 256]
        e = torch.norm(w, dim=1, keepdim=True).clamp_min(1e-6)
        w = (config.target_energy / e * w).clamp(-1, 1)
        out.append(F.softmax(model(melspec(w)), dim=-1)[:, 1])
    return torch.cat(out).numpy()


ckpts = sys.argv[1:] or (["models/akylai_dscnn.pth"]
                         + sorted(glob.glob("models/ft_dscnn_*.pth")))
rows = []
hdr = f"{'модель':<34} | " + " | ".join(f"ложных <= {t}".ljust(19) for t in FP_TARGETS)
print(hdr)
print("-" * len(hdr))
for ck in ckpts:
    model = DSCNN(config) if "dscnn" in os.path.basename(ck) else CRNN(config)
    model.load_state_dict(torch.load(ck, map_location=device))
    model.eval()
    vmax = np.zeros(n_val)
    np.maximum.at(vmax, val_clip, predict(model, cache["val_w"]))
    pp = predict(model, cache["probe_w"])
    bmax = pd.Series(pp).groupby(probe_burst).max().to_numpy()
    curve = [(t, (vmax[val_label == 1] >= t).mean(), (vmax[val_label == 0] >= t).mean(),
              int((bmax >= t).sum())) for t in THRESHOLDS]
    cells = []
    for target in FP_TARGETS:
        ok = [c for c in curve if c[3] <= target]
        if not ok:
            cells.append("-".center(19))
            continue
        t, rec, fa, fp = max(ok, key=lambda c: (c[1], -c[3]))
        cells.append(f"{rec:5.1%} ({t:.3f})".ljust(19))
        rows.append((os.path.basename(ck), target, t, rec, fa, fp))
    print(f"{os.path.basename(ck):<34} | " + " | ".join(cells))

print("\nRecall на живых 'Акылай' (val_real) при числе ложных вспышек на FP-пробе не больше цели;")
print("в скобках - порог. Модель лучше, если в той же колонке recall выше.")
pd.DataFrame(rows, columns=["model", "fp_target", "threshold", "recall", "fa_val", "probe_fp"]).to_csv(
    "data/exports/sweep_checkpoints.csv", index=False)
