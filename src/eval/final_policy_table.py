"""
Итоговая таблица для выбора финальной настройки: модель + правило
срабатывания ("N окон подряд >= порога") + порог.

Для каждой модели и правила:
  1) по FPPH-потоку (CSV из realtime_fpph_test_dscnn.py) находим самый
     низкий порог, при котором ложных в час не больше цели (2 / 1 / 0.5);
  2) при этом пороге считаем recall на трёх наборах живых "Акылай"
     (test simonlob, твой голос, коллеги) по той же логике колонки.
Порог выбирается ТОЛЬКО по негативному потоку - живые голоса его не
подстраивают, поэтому recall честный.

Запуск (из корня проекта, ~3-5 мин):
    python src/eval/final_policy_table.py
Модели и их FPPH-CSV - в MODELS ниже (пропускаются, если CSV ещё нет).
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import LogMelspec, TaskConfig
from train_dscnn import DSCNN

MODELS = [  # (имя, чекпоинт, CSV с вероятностями FPPH-потока из realtime_fpph_test_dscnn.py)
    ("исходная DS-CNN", "models/akylai_dscnn.pth", "data/exports/realtime_fpph_probs_dscnn_base.csv"),
    ("финальная", "models/akylai_dscnn_final.pth", "data/exports/realtime_fpph_probs_dscnn_AL_e10.csv"),
]
STREAM_HOURS = 20.63  # длительность старых 34 видео
RULES = [1, 2, 3, 5]
FPPH_TARGETS = [2.0, 1.0, 0.5]
THRESHOLDS = np.r_[np.arange(0.50, 0.95, 0.01), np.arange(0.95, 0.9995, 0.001)]

RATE, CHUNK, WW_BUFFER_SIZE, THRESHOLD_VAD, HOLD_COUNT = 16000, 1280, 13, 0.7, 13
PAD_SEC, SNR_DB = 1.5, 30

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)


def runs_in_burst(above, burst):
    """Длина текущей серии подряд идущих окон >= порога, сбрасывается
    на новой вспышке гейта."""
    above = above.astype(np.int64)
    reset = (above == 0) | np.r_[True, burst[1:] != burst[:-1]]
    grp = np.cumsum(reset)
    c = np.cumsum(above)
    base = np.zeros(grp.max() + 2, dtype=np.int64)
    first = np.r_[True, grp[1:] != grp[:-1]]
    base[grp[first]] = (c - above)[first]
    return c - base[grp]


# ---------- живые позитивы: окна по логике колонки (один раз) ----------
def load(path):
    a, sr = sf.read(path, dtype="float32")
    a = a.mean(axis=1) if a.ndim > 1 else a
    assert sr == RATE, f"{path}: {sr}Hz"
    return a.astype(np.float32)


sets = {}
m = pd.read_csv("data/metadata/simonlob_wake_metadata.csv")
m = m[(m["split"] == "test") & (m["keep"] == True) & (m["label"] == 1)]
sets["simonlob"] = [os.path.join("data/processed/simonlob_wake_16k", f) for f in m["filename"]]
live = sorted(glob.glob("data/raw/live_bursts/*/*.wav"))
if live:
    sets["твой голос"] = live
if os.path.exists("data/metadata/colleagues_metadata.csv"):
    cm = pd.read_csv("data/metadata/colleagues_metadata.csv")
    sets["коллеги"] = [os.path.join("data/processed/colleagues_16k", f) for f in cm["filename"]]

print("Готовлю окна живых голосов (VAD)...")
vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
vad_model.eval()
rng = np.random.default_rng(0)
pad = np.zeros(int(PAD_SEC * RATE), dtype=np.float32)
prepared = {}
for name, paths in sets.items():
    W, clip, burst = [], [], []
    b = 0
    for k, p in enumerate(paths):
        a = load(p)
        s = np.concatenate([pad, a, pad])
        rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
        s = torch.from_numpy((s + rng.normal(0, rms * 10 ** (-SNR_DB / 20) + 1e-9, len(s))).astype(np.float32))
        vad_model.reset_states()
        counter, was_open = 0, False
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
                if not was_open:
                    b += 1
                W.append(s[(ci - WW_BUFFER_SIZE + 1) * CHUNK:(ci + 1) * CHUNK])
                clip.append(k)
                burst.append(b)
                was_open = True
            else:
                was_open = False
            if counter > 0:
                counter -= 1
    prepared[name] = (torch.stack(W), np.array(clip), np.array(burst), len(paths))
    print(f"  {name}: {len(paths)} 'Акылай', окон {len(W)}")


@torch.no_grad()
def predict(model, windows):
    out = []
    for i in range(0, len(windows), 256):
        w = windows[i:i + 256]
        e = torch.norm(w, dim=1, keepdim=True).clamp_min(1e-6)
        w = (config.target_energy / e * w).clamp(-1, 1)
        out.append(F.softmax(model(melspec(w)), dim=-1)[:, 1])
    return torch.cat(out).numpy()


rows = []
for mname, ckpt, fpph_csv in MODELS:
    if not (os.path.exists(ckpt) and os.path.exists(fpph_csv)):
        print(f"\n({mname}: нет {ckpt if not os.path.exists(ckpt) else fpph_csv} - пропускаю)")
        continue
    neg = pd.read_csv(fpph_csv).sort_values(["filename", "second"]).reset_index(drop=True)
    nb = ((neg["filename"] != neg["filename"].shift()) | (neg["second"].diff() > 0.12)).cumsum().to_numpy()
    npr = neg["probability"].to_numpy()

    model = DSCNN(config)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    pos = {name: (predict(model, W), clip, burst, n) for name, (W, clip, burst, n) in prepared.items()}

    for rule in RULES:
        for t in THRESHOLDS:
            fp = len(np.unique(nb[runs_in_burst(npr >= t, nb) >= rule])) / STREAM_HOURS
            rec = {}
            for name, (pp, clip, burst, n) in pos.items():
                hit = runs_in_burst(pp >= t, burst) >= rule
                rec[name] = len(np.unique(clip[hit])) / n
            rows.append({"model": mname, "rule": rule, "threshold": round(float(t), 3), "fpph": fp, **rec})

res = pd.DataFrame(rows)
res.to_csv("data/exports/final_policy_table.csv", index=False, encoding="utf-8")

set_names = list(prepared)
for target in FPPH_TARGETS:
    print(f"\n===== ложных в час (старые 34 видео) не больше {target} =====")
    print(f"{'модель':<16} {'правило':<10} {'порог':>6} {'FPPH':>6} | " + " | ".join(f"{s:>10}" for s in set_names))
    for mname in res["model"].unique():
        for rule in RULES:
            sub = res[(res["model"] == mname) & (res["rule"] == rule) & (res["fpph"] <= target)]
            if sub.empty:
                continue
            best = sub.sort_values("threshold").iloc[0]   # самый низкий допустимый порог = макс. recall
            rule_txt = "1 окно" if rule == 1 else f"{rule} подряд"
            print(f"{mname:<16} {rule_txt:<10} {best['threshold']:>6.3f} {best['fpph']:>6.2f} | "
                  + " | ".join(f"{best[s]:>10.1%}" for s in set_names))
print("\nВся сетка: data/exports/final_policy_table.csv")
