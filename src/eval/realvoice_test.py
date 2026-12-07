"""
Финальная проверка на ЖИВЫХ голосах (данные, не участвовавшие ни в
обучении, ни в выборе эпохи), логика колонки (app.py): клип вклеиваем
в поток 1.5с фона + клип + 1.5с фона, VAD-гейт, окно 1.04с, шаг 80мс,
правило "1 окно >= порога".

Наборы:
  simonlob test - 58 "Акылай" + 97 негативов, разные люди
  live          - записи с микрофона ноутбука (data/raw/live_bursts), только "Акылай"
  коллеги       - 9 новых людей по 3 "Акылай" (data/processed/colleagues_16k)

Модели передаются как путь[:порог]. Порог берём ЗАРАНЕЕ выбранный по
val_real + FP-пробе (sweep_checkpoints.py), а не подбираем на тесте -
иначе тест перестаёт быть честным. Для справки печатается и сетка порогов.

Запуск (из корня проекта):
    python src/eval/realvoice_test.py models/akylai_dscnn.pth:0.983 models/akylai_dscnn_final.pth:0.91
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
from train import CRNN, LogMelspec, TaskConfig
from train_dscnn import DSCNN

META = "data/metadata/simonlob_wake_metadata.csv"
AUDIO_DIR = "data/processed/simonlob_wake_16k"
LIVE_GLOB = "data/raw/live_bursts/*/*.wav"
RATE, CHUNK, WW_BUFFER_SIZE, THRESHOLD_VAD, HOLD_COUNT = 16000, 1280, 13, 0.7, 13
PAD_SEC, SNR_DB = 1.5, 30
GRID = [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]

args_in = sys.argv[1:]
extra_dirs = []
while "--dir" in args_in:  # --dir ПАПКА: доп. набор, все .wav в ней - "Акылай"
    k = args_in.index("--dir")
    extra_dirs.append(args_in[k + 1])
    del args_in[k:k + 2]
specs = args_in or ["models/akylai_dscnn_final.pth:0.91"]
models = []
for s in specs:
    path, _, thr = s.partition(":")
    models.append((path, float(thr) if thr else 0.95))

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)


def load(path):
    a, sr = sf.read(path, dtype="float32")
    a = a.mean(axis=1) if a.ndim > 1 else a
    assert sr == RATE, f"{path}: {sr}Hz"
    return a.astype(np.float32)


print("Загружаю Silero VAD...")
vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
vad_model.eval()

sets = {}
meta = pd.read_csv(META)
meta = meta[(meta["split"] == "test") & (meta["keep"] == True)]
sets["simonlob test"] = ([os.path.join(AUDIO_DIR, f) for f in meta["filename"]],
                         meta["label"].to_numpy())
live = sorted(glob.glob(LIVE_GLOB))
if live:
    sets["live (твой голос)"] = (live, np.ones(len(live), dtype=int))
for d in extra_dirs:
    files = sorted(glob.glob(os.path.join(d, "*.wav")))
    sets[os.path.basename(os.path.normpath(d))] = (files, np.ones(len(files), dtype=int))
COLL_META = "data/metadata/colleagues_metadata.csv"
if os.path.exists(COLL_META):
    cm = pd.read_csv(COLL_META)
    sets["коллеги (9 человек)"] = ([os.path.join("data/processed/colleagues_16k", f) for f in cm["filename"]],
                                   cm["label"].to_numpy())

rng = np.random.default_rng(0)
pad = np.zeros(int(PAD_SEC * RATE), dtype=np.float32)
prepared = {}
for name, (paths, labels) in sets.items():
    W, clip, n_no_gate = [], [], 0
    for k, p in enumerate(paths):
        a = load(p)
        s = np.concatenate([pad, a, pad])
        rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
        s = torch.from_numpy((s + rng.normal(0, rms * 10 ** (-SNR_DB / 20) + 1e-9, len(s))).astype(np.float32))
        vad_model.reset_states()
        counter, got = 0, False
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
                got = True
            if counter > 0:
                counter -= 1
        n_no_gate += not got
    prepared[name] = (torch.stack(W), np.array(clip), labels)
    print(f"{name}: {len(paths)} клипов ({labels.sum()} 'Акылай', {(labels == 0).sum()} негативов), "
          f"VAD не открыл гейт: {n_no_gate}")


@torch.no_grad()
def predict(model, windows):
    out = []
    for i in range(0, len(windows), 256):
        w = windows[i:i + 256]
        e = torch.norm(w, dim=1, keepdim=True).clamp_min(1e-6)
        w = (config.target_energy / e * w).clamp(-1, 1)
        out.append(F.softmax(model(melspec(w)), dim=-1)[:, 1])
    return torch.cat(out).numpy()


summary = []
per_clip = []
for path, thr in models:
    name = os.path.basename(path)
    model = DSCNN(config) if "dscnn" in name else CRNN(config)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    print(f"\n=== {name} (рабочий порог {thr}) ===")
    for set_name, (W, clip, labels) in prepared.items():
        vmax = np.zeros(len(labels))
        np.maximum.at(vmax, clip, predict(model, W))
        pos, neg = vmax[labels == 1], vmax[labels == 0]
        for fpath, lab, mx in zip(sets[set_name][0], labels, vmax):
            per_clip.append((name, set_name, os.path.basename(fpath), int(lab), float(mx)))
        rec, fa = (pos >= thr).mean(), (neg >= thr).mean() if len(neg) else float("nan")
        summary.append((name, thr, set_name, rec, fa))
        grid = "  ".join(f"{t}: {(pos >= t).mean():.0%}" + (f"/{(neg >= t).mean():.0%}" if len(neg) else "")
                         for t in GRID)
        print(f"  {set_name:<18} при {thr}: recall {rec:.1%}"
              + (f", ложные {fa:.1%}" if len(neg) else "")
              + f"\n    сетка (recall" + ("/ложные" if len(neg) else "") + f"): {grid}")

print("\nИТОГ при рабочих порогах:")
print(f"{'модель':<26} {'порог':>6} | " + " | ".join(f"{s:<26}" for s in prepared))
for path, thr in models:
    name = os.path.basename(path)
    cells = []
    for set_name in prepared:
        r = [x for x in summary if x[0] == name and x[2] == set_name][0]
        cells.append((f"recall {r[3]:.1%}" + (f", ложн. {r[4]:.1%}" if r[4] == r[4] else "")).ljust(26))
    print(f"{name:<26} {thr:>6} | " + " | ".join(cells))
pd.DataFrame(summary, columns=["model", "threshold", "set", "recall", "fa"]).to_csv(
    "data/exports/realvoice_final.csv", index=False)
pd.DataFrame(per_clip, columns=["model", "set", "file", "label", "max_prob"]).to_csv(
    "data/exports/realvoice_per_clip.csv", index=False, encoding="utf-8")
print("Вероятности по каждому клипу: data/exports/realvoice_per_clip.csv")
