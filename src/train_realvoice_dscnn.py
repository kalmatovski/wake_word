"""
Дообучение DS-CNN на живых голосах (+ синтетика и негативы), старт -
текущая models/akylai_dscnn.pth (живые голоса simonlob test 62%,
твой голос 80%, FPPH 13.5/ч при 0.95).

Два режима - чтобы честно измерить вклад аугментаций:
  --mode A : текущая аугментация (шум из YouTube SNR 5-20, speed perturb,
             SpecAugment, случайный кроп)
  --mode B : A + эхо комнаты (синтетический RIR, RT60 0.1-0.8с)
                + полосовой фильтр (разные микрофоны)
                + сжатие Opus/MP3/AAC (готовые копии, make_codec_copies.py)
                + шум SNR 0-30 дБ, половина - цветной синтетический шум
Громкость (random gain) не добавляем: get_proba сама выравнивает энергию
входа (alpha = 7/||audio||), модель громкость не видит.

Каждая эпоха = SAMPLES_PER_EPOCH случайных клипов из смеси:
  35% живые голоса (train_real), 20% TTS-позитивы, 15% хард-негативы,
  15% YouTube-негативы, 15% прочие негативы HF.
Аугментации случайные при каждом обращении - файлы не хранятся.

Проверка после каждой эпохи (и до обучения - эпоха 0):
  - val_real (207 живых клипов, НЕ test) по логике колонки: VAD-гейт,
    окно 1.04с, шаг 80мс, правило "1 окно >= порога"
  - FP-проба: ~3000 окон YouTube, которые обманывали прошлые модели
    (быстрая замена 22-минутного FPPH, только для сравнения эпох)
Чекпоинты: models/ft_dscnn_<mode>_e<N>.pth (существующие модели не трогаем).

Запуск (из корня проекта):
    python src/train_realvoice_dscnn.py --mode A
    python src/train_realvoice_dscnn.py --mode B
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import LogMelspec, TaskConfig, WINDOW_SAMPLES
from train_dscnn import DSCNN

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["A", "B"], required=True)
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--samples", type=int, default=16000, help="клипов за эпоху")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--init", default="models/akylai_dscnn.pth")
parser.add_argument("--tag", default="", help="суффикс имён чекпоинтов, чтобы не перезаписать прошлые")
args = parser.parse_args()

RATE, CHUNK, WW_BUFFER_SIZE, THRESHOLD_VAD, HOLD_COUNT = 16000, 1280, 13, 0.7, 13
BATCH_SIZE = 64
MIX = {"real": 0.35, "tts_pos": 0.20, "hard_neg": 0.15, "yt_neg": 0.15, "other_neg": 0.15}
EXPORTS = "data/exports"
# окна, на которых ошибались DS-CNN (старая и NEWDATA) и модель компании
PROBE_CSVS = [f"{EXPORTS}/realtime_fpph_probs_dscnn_base.csv", f"{EXPORTS}/realtime_fpph_probs_dscnn_newdata.csv",
              f"{EXPORTS}/realtime_fpph_probs_crnn_company.csv"]
RAW_YT = "data/raw/raw_youtube_audio"
LOG_CSV = f"data/exports/ft_dscnn_{args.mode}{args.tag}_log.csv"

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)


def norm(p):
    return str(p).replace("\\", "/")


def load(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    return a.astype(np.float32)


# ---------------- данные ----------------
real = pd.read_csv("data/splits/finetune_realvoice/train_real.csv")
m = pd.read_csv("data/splits/train_manifest.csv").drop_duplicates("filepath")
folder = m["filepath"].map(norm).str.split("/").str[-2]
groups = {
    "real": list(zip(real["filepath"], real["label"])),
    "tts_pos": [(p, 1) for p in m.loc[m["label"] == 1, "filepath"]],
    "hard_neg": [(p, 0) for p in m.loc[(m["label"] == 0) & (m["is_hard"] == True), "filepath"]],
    "yt_neg": [(p, 0) for p in m.loc[folder == "negatives_16k", "filepath"]],
    "other_neg": [(p, 0) for p in m.loc[(m["label"] == 0) & (m["is_hard"] != True)
                                        & (folder != "negatives_16k"), "filepath"]],
}
akneg_dir = "data/processed/akylai_negative_16k"
if os.path.isdir(akneg_dir):
    groups["hard_neg"] += [(os.path.join(akneg_dir, f), 0) for f in os.listdir(akneg_dir)]
noise_pool = [p for p, _ in groups["yt_neg"]]

codec = {}
if args.mode == "B":
    idx = "data/processed/codec_aug/index.csv"
    if os.path.exists(idx):
        codec = {norm(a): b for a, b in pd.read_csv(idx)[["filepath", "codec_path"]].values}
    else:
        print("ВНИМАНИЕ: нет сжатых копий (make_codec_copies.py) - режим B без аугментации сжатия")

print(f"Режим {args.mode}, старт: {args.init}, устройство: {device}")
for g, items in groups.items():
    print(f"  {g:<10} {len(items):>6} клипов, доля в эпохе {MIX[g]:.0%}")
print(f"  сжатых копий: {len(codec)}")


# ---------------- аугментации ----------------
def crop_or_pad(a):
    n = len(a)
    if n >= WINDOW_SAMPLES:
        s = random.randint(0, n - WINDOW_SAMPLES)
        return a[s:s + WINDOW_SAMPLES]
    pad = WINDOW_SAMPLES - n
    left = random.randint(0, pad)
    return np.pad(a, (left, pad - left))


def speed_perturb(a):
    f = random.uniform(0.9, 1.1)
    t = torch.from_numpy(a).view(1, 1, -1)
    return F.interpolate(t, size=max(1, int(len(a) / f)), mode="linear",
                         align_corners=False).view(-1).numpy()


def fft_conv(a, h):
    n = len(a) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, nfft) * np.fft.rfft(h, nfft), nfft)[:len(a)].astype(np.float32)


def room_reverb(a):
    """Синтетический RIR: прямой звук + экспоненциально затухающий шум."""
    rt60 = random.uniform(0.1, 0.8)
    n = int(min(rt60, 0.8) * RATE)
    t = np.arange(n) / RATE
    h = np.random.randn(n).astype(np.float32) * np.exp(-6.9 * t / rt60).astype(np.float32)
    pre = int(random.uniform(0.001, 0.02) * RATE)  # пауза до первых отражений
    h[:pre] = 0
    h *= random.uniform(0.2, 1.0) / (np.sqrt(np.sum(h ** 2)) + 1e-8)  # прямой/отражённый
    h[0] = 1.0
    return fft_conv(a, h)


def bandpass(a):
    """Случайная полоса пропускания + наклон АЧХ - разные микрофоны."""
    spec = np.fft.rfft(a)
    fr = np.fft.rfftfreq(len(a), 1 / RATE)
    lo, hi = random.uniform(50, 400), random.uniform(3000, 7800)
    gain = 1 / (1 + (lo / np.maximum(fr, 1)) ** 4) / (1 + (fr / hi) ** 4)
    gain *= (np.maximum(fr, 50) / 1000) ** random.uniform(-0.3, 0.3)
    return np.fft.irfft(spec * gain, len(a)).astype(np.float32)


def colored_noise(n):
    exp = random.choice([0.0, 1.0, 2.0])  # белый / розовый / коричневый
    spec = np.fft.rfft(np.random.randn(n))
    fr = np.maximum(np.fft.rfftfreq(n, 1 / RATE), 20)
    return np.fft.irfft(spec / fr ** (exp / 2), n).astype(np.float32)


def add_noise(a, snr_range, colored_share):
    if random.random() < colored_share:
        noise = colored_noise(len(a))
    else:
        noise = crop_or_pad(load(random.choice(noise_pool)))
    ps, pn = np.mean(a ** 2) + 1e-10, np.mean(noise ** 2) + 1e-10
    snr = random.uniform(*snr_range)
    return a + noise * np.sqrt(ps / (10 ** (snr / 10)) / pn)


class MixDataset(Dataset):
    def __len__(self):
        return args.samples

    def __getitem__(self, _):
        g = random.choices(list(MIX), weights=list(MIX.values()))[0]
        path, label = random.choice(groups[g])
        if args.mode == "B" and norm(path) in codec and random.random() < 0.3:
            path = codec[norm(path)]
        a = load(path)
        if random.random() < 0.3:
            a = speed_perturb(a)
        if args.mode == "B" and random.random() < 0.5:
            a = room_reverb(a)
        a = crop_or_pad(a)
        if args.mode == "A":
            if random.random() < 0.4:
                a = add_noise(a, (5, 20), colored_share=0.0)
        else:
            if random.random() < 0.6:
                a = add_noise(a, (0, 30), colored_share=0.5)
            if random.random() < 0.5:
                a = bandpass(a)
        x = torch.from_numpy(a.astype(np.float32))
        e = torch.norm(x)
        if e > 1e-8:
            x = (config.target_energy / e * x).clamp_(-1, 1)
        return x, int(label)


# ---------------- проверка: val_real по логике колонки ----------------
def normalize_batch(w):
    e = torch.norm(w, dim=1, keepdim=True).clamp_min(1e-6)
    return (config.target_energy / e * w).clamp(-1, 1)


@torch.no_grad()
def predict(model, windows):
    model.eval()
    out = []
    for i in range(0, len(windows), 256):
        w = normalize_batch(windows[i:i + 256].to(device))
        out.append(F.softmax(model(melspec(w)), dim=-1)[:, 1].cpu())
    return torch.cat(out).numpy()


print("\nГотовлю проверку: VAD по val_real...")
vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
vad_model.eval()
val = pd.read_csv("data/splits/finetune_realvoice/val_real.csv")
rng = np.random.default_rng(0)
pad = np.zeros(int(1.5 * RATE), dtype=np.float32)
val_windows, val_clip, val_burst = [], [], []
for ci_clip, (p, lab) in enumerate(zip(val["filepath"], val["label"])):
    a = load(p)
    s = np.concatenate([pad, a, pad])
    rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
    s = s + rng.normal(0, rms * 10 ** (-30 / 20) + 1e-9, len(s)).astype(np.float32)
    s = torch.from_numpy(s.astype(np.float32))
    vad_model.reset_states()
    counter, was_open, burst = 0, False, 0
    for ci in range(len(s) // CHUNK):
        chunk = s[ci * CHUNK:(ci + 1) * CHUNK]
        vp = max(vad_model(chunk[k:k + 512].unsqueeze(0), RATE).item()
                 for k in range(0, CHUNK - 512 + 1, 512))
        if ci + 1 < WW_BUFFER_SIZE:
            continue
        if vp > THRESHOLD_VAD or counter > 0:
            if counter == 0:
                counter = HOLD_COUNT
            if not was_open:
                burst += 1
            val_windows.append(s[(ci - WW_BUFFER_SIZE + 1) * CHUNK:(ci + 1) * CHUNK])
            val_clip.append(ci_clip)
            val_burst.append(burst)
            was_open = True
        else:
            was_open = False
        if counter > 0:
            counter -= 1
val_windows = torch.stack(val_windows)
val_clip = np.array(val_clip)
val_labels = val["label"].to_numpy()
print(f"  val_real: {len(val)} клипов ({val_labels.sum()} 'Акылай'), окон {len(val_windows)}")

# ---------------- проверка: FP-проба YouTube ----------------
probe = None
if all(os.path.exists(p) for p in PROBE_CSVS):
    base = pd.read_csv(PROBE_CSVS[0]).sort_values(["filename", "second"]).reset_index(drop=True)
    new = (base["filename"] != base["filename"].shift()) | (base["second"].diff() > 0.12)
    base["burst"] = new.cumsum()
    hard_mask = base["probability"] >= 0.9
    for k, extra in enumerate(PROBE_CSVS[1:]):
        other = pd.read_csv(extra).rename(columns={"probability": f"p{k}"})
        base = base.merge(other, on=["filename", "second"], how="left")
        hard_mask = hard_mask | (base[f"p{k}"] >= 0.9)
    hard_rows = base[hard_mask]
    if len(hard_rows) > 3000:
        hard_rows = hard_rows.sample(3000, random_state=0)
    hard_rows = hard_rows.sort_values(["filename", "second"])
    pw, pb = [], []
    for fn, grp in hard_rows.groupby("filename"):
        info = sf.info(os.path.join(RAW_YT, fn))
        for sec, b in zip(grp["second"], grp["burst"]):
            end = int(round((sec + 0.08) * RATE))
            w, _ = sf.read(os.path.join(RAW_YT, fn), start=end - WINDOW_SAMPLES, stop=end,
                           dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if len(w) == WINDOW_SAMPLES:
                pw.append(torch.from_numpy(w))
                pb.append(b)
    probe = (torch.stack(pw), np.array(pb))
    print(f"  FP-проба: {len(pw)} трудных окон YouTube из {len(set(pb))} вспышек")
else:
    print("  (нет CSV для FP-пробы в бэкапе - пропускаю)")


def evaluate(model):
    vp = predict(model, val_windows)
    res = {}
    for t in [0.9, 0.95]:
        fired = np.zeros(len(val), dtype=bool)
        np.logical_or.at(fired, val_clip[vp >= t], True)
        res[f"recall@{t}"] = fired[val_labels == 1].mean()
        res[f"FA@{t}"] = fired[val_labels == 0].mean()
    mx = np.zeros(len(val))
    np.maximum.at(mx, val_clip, vp)
    res["med_pos"] = float(np.median(mx[val_labels == 1]))
    res["med_neg"] = float(np.median(mx[val_labels == 0]))
    if probe is not None:
        pp = predict(model, probe[0])
        res["probe_bursts@0.95"] = len(np.unique(probe[1][pp >= 0.95]))
    return res


def show(epoch, loss, r):
    pr = f" | FP-проба: {r['probe_bursts@0.95']} вспышек" if "probe_bursts@0.95" in r else ""
    print(f"Эпоха {epoch} | loss={loss:.4f} | val_real recall@0.95={r['recall@0.95']:.1%} "
          f"FA@0.95={r['FA@0.95']:.1%} | recall@0.9={r['recall@0.9']:.1%} "
          f"FA@0.9={r['FA@0.9']:.1%} | медиана max p: Акылай {r['med_pos']:.3f}, "
          f"негативы {r['med_neg']:.3f}{pr}")


# ---------------- обучение ----------------
_clash = [f"models/ft_dscnn_{args.mode}{args.tag}_e{e}.pth" for e in range(1, args.epochs + 1)
          if os.path.exists(f"models/ft_dscnn_{args.mode}{args.tag}_e{e}.pth")]
if _clash:
    raise SystemExit(f"Уже есть {_clash[0]} - задай другой --tag, чтобы не перезаписать")
model = DSCNN(config).to(device)
model.load_state_dict(torch.load(args.init, map_location=device))
log = []
r0 = evaluate(model)
show(0, float("nan"), r0)
log.append({"epoch": 0, "loss": None, **r0})

loader = DataLoader(MixDataset(), batch_size=BATCH_SIZE, num_workers=0)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=8)
time_mask = torchaudio.transforms.TimeMasking(time_mask_param=15)

for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    model.train()
    total, nb = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mel = time_mask(freq_mask(melspec(x)))
        loss = criterion(model(mel), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        nb += 1
    r = evaluate(model)
    show(epoch, total / nb, r)
    ckpt = f"models/ft_dscnn_{args.mode}{args.tag}_e{epoch}.pth"
    torch.save(model.state_dict(), ckpt)
    print(f"  сохранено {ckpt} ({(time.time() - t0) / 60:.1f} мин)")
    log.append({"epoch": epoch, "loss": total / nb, **r})
    pd.DataFrame(log).to_csv(LOG_CSV, index=False)

print(f"\nЛог: {LOG_CSV}")
print("Выбираем эпоху по val_real (recall не ниже эпохи 0) и FP-пробе;")
print("Сравнение эпох при равном числе ложных: python src/eval/sweep_checkpoints.py")
