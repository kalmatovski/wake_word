"""
Финальная модель распознавания слова «Акылай» — код для инференса.

Содержит всё, что нужно на устройстве, без кода обучения:
  - LogMelspec  — признаки (40 мел-полос, окно 25 мс, шаг 10 мс);
  - DSCNN       — архитектура (DS-CNN-S, Zhang et al. 2018 "Hello Edge");
  - get_proba   — вероятность «Акылай» для одного окна 1.04 с;
  - WakeWordDetector — правило срабатывания: 5 окон подряд >= 0.91.

Как встраивать в главный цикл колонки (app.py):
    detector = WakeWordDetector("models/akylai_dscnn_final.pth")
    ...каждые 80 мс, когда в буфере 13 чанков по 1280 семплов:
        gate_open = vad_prob > THRESHOLD_VAD or speech_detected_counter > 0
        if detector.update(torch.cat(buffer), gate_open):
            ...проснуться...
Детектор сам считает окна подряд и сбрасывает счёт, когда гейт VAD
закрывается.

Одна запись целиком (например, для бенчмарка):
    from model import predict
    predict("clip.wav")   # -> {"detected": True, "max_proba": 0.99, "max_run": 9}
или из командной строки: python src/model.py clip1.wav clip2.wav

Проверка (из корня проекта): python src/model.py
"""

import os
import sys

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 13 * 1280      # 1.04 с — буфер колонки (13 чанков по 80 мс)
N_MELS = 40
TARGET_ENERGY = 7.0             # нормализация громкости, как в коде колонки
THRESHOLD = 0.91
CONSECUTIVE = 5                 # окон подряд (5 x 80 мс)
DEFAULT_WEIGHTS = "models/akylai_dscnn_final.pth"


class LogMelspec:
    def __init__(self, device="cpu"):
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=400, win_length=400,
            hop_length=160, n_mels=N_MELS,
        ).to(device)

    def __call__(self, batch):
        return torch.log(self.melspec(batch).clamp_(min=1e-9, max=1e9))


class DSConvBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                                   groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        return self.relu(self.bn2(self.pointwise(x)))


class DSCNN(nn.Module):
    def __init__(self, channels=64, num_blocks=4, num_classes=2):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(10, 4), stride=(2, 2), padding=(5, 2), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.ds_blocks = nn.Sequential(*[DSConvBlock(channels) for _ in range(num_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, mel):                      # mel: (B, n_mels, T)
        x = self.initial(mel.unsqueeze(1))
        x = self.ds_blocks(x)
        return self.classifier(self.pool(x).flatten(1))


def load_model(weights=DEFAULT_WEIGHTS, device="cpu"):
    model = DSCNN().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    return model.eval()


@torch.no_grad()
def get_proba(model, melspec, window):
    """Вероятность «Акылай» для окна из WINDOW_SAMPLES семплов (float, 16 кГц)."""
    energy = torch.norm(window)
    if energy < 1e-6:
        return 0.0
    x = (TARGET_ENERGY / energy * window).clamp(-1, 1)
    return F.softmax(model(melspec(x.unsqueeze(0))), dim=-1)[0, 1].item()


class WakeWordDetector:
    """Срабатывание: CONSECUTIVE окон подряд с вероятностью >= THRESHOLD,
    пока открыт гейт VAD. Окна приходят каждые 80 мс."""

    def __init__(self, weights=DEFAULT_WEIGHTS, threshold=THRESHOLD,
                 consecutive=CONSECUTIVE, device="cpu"):
        self.model = load_model(weights, device)
        self.melspec = LogMelspec(device)
        self.threshold = threshold
        self.consecutive = consecutive
        self.count = 0
        self.last_proba = 0.0

    def reset(self):
        self.count = 0

    def update(self, window, gate_open=True):
        """window — последние 1.04 с звука; gate_open — идёт ли речь по VAD.
        Возвращает True в момент срабатывания."""
        if not gate_open:
            self.count = 0
            return False
        self.last_proba = get_proba(self.model, self.melspec, window)
        self.count = self.count + 1 if self.last_proba >= self.threshold else 0
        if self.count >= self.consecutive:
            self.count = 0
            return True
        return False


CHUNK = 1280                     # шаг окна: 80 мс
_cache = {}


@torch.no_grad()
def predict(audio, sample_rate=SAMPLE_RATE, weights=DEFAULT_WEIGHTS,
            threshold=THRESHOLD, consecutive=CONSECUTIVE, use_vad=False):
    """Одна запись любой длины -> есть ли в ней «Акылай».

    audio — путь к аудиофайлу или массив/тензор семплов (моно или стерео,
    любая частота дискретизации — приводится к 16 кГц моно).
    Запись прогоняется так же, как на колонке: окно 1.04 с сдвигается
    каждые 80 мс, срабатывание — `consecutive` окон подряд >= `threshold`.
    use_vad=True — дополнительно пропускать только окна, где Silero VAD
    слышит речь (как гейт на колонке; первый запуск скачает модель VAD).

    Возвращает dict: detected (bool), max_proba (float), max_run (int —
    сколько окон подряд было выше порога).
    """
    if isinstance(audio, str):
        import soundfile as sf
        data, sample_rate = sf.read(audio, dtype="float32", always_2d=True)
        audio = torch.from_numpy(data.mean(axis=1))
    audio = torch.as_tensor(audio, dtype=torch.float32)
    if audio.ndim > 1:
        audio = audio.mean(dim=-1 if audio.shape[-1] <= 8 else 0)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sample_rate, SAMPLE_RATE)

    if weights not in _cache:
        _cache[weights] = load_model(weights)
    model = _cache[weights]
    if "melspec" not in _cache:
        _cache["melspec"] = LogMelspec()
    melspec = _cache["melspec"]

    # тишина по краям: слово целиком проходит через окно, как в потоке
    pad = torch.zeros(WINDOW_SAMPLES)
    x = torch.cat([pad, audio, pad])
    starts = list(range(0, len(x) - WINDOW_SAMPLES + 1, CHUNK))
    windows = torch.stack([x[s:s + WINDOW_SAMPLES] for s in starts])

    keep = torch.ones(len(starts), dtype=torch.bool)
    if use_vad:
        if "vad" not in _cache:
            _cache["vad"], _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
        vad = _cache["vad"]
        vad.reset_states()
        speech = []
        for s in range(0, len(x) - CHUNK + 1, CHUNK):
            chunk = x[s:s + CHUNK]
            speech.append(max(vad(chunk[k:k + 512].unsqueeze(0), SAMPLE_RATE).item()
                              for k in range(0, CHUNK - 512 + 1, 512)) > 0.7)
        hold, gate = 0, []
        for sp in speech:  # гейт: речь + ещё 13 чанков (1.04 с) после неё
            hold = 13 if sp else max(0, hold - 1)
            gate.append(sp or hold > 0)
        keep = torch.tensor([gate[(s + WINDOW_SAMPLES) // CHUNK - 1] for s in starts])

    probs = torch.zeros(len(starts))
    for i in range(0, len(windows), 256):
        w = windows[i:i + 256]
        e = torch.norm(w, dim=1, keepdim=True)
        w = (TARGET_ENERGY / e.clamp_min(1e-6) * w).clamp(-1, 1)
        p = F.softmax(model(melspec(w)), dim=-1)[:, 1]
        probs[i:i + 256] = torch.where(e.squeeze(1) < 1e-6, torch.zeros_like(p), p)
    probs[~keep] = 0.0

    run = best = 0
    for p in probs.tolist():
        run = run + 1 if p >= threshold else 0
        best = max(best, run)
    return {"detected": best >= consecutive, "max_proba": float(probs.max()), "max_run": best}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # python src/model.py file1.wav file2.wav ...
        for path in sys.argv[1:]:
            r = predict(path)
            print(f"{'АКЫЛАЙ' if r['detected'] else '—':<7} max p={r['max_proba']:.3f} "
                  f"подряд={r['max_run']}  {path}")
        sys.exit(0)
    # Самопроверка: веса загружаются в эту архитектуру без расхождений,
    # и ответы совпадают с моделью из кода обучения.
    model = load_model()
    print(f"Веса загружены: {DEFAULT_WEIGHTS}, параметров: {sum(p.numel() for p in model.parameters()):,}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train import TaskConfig, LogMelspec as TrainLogMel
    from train_dscnn import DSCNN as TrainDSCNN
    ref = TrainDSCNN(TaskConfig())
    ref.load_state_dict(torch.load(DEFAULT_WEIGHTS, map_location="cpu"))
    ref.eval()
    torch.manual_seed(0)
    windows = torch.randn(4, WINDOW_SAMPLES) * 0.05
    ours = [get_proba(model, LogMelspec(), w) for w in windows]
    with torch.no_grad():
        theirs = []
        for w in windows:
            x = (TARGET_ENERGY / torch.norm(w) * w).clamp(-1, 1)
            theirs.append(F.softmax(ref(TrainLogMel(TaskConfig())(x.unsqueeze(0))), dim=-1)[0, 1].item())
    diff = max(abs(a - b) for a, b in zip(ours, theirs))
    print(f"Расхождение с моделью из train_dscnn.py: {diff:.2e}", "(OK)" if diff < 1e-5 else "(ОШИБКА)")
