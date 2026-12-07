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


if __name__ == "__main__":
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
