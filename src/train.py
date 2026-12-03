"""
Обучение wake-word CRNN модели для слова "Акылай" с нуля.

Архитектура (TaskConfig, LogMelspec, Attention, CRNN) скопирована
1-в-1 из wake_model/model.py репозитория
simonlobgromov/Akylai_SS_GRun_client - чтобы итоговый state_dict
можно было подставить прямо вместо akylay_kws_V_1.pth без изменений
в их инференс-коде.

Аугментация (новое): без сбора новых записей повышаем устойчивость
модели за счёт искусственного разнообразия уже имеющихся данных:
  - speed perturbation (случайно чуть ускоряем/замедляем звук -
    меняет длительность/тайминг ударения, без новых записей)
  - подмешивание фонового шума из уже собранных YouTube-негативов
    (делает модель устойчивее к реальным условиям записи)
  - SpecAugment (time/frequency masking на мел-спектрограмме -
    стандартная регуляризация для аудио-классификаторов)
Всё это применяется только на train split, val остаётся чистым -
иначе оценка FAR/FRR перестанет отражать реальное качество.

Запуск:
    pip install torch torchaudio pandas soundfile numpy
    python train.py
"""

import os
import json
import random
import dataclasses
from typing import Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn
import torchaudio
from torch.utils.data import Dataset, DataLoader

# =========================================================
# АРХИТЕКТУРА — копия wake_model/model.py (не менять без причины!)
# =========================================================
@dataclasses.dataclass
class TaskConfig:
    target_energy: float = 7
    n_mels: int = 40
    cnn_out_channels: int = 8
    kernel_size: Tuple[int, int] = (5, 20)
    stride: Tuple[int, int] = (2, 8)
    hidden_size: int = 32
    gru_num_layers: int = 2
    bidirectional: bool = False
    num_classes: int = 2
    sample_rate: int = 16000
    device: torch.device = torch.device("cpu")


class LogMelspec:
    def __init__(self, config):
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=config.n_mels,
        ).to(config.device)

    def __call__(self, batch):
        return torch.log(self.melspec(batch).clamp_(min=1e-9, max=1e9))


class Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.energy = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, input):
        energy = self.energy(input)
        alpha = torch.softmax(energy, dim=-2)
        return (input * alpha).sum(dim=-2)


class CRNN(nn.Module):
    def __init__(self, config: TaskConfig):
        super().__init__()
        self.config = config

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1, out_channels=config.cnn_out_channels,
                kernel_size=config.kernel_size, stride=config.stride,
            ),
            nn.Flatten(start_dim=1, end_dim=2),
        )

        self.conv_out_frequency = (config.n_mels - config.kernel_size[0]) // \
            config.stride[0] + 1

        self.gru = nn.GRU(
            input_size=self.conv_out_frequency * config.cnn_out_channels,
            hidden_size=config.hidden_size,
            num_layers=config.gru_num_layers,
            dropout=0.1,
            bidirectional=config.bidirectional,
            batch_first=True,
        )

        self.attention = Attention(config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, input):
        input = input.unsqueeze(dim=1)
        conv_output = self.conv(input).transpose(-1, -2)
        gru_output, _ = self.gru(conv_output)
        context_vector = self.attention(gru_output)
        output = self.classifier(context_vector)
        return output


# =========================================================
# НАСТРОЙКИ ОБУЧЕНИЯ
# =========================================================
# Окно = 13 чанков по 1280 семплов, как в их app.py (WW_BUFFER_SIZE=13,
# CHUNK=1280) - то самое окно, которое реально видит модель на устройстве.
WINDOW_SAMPLES = 13 * 1280  # 16640 семплов = 1.04 сек при 16kHz

BATCH_SIZE = 64
EPOCHS = 8            # дообучение с чекпоинта - сходится быстрее, чем с нуля
LR = 3e-4             # меньше, чем при обучении с нуля (1e-3) - чтобы аккуратно
                      # поправить модель под хард-негативы, не "забыв" то, что
                      # она уже выучила про основной датасет (catastrophic forgetting)
WW_THRESHOLD = 0.95  # их дефолтный THRESHOLD_WW, используем для FAR/FRR

RESUME_FROM = "models/akylai_kws_trained.pth"  # если есть - дообучаем, а не с нуля

TRAIN_MANIFEST = "data/splits/train_manifest.csv"
VAL_MANIFEST = "data/splits/val_manifest.csv"
CLASS_WEIGHTS_JSON = "data/splits/class_weights.json"
CHECKPOINT_OUT = "models/akylai_kws_trained.pth"

# --- параметры аугментации (только train split) ---
SPEED_PERTURB_PROB = 0.3
SPEED_PERTURB_RANGE = (0.9, 1.1)   # +-10% скорости/тона, как в Kaldi speed perturbation
NOISE_MIX_PROB = 0.4
NOISE_SNR_DB_RANGE = (5, 20)       # ниже = больше шума подмешиваем
SPECAUGMENT_FREQ_MASK_PARAM = 8    # из 40 мел-полос
SPECAUGMENT_TIME_MASK_PARAM = 15   # из ~104 кадров в окне 1.04с


# =========================================================
# DATASET
# =========================================================
class WakeWordDataset(Dataset):
    """
    Каждый сэмпл приводится к фиксированной длине WINDOW_SAMPLES
    (как реальное окно на устройстве), затем энергетически
    нормализуется ТОЧНО так же, как в get_proba() из их model.py -
    иначе модель увидит на обучении другое распределение входа,
    чем на инференсе. Нормализация всегда применяется ПОСЛЕДНЕЙ,
    после всех аугментаций - чтобы итоговая энергия входа всё равно
    совпадала с тем, что видит инференс.
    """

    def __init__(self, manifest_csv, config, train=True):
        self.df = pd.read_csv(manifest_csv)
        self.config = config
        self.train = train
        # пул файлов-негативов для подмешивания шума (только для train -
        # на val аугментации не делаем, чтобы FAR/FRR остались честными)
        if self.train:
            self.neg_filepaths = self.df.loc[self.df["label"] == 0, "filepath"].tolist()
        else:
            self.neg_filepaths = []

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _load_raw(path):
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio

    @staticmethod
    def _crop_or_pad(audio, train):
        n = len(audio)
        if n >= WINDOW_SAMPLES:
            if train:
                start = random.randint(0, n - WINDOW_SAMPLES)
            else:
                start = (n - WINDOW_SAMPLES) // 2  # детерминированно для val
            audio = audio[start:start + WINDOW_SAMPLES]
        else:
            pad = WINDOW_SAMPLES - n
            if train:
                left = random.randint(0, pad)
            else:
                left = pad // 2
            right = pad - left
            audio = np.pad(audio, (left, right))
        return audio

    def _speed_perturb(self, audio):
        """Меняем скорость воспроизведения (а с ней и тон) на +-10% -
        классический приём аугментации речи (Kaldi 0.9/1.0/1.1), без
        записи новых данных даёт модели больше вариантов тайминга
        слова (в т.ч. позиции ударения).

        Линейная интерполяция вместо torchaudio.functional.resample:
        resample каждый раз заново строит sinc-фильтр под новую частоту,
        это на тысячах вызовов в эпоху превращается в минуты простоя.
        Для аугментации (не для финального качества звука) линейная
        интерполяция даёт тот же эффект растяжения/сжатия по времени
        на порядки быстрее."""
        factor = random.uniform(*SPEED_PERTURB_RANGE)
        n = len(audio)
        new_n = max(1, int(n / factor))
        tensor = torch.from_numpy(audio).float().view(1, 1, -1)
        tensor = torch.nn.functional.interpolate(
            tensor, size=new_n, mode="linear", align_corners=False
        )
        return tensor.view(-1).numpy()

    def _mix_noise(self, audio):
        """Подмешиваем случайный кусок уже собранного негатива
        (в т.ч. реальный фоновый шум с YouTube) на случайном SNR -
        учит модель не полагаться на идеально чистый TTS-звук."""
        noise_path = random.choice(self.neg_filepaths)
        noise = self._load_raw(noise_path)
        noise = self._crop_or_pad(noise, train=True)

        signal_power = np.mean(audio ** 2) + 1e-10
        noise_power = np.mean(noise ** 2) + 1e-10
        snr_db = random.uniform(*NOISE_SNR_DB_RANGE)
        target_noise_power = signal_power / (10 ** (snr_db / 10))
        noise = noise * np.sqrt(target_noise_power / noise_power)
        return audio + noise

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = self._load_raw(row["filepath"])

        if self.train and random.random() < SPEED_PERTURB_PROB:
            audio = self._speed_perturb(audio)

        audio = self._crop_or_pad(audio, self.train)

        if self.train and self.neg_filepaths and random.random() < NOISE_MIX_PROB:
            audio = self._mix_noise(audio)

        audio = torch.from_numpy(audio).float()

        # Энергетическая нормализация - 1-в-1 как в get_proba()
        energy = torch.norm(audio)
        if energy > 1e-8:
            alpha = self.config.target_energy / energy
            audio = (alpha * audio).clamp_(-1, 1)

        label = int(row["label"])
        return audio, label


# =========================================================
# ОЦЕНКА: FAR / FRR при рабочем пороге THRESHOLD_WW
# =========================================================
def evaluate(model, melspec, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for audio, labels in loader:
            audio = audio.to(device)
            mel = melspec(audio)
            logits = model(mel)
            probs = torch.softmax(logits, dim=-1)[:, 1]  # P(класс=wake)
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.tolist())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    preds = (all_probs >= WW_THRESHOLD).astype(int)

    pos_mask = all_labels == 1
    neg_mask = all_labels == 0

    # FRR: доля реальных позитивов, которые модель НЕ приняла за wake word
    frr = (preds[pos_mask] == 0).mean() if pos_mask.sum() > 0 else float("nan")
    # FAR: доля реальных негативов, которые модель ОШИБОЧНО приняла за wake word
    far = (preds[neg_mask] == 1).mean() if neg_mask.sum() > 0 else float("nan")

    accuracy = (preds == all_labels).mean()

    return {"accuracy": accuracy, "FAR": far, "FRR": frr}


# =========================================================
# ОБУЧЕНИЕ
# =========================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    config = TaskConfig(device=device)
    melspec = LogMelspec(config)

    train_ds = WakeWordDataset(TRAIN_MANIFEST, config, train=True)
    val_ds = WakeWordDataset(VAL_MANIFEST, config, train=False)

    # num_workers=0 - на Windows избегаем проблем с multiprocessing
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds)} сэмплов, Val: {len(val_ds)} сэмплов")
    print(
        f"Аугментация (train only): speed_perturb p={SPEED_PERTURB_PROB}, "
        f"noise_mix p={NOISE_MIX_PROB}, SpecAugment включён"
    )

    model = CRNN(config).to(device)

    if os.path.exists(RESUME_FROM):
        model.load_state_dict(torch.load(RESUME_FROM, map_location=device))
        print(f"Загружен чекпоинт для дообучения: {RESUME_FROM}")
    else:
        print("Чекпоинт не найден - обучаю с нуля")

    # Веса классов - компенсируем дисбаланс (считали в make_split.py)
    with open(CLASS_WEIGHTS_JSON, "r") as f:
        class_weights_dict = json.load(f)
    weight_tensor = torch.tensor(
        [class_weights_dict["0"], class_weights_dict["1"]], dtype=torch.float32
    ).to(device)
    print(f"Веса классов: {weight_tensor.tolist()}")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # SpecAugment - маскирование полос по частоте/времени на мел-спектрограмме,
    # применяется только на train (вызов класса сам рандомизирует маску каждый раз)
    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=SPECAUGMENT_FREQ_MASK_PARAM)
    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=SPECAUGMENT_TIME_MASK_PARAM)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for audio, labels in train_loader:
            audio = audio.to(device)
            labels = labels.to(device)

            mel = melspec(audio)
            mel = freq_mask(mel)
            mel = time_mask(mel)
            logits = model(mel)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches
        metrics = evaluate(model, melspec, val_loader, device)

        print(
            f"Эпоха {epoch}/{EPOCHS} | loss={avg_loss:.4f} | "
            f"val_acc={metrics['accuracy']:.4f} | "
            f"FAR={metrics['FAR']:.4f} | FRR={metrics['FRR']:.4f}"
        )

        if metrics["accuracy"] > best_val_acc:
            best_val_acc = metrics["accuracy"]
            torch.save(model.state_dict(), CHECKPOINT_OUT)
            print(f"  -> новый лучший чекпоинт сохранён: {CHECKPOINT_OUT}")

    print(f"\nГотово! Лучшая точность на val: {best_val_acc:.4f}")
    print(f"Веса сохранены в: {CHECKPOINT_OUT}")
    print("Этот файл можно подставить вместо wake_model/akylay_kws_V_1.pth")


if __name__ == "__main__":
    main()
