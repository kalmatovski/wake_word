"""
Обучение DS-CNN (Depthwise Separable CNN) для сравнения с текущей
CRNN-моделью на той же задаче ("Акылай").

Архитектура - DS-CNN-S из статьи Zhang et al. 2018,
"Hello Edge: Keyword Spotting on Microcontrollers"
(https://arxiv.org/abs/1711.07128) - то самое исследование, где
напрямую сравнивали разные архитектуры именно для wake word на
слабом железе, и DS-CNN показала точность выше, чем CRNN, при
похожем бюджете параметров.

Идея depthwise-separable свёртки: обычная свёртка сразу смешивает
все входные каналы и всю пространственную область - дорого. DS-conv
разбивает это на 2 дешёвых шага: (1) depthwise - свёртка отдельно по
каждому каналу, (2) pointwise (1x1) - лёгкое смешивание каналов.
Та же выразительность, в разы меньше умножений.

ВАЖНО: архитектура другая, чем в репозитории компании -> веса CRNN
(akylai_kws_trained.pth) сюда НЕ подходят, обучаем с нуля. Итоговая
модель будет несовместима с их инференс-кодом без доработки - это
сравнение/эксперимент, а не замена боевой модели.

Переиспользуем из train.py: TaskConfig, LogMelspec, WakeWordDataset
(вместе со всей аугментацией - спид-пертурбация, подмешивание шума),
evaluate() - чтобы сравнение было честным: те же данные, та же
аугментация, та же метрика, отличается только сама модель.

Запуск:
    python train_dscnn.py
"""

import json

import torch
from torch import nn
import torchaudio
from torch.utils.data import DataLoader

from train import (
    TaskConfig, LogMelspec, WakeWordDataset, evaluate,
    TRAIN_MANIFEST, VAL_MANIFEST, CLASS_WEIGHTS_JSON,
    SPECAUGMENT_FREQ_MASK_PARAM, SPECAUGMENT_TIME_MASK_PARAM,
)

BATCH_SIZE = 64
EPOCHS = 15            # с нуля, не дообучение - нужно больше эпох, чем для CRNN fine-tune
LR = 1e-3
WW_THRESHOLD = 0.95    # дефолт для сравнения; порог подберём отдельно через find_threshold-подобный sweep

CHECKPOINT_OUT = "models/akylai_dscnn.pth"

DSCNN_CHANNELS = 64
DSCNN_NUM_BLOCKS = 4


# =========================================================
# АРХИТЕКТУРА DS-CNN
# =========================================================
class DSConvBlock(nn.Module):
    """Один depthwise-separable блок: depthwise conv (по каналам
    отдельно) + pointwise 1x1 conv (смешивает каналы)."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size, padding=padding,
            groups=channels, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


class DSCNN(nn.Module):
    def __init__(self, config: TaskConfig, channels=DSCNN_CHANNELS, num_blocks=DSCNN_NUM_BLOCKS):
        super().__init__()
        # Первая свёртка - обычная (не depthwise), сразу поднимает
        # число каналов с 1 до `channels` и немного уменьшает
        # пространственный размер (stride=2) - как в оригинальной статье.
        self.initial = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(10, 4), stride=(2, 2), padding=(5, 2), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.ds_blocks = nn.Sequential(*[DSConvBlock(channels) for _ in range(num_blocks)])
        # Global average pooling - схлопывает оставшиеся частоту/время
        # в одно число на канал, поэтому точный размер входа (n_mels x T)
        # не важен, как и в CRNN с attention-пулингом по времени.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, config.num_classes)

    def forward(self, input):
        x = input.unsqueeze(dim=1)  # (B, 1, n_mels, T)
        x = self.initial(x)
        x = self.ds_blocks(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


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

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds)} сэмплов, Val: {len(val_ds)} сэмплов")

    model = DSCNN(config).to(device)
    print(f"Параметров в DS-CNN: {count_params(model):,}")
    print("(для сравнения: CRNN из train.py существенно легче по вычислениям "
          "за счёт GRU вместо свёрточного стека - точные числа параметров "
          "не всегда напрямую сравнимы, важнее итоговые метрики)")

    with open(CLASS_WEIGHTS_JSON, "r") as f:
        class_weights_dict = json.load(f)
    weight_tensor = torch.tensor(
        [class_weights_dict["0"], class_weights_dict["1"]], dtype=torch.float32
    ).to(device)
    print(f"Веса классов: {weight_tensor.tolist()}")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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
    print("Дальше: прогнать find_threshold-подобный sweep и FPPH-тест на этой")
    print("модели (понадобится небольшая адаптация скриптов под DSCNN) для")
    print("честного сравнения с CRNN.")


if __name__ == "__main__":
    main()
