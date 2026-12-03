"""
Прогоняет ОРИГИНАЛЬНЫЙ чекпоинт AkylAI (akylay_kws_V_1_original.pth)
через наш val_manifest.csv - чтобы сравнить FAR/FRR "было vs стало"
на одних и тех же данных.

Важно: оригинальная модель НЕ видела наш датасет при обучении, так что
это не совсем честный бенчмарк в одну сторону (она может ошибаться на
наших данных просто потому что не видела наших голосов/негативов) -
но зато показывает, насколько их модель вообще обобщается на новый
набор данных, и даёт точку отсчёта, что значит "лучше" в абсолютных цифрах.

Запуск:
    python eval_baseline.py
"""

import torch
from train import TaskConfig, LogMelspec, CRNN, WakeWordDataset, evaluate, VAL_MANIFEST
from torch.utils.data import DataLoader

ORIGINAL_CHECKPOINT = "models/akylay_kws_V_1_original.pth"

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = CRNN(config).to(device)
state_dict = torch.load(ORIGINAL_CHECKPOINT, map_location=device)
model.load_state_dict(state_dict)

val_ds = WakeWordDataset(VAL_MANIFEST, config, train=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

print(f"Оцениваю оригинальную модель AkylAI на {len(val_ds)}val-сэмплах...")
metrics = evaluate(model, melspec, val_loader, device)

print(f"\nРезультаты ОРИГИНАЛЬНОЙ модели (akylay_kws_V_1.pth) на нашем val-сете:")
print(f"  accuracy = {metrics['accuracy']:.4f}")
print(f"  FAR      = {metrics['FAR']:.4f}")
print(f"  FRR      = {metrics['FRR']:.4f}")
print(f"\nДля сравнения - наша обученная модель (akylai_kws_trained.pth) на том же val-сете:")
print(f"  см. последнюю строку с 'новый лучший чекпоинт сохранён' в выводе train.py")
