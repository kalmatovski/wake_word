"""
Живой тест нашей обученной wake-word модели через микрофон.
Логика 1-в-1 как в их wake_model/wake.py, только с нашим чекпоинтом.

Запуск:
    pip install pyaudio
    python live_test.py

Говори "Акылай" в микрофон и смотри на вероятность в терминале.
Ctrl+C для выхода.
"""

import torch
import torch.nn.functional as F
import pyaudio
from collections import deque

from train import TaskConfig, LogMelspec, CRNN

CHECKPOINT = "models/akylai_kws_trained.pth"

FORMAT = pyaudio.paFloat32
CHANNELS = 1
RATE = 16000
CHUNK = 1280
BUFFER_SIZE = 13      # 13*1280 = 16640 семплов = 1.04 сек, как на устройстве
THRESHOLD = 0.85      # их дефолтный THRESHOLD_WW
MIN_ENERGY = 0.4       # ниже этого - считаем "тишина", модель не вызываем.
                       # Без этого гейта energy-нормализация в get_proba()
                       # делит на почти нулевую энергию тишины/шума, сигнал
                       # взлетает и забивается в clamp(-1,1), превращаясь в
                       # артефакт, которого модель не видела на обучении -
                       # отсюда ложные срабатывания на тишине. На реальном
                       # устройстве эту роль играет отдельная VAD-модель
                       # (VAD_model/vad.py) - здесь это упрощённая имитация.

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = CRNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()


def get_proba(audio: torch.Tensor) -> float:
    """Та же логика, что get_proba() в их model.py."""
    energy = torch.norm(audio)
    alpha = config.target_energy / energy
    tensor_audio = (alpha * audio).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    prob_true = F.softmax(output, dim=-1).squeeze()[1].item()
    return prob_true


audio_api = pyaudio.PyAudio()
stream = audio_api.open(
    format=FORMAT, channels=CHANNELS, rate=RATE,
    input=True, frames_per_buffer=CHUNK,
)

print("Говори 'Акылай' в микрофон... (Ctrl+C для выхода)\n")

buffer = deque(maxlen=BUFFER_SIZE)
try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        chunk = torch.frombuffer(data, dtype=torch.float32)
        buffer.append(chunk)
        if len(buffer) < BUFFER_SIZE:
            continue

        waveform = torch.cat(tuple(buffer))
        energy = torch.norm(waveform).item()

        if energy < MIN_ENERGY:
            print(f"\rТишина (energy={energy:.2f})                                   ", end="")
            continue

        prob = get_proba(waveform)

        bar = "#" * int(prob * 40)
        print(f"\rВероятность: {prob:.3f} (energy={energy:.2f}) {bar:<40}", end="")

        if prob >= THRESHOLD:
            print(f"\n>>> АКЫЛАЙ ОБНАРУЖЕНА! (prob={prob:.3f}) <<<\n")
            buffer.clear()

except KeyboardInterrupt:
    print("\n\nОстановлено.")
finally:
    stream.stop_stream()
    stream.close()
    audio_api.terminate()
