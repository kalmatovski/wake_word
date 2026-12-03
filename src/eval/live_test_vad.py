"""
Живой тест с VAD-гейтингом - проверка гипотезы про выравнивание окна.

В отличие от live_test.py (слепое скользящее окно 1.04с, может
поймать слово частично в произвольный момент), здесь ждём, пока VAD
не зафиксирует ЗАВЕРШЁННЫЙ речевой сегмент (речь началась и
закончилась - после неё пошла тишина), и подаём модели РОВНО этот
сегмент целиком, какой бы длины он ни был.

Если "Акылай" с правильным (естественным) произношением начинает
срабатывать стабильнее здесь, чем в live_test.py - подтверждаем, что
проблема была в выравнивании тестового скрипта, а не в модели/данных.

Запуск:
    python live_test_vad.py

Говори "Акылай" и делай короткую паузу после каждого произнесения,
чтобы VAD понял, что сегмент закончился.
"""

import torch
import torch.nn.functional as F
import pyaudio
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, CRNN

CHECKPOINT = "models/akylai_kws_trained.pth"

RATE = 16000
CHUNK = 1280            # 80мс
THRESHOLD_WW = 0.85     # их дефолтный THRESHOLD_WW
SILENCE_GAP_MS = 300    # тишины после речи, чтобы считать сегмент завершённым
MAX_BUFFER_SEC = 3.0    # кольцевой буфер
MIN_SEGMENT_MS = 200    # короче - считаем шумом/мусором

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = CRNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

print("Загружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False,
)
(get_speech_timestamps, _, _, _, _) = vad_utils


def get_proba(audio: torch.Tensor) -> float:
    energy = torch.norm(audio)
    if energy < 1e-6:
        return 0.0
    alpha = config.target_energy / energy
    tensor_audio = (alpha * audio).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    return F.softmax(output, dim=-1).squeeze()[1].item()


audio_api = pyaudio.PyAudio()
stream = audio_api.open(
    format=pyaudio.paFloat32, channels=1, rate=RATE,
    input=True, frames_per_buffer=CHUNK,
)

print("Говори 'Акылай' в микрофон, с короткой паузой после каждого раза.")
print("(Ctrl+C для выхода)\n")

ring_buffer = np.zeros(0, dtype=np.float32)
max_samples = int(MAX_BUFFER_SEC * RATE)
last_processed_end = 0

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        chunk = np.frombuffer(data, dtype=np.float32).copy()
        ring_buffer = np.concatenate([ring_buffer, chunk])

        if len(ring_buffer) > max_samples:
            trim = len(ring_buffer) - max_samples
            ring_buffer = ring_buffer[trim:]
            last_processed_end = max(0, last_processed_end - trim)

        if len(ring_buffer) < RATE * 0.3:
            continue

        timestamps = get_speech_timestamps(
            torch.from_numpy(ring_buffer), vad_model, sampling_rate=RATE,
        )
        if not timestamps:
            continue

        last_seg = timestamps[-1]
        seg_end = last_seg["end"]
        gap_samples = len(ring_buffer) - seg_end

        if gap_samples >= int(SILENCE_GAP_MS / 1000 * RATE) and seg_end > last_processed_end:
            seg_start = last_seg["start"]
            seg_len_ms = (seg_end - seg_start) / RATE * 1000

            if seg_len_ms >= MIN_SEGMENT_MS:
                segment_audio = ring_buffer[seg_start:seg_end]
                prob = get_proba(torch.from_numpy(segment_audio))
                marker = ">>> АКЫЛАЙ! <<<" if prob >= THRESHOLD_WW else ""
                print(f"Сегмент {seg_len_ms:.0f}мс | вероятность={prob:.3f} {marker}")

            last_processed_end = seg_end

except KeyboardInterrupt:
    print("\n\nОстановлено.")
finally:
    stream.stop_stream()
    stream.close()
    audio_api.terminate()
