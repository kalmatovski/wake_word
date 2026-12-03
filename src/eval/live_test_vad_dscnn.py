"""
Живой тест DS-CNN + debounce на реальном микрофоне - финальная
проверка перед тем, как менять рекомендацию в отчёте с CRNN на
DS-CNN. Всё, что мы видели до этого (FPPH, recall на val) - метрики
на записанном аудио; тут - то же самое, но вживую, как ты реально
будешь произносить слово.

Логика идентична live_test_vad.py (VAD ждёт завершённый речевой
сегмент), но вместо одной оценки на весь сегмент - скользящее окно
1.04с внутри сегмента + debounce (нужны 2 подряд идущих окна выше
порога), как в fpph_test_dscnn_debounce.py.

Запуск:
    python live_test_vad_dscnn.py

Говори "Акылай" с правильным (кыргызским) ударением на последний
слог, с короткой паузой после каждого произнесения.
"""

import torch
import torch.nn.functional as F
import pyaudio
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from train import TaskConfig, LogMelspec, WINDOW_SAMPLES
from train_dscnn import DSCNN

CHECKPOINT = "models/akylai_dscnn.pth"

RATE = 16000
CHUNK = 1280
THRESHOLD_WW = 0.85
SILENCE_GAP_MS = 300
MAX_BUFFER_SEC = 3.0
MIN_SEGMENT_MS = 200
HOP_SAMPLES = WINDOW_SAMPLES // 2

device = torch.device("cpu")
config = TaskConfig(device=device)
melspec = LogMelspec(config)

model = DSCNN(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

print("Загружаю Silero VAD...")
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False,
)
(get_speech_timestamps, _, _, _, _) = vad_utils


def get_proba(window: torch.Tensor) -> float:
    energy = torch.norm(window)
    if energy < 1e-6:
        return 0.0
    alpha = config.target_energy / energy
    tensor_audio = (alpha * window).clamp_(-1, 1)
    mel = melspec(tensor_audio.unsqueeze(dim=0))
    with torch.no_grad():
        output = model(mel)
    return F.softmax(output, dim=-1).squeeze()[1].item()


def window_probs(audio: torch.Tensor):
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        pad = WINDOW_SAMPLES - n
        left = pad // 2
        right = pad - left
        padded = F.pad(audio, (left, right))
        return [get_proba(padded)]

    probs = []
    start = 0
    while start + WINDOW_SAMPLES <= n:
        probs.append(get_proba(audio[start:start + WINDOW_SAMPLES]))
        start += HOP_SAMPLES
    if start - HOP_SAMPLES + WINDOW_SAMPLES < n:
        probs.append(get_proba(audio[n - WINDOW_SAMPLES:n]))
    return probs


def debounced_trigger(probs, threshold):
    if len(probs) == 1:
        return probs[0] >= threshold
    for i in range(len(probs) - 1):
        if probs[i] >= threshold and probs[i + 1] >= threshold:
            return True
    return False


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
                segment_audio = torch.from_numpy(ring_buffer[seg_start:seg_end])
                probs = window_probs(segment_audio)
                triggered = debounced_trigger(probs, THRESHOLD_WW)
                marker = ">>> АКЫЛАЙ! <<<" if triggered else ""
                probs_str = ", ".join(f"{p:.3f}" for p in probs)
                print(f"Сегмент {seg_len_ms:.0f}мс | окон={len(probs)} | вероятности=[{probs_str}] {marker}")

            last_processed_end = seg_end

except KeyboardInterrupt:
    print("\n\nОстановлено.")
finally:
    stream.stop_stream()
    stream.close()
    audio_api.terminate()
