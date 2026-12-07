"""
Живой тест с микрофона — финальная модель и логика колонки (app.py):
чанки по 80 мс -> Silero VAD -> гейт (+1.04 с после речи) -> окно 1.04 с
каждые 80 мс -> WakeWordDetector из src/model.py (5 окон подряд >= 0.91).

На каждую фразу (вспышку гейта) печатает: сработало ли, максимальную
вероятность и сколько окон подряд было выше порога. В конце (Ctrl+C) —
итог сессии.

Запуск (из корня проекта):
    python src/eval/live_test.py
    python src/eval/live_test.py --threshold 0.87      # другой порог
    python src/eval/live_test.py --save far_2m         # + сохранить звук каждой фразы
Сохранённые фразы (data/raw/live_sessions/<имя>/) потом можно прогнать
через любую модель/порог без повторной записи - см. realvoice_test.py --dir.
Говори "Акылай" с паузой ~1.5 с, потом попробуй похожие слова и обычную речь.
"""

import argparse
import os
import sys
from collections import deque

import numpy as np
import pyaudio
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import WakeWordDetector, DEFAULT_WEIGHTS, THRESHOLD, CONSECUTIVE

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
parser.add_argument("--threshold", type=float, default=THRESHOLD)
parser.add_argument("--consecutive", type=int, default=CONSECUTIVE)
parser.add_argument("--save", default="", help="имя сессии: сохранить звук каждой фразы")
args = parser.parse_args()

RATE, CHUNK, WW_BUFFER_SIZE = 16000, 1280, 13
THRESHOLD_VAD, HOLD_COUNT = 0.7, 13
NUM_ITER_RESET_VAD = 10 * RATE // CHUNK

detector = WakeWordDetector(args.weights, threshold=args.threshold, consecutive=args.consecutive)
print("Загружаю Silero VAD...")
vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
vad_model.eval()

audio_api = pyaudio.PyAudio()
stream = audio_api.open(format=pyaudio.paFloat32, channels=1, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)
print(f"\nМодель: {args.weights}, правило: {args.consecutive} окон подряд >= {args.threshold}")
print("Слушаю. Ctrl+C - итог.\n")

buffer = deque(maxlen=WW_BUFFER_SIZE)
counter = 0
num_iter_reset_vad = NUM_ITER_RESET_VAD
in_burst = False
burst_probs, burst_fired = [], False
burst_audio = []
save_dir = os.path.join("data/raw/live_sessions", args.save) if args.save else ""
if save_dir:
    os.makedirs(save_dir, exist_ok=True)
    import soundfile as sf
n_bursts = n_fired = 0


def max_run(probs, t):
    best = cur = 0
    for p in probs:
        cur = cur + 1 if p >= t else 0
        best = max(best, cur)
    return best


def finish_burst():
    global n_bursts, n_fired
    n_bursts += 1
    n_fired += burst_fired
    mark = ">>> АКЫЛАЙ <<<" if burst_fired else "—"
    if save_dir:
        sf.write(os.path.join(save_dir, f"{n_bursts:03d}.wav"), torch.cat(burst_audio).numpy(), RATE)
    print(f"[{n_bursts:03d}] {mark:<15} max p={max(burst_probs):.3f}, "
          f"подряд >= {args.threshold}: {max_run(burst_probs, args.threshold)} (нужно {args.consecutive}), "
          f"окон {len(burst_probs)}")


try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        chunk = torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())
        buffer.append(chunk)
        if len(buffer) < WW_BUFFER_SIZE:
            continue
        with torch.no_grad():
            vad_prob = max(vad_model(chunk[s:s + 512].unsqueeze(0), RATE).item()
                           for s in range(0, CHUNK - 512 + 1, 512))
        gate_open = vad_prob > THRESHOLD_VAD or counter > 0
        if gate_open:
            num_iter_reset_vad = NUM_ITER_RESET_VAD
            if counter == 0:
                counter = HOLD_COUNT
            if not in_burst:
                in_burst, burst_probs, burst_fired = True, [], False
                burst_audio = list(buffer)
            else:
                burst_audio.append(chunk)
        elif in_burst:
            finish_burst()
            in_burst = False
        else:
            if num_iter_reset_vad < 0:
                num_iter_reset_vad = NUM_ITER_RESET_VAD
                vad_model.reset_states()
            else:
                num_iter_reset_vad -= 1

        if detector.update(torch.cat(tuple(buffer)), gate_open):
            burst_fired = True
        if gate_open:
            burst_probs.append(detector.last_proba)
        if counter > 0:
            counter -= 1

except KeyboardInterrupt:
    if in_burst and burst_probs:
        finish_burst()
    print(f"\nИтог: фраз {n_bursts}, срабатываний {n_fired}")
    if save_dir:
        print(f"Звук фраз сохранён в {save_dir}/")
finally:
    stream.stop_stream()
    stream.close()
    audio_api.terminate()
