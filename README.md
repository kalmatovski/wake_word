# Akylai Wake Word Detection

Wake word detection for the Kyrgyz word **"Акылай"** — AkylAI
internship test assignment. Full methodology, results and lessons
learned: [`REPORT.md`](REPORT.md) (in Russian).

## Result

| | |
|---|---|
| Model | DS-CNN fine-tuned on real voices — `models/akylai_dscnn_final.pth` |
| Trigger rule | 5 consecutive 80 ms windows with probability ≥ 0.91 |
| False wakes | **1.07 / hour** on 10.2 h of unseen YouTube audio (0.97 / h on the 20.6 h tuning set) |
| Recall on real voices | **76.8%** across 164 held-out recordings (3 independent sets) |
| Added latency | +0.32 s (cost of the 5-window rule) |

For reference, the company's original CRNN gives ~23 false wakes per
hour at its default threshold (0.95, single window).

All numbers come from a simulation of the device loop (`app.py`):
Silero VAD gate, 1.04 s sliding window evaluated every 80 ms. Models
are compared at equal false-wake rate, with thresholds tuned on the
YouTube stream only.

## Project structure

```
giga/
├── README.md
├── REPORT.md
├── models/
│   ├── akylai_dscnn_final.pth    # final model
│   └── akylai_dscnn.pth          # stage-1 DS-CNN (synthetic data), start point of fine-tuning
├── src/
│   ├── model.py                  # inference: features, DS-CNN, WakeWordDetector (5 in a row >= 0.91)
│   ├── train.py                  # shared config, log-mel features, dataset & augmentation (+ CRNN)
│   ├── train_dscnn.py            # stage 1: DS-CNN from scratch
│   ├── train_realvoice_dscnn.py  # stage 2: fine-tuning on real voices
│   ├── data_prep/                # data collection, splits
│   └── eval/
│       ├── realtime_fpph_test_dscnn.py  # false wakes per hour, device-loop simulation
│       ├── realvoice_test.py            # recall on held-out real voices
│       ├── synthetic_test.py            # recall / false accepts on synthetic (TTS) val set
│       ├── live_test.py                 # live microphone test with the device logic
│       ├── sweep_checkpoints.py         # epoch selection at equal false-wake level
│       └── final_policy_table.py        # rule + threshold selection
└── data/
    ├── metadata/                 # per-source metadata (audio itself is not committed)
    ├── splits/                   # train/val manifests, real-voice fine-tuning split
    └── exports/                  # final result tables
```

## Using the model

```python
from model import WakeWordDetector

detector = WakeWordDetector("models/akylai_dscnn_final.pth")   # threshold 0.91, 5 windows
# every 80 ms, with the last 13 chunks x 1280 samples (16 kHz) in the buffer:
gate_open = vad_prob > THRESHOLD_VAD or speech_detected_counter > 0
if detector.update(torch.cat(buffer), gate_open):
    ...  # wake up
```

`python src/model.py` checks that the weights load and match the
training-time model.

### Evaluating on a benchmark (one recording at a time)

```python
from model import predict   # src/model.py

predict("clip.wav")
# -> {"detected": True, "max_proba": 0.994, "max_run": 9}
```

Any length, sample rate or channel count is accepted (converted to
16 kHz mono). The recording is processed exactly like on the device:
1.04 s window, 80 ms hop, trigger = 5 consecutive windows ≥ 0.91.
`use_vad=True` additionally applies the device's Silero VAD gate.
From the command line: `python src/model.py clip1.wav clip2.wav`.

Note: the weights are for the DS-CNN in `src/model.py`; they do not
load into the reference repo's CRNN class.

Integration into the device needs two changes: replace
`wake_model/model.py` with `src/model.py`, and call
`detector.update(...)` instead of the single-window threshold check in
`app.py`. DS-CNN is ~1.6x slower than the CRNN on a laptop CPU; the
80 ms real-time budget has not yet been verified on the device.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install torch torchaudio pandas numpy soundfile matplotlib scipy yt-dlp datasets pyaudio
```

## Reproducing

```
# 1. Data
python src\data_prep\download_hf_dataset.py
python src\data_prep\download_negatives.py
python src\data_prep\record_hard_negatives.py
python src\data_prep\process_friend_recordings.py
python src\data_prep\generate_tts_batch.py          # requires AKYLAI_API_KEY
python src\data_prep\import_aikol_dataset.py
python src\data_prep\make_split.py
python src\data_prep\cut_colleagues.py              # held-out test voices

# 2. Stage 1: DS-CNN from scratch (synthetic + negatives)
python src\train_dscnn.py

# 3. Stage 2: fine-tuning on real voices (simonlob), epoch 10 = final model
python src\train_realvoice_dscnn.py --mode A --epochs 15 --tag L
python src\eval\sweep_checkpoints.py

# 4. Evaluation
python src\eval\realtime_fpph_test_dscnn.py --tag AL_e10
python src\data_prep\download_fpph_videos.py        # unseen videos
python src\eval\realtime_fpph_test_dscnn.py --raw-dir data\raw\youtube_fpph_new --tag new_AL_e10
python src\eval\final_policy_table.py
python src\eval\realvoice_test.py models\akylai_dscnn_final.pth:0.91
```

Not committed (large or private): raw and processed audio, the
simonlob real-voice dataset, per-window probability CSVs.
