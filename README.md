# Akylai Wake Word Detection

Wake word detection for the Kyrgyz word **"Акылай"** — AkylAI
internship test assignment. See [`REPORT.md`](REPORT.md) for full
methodology and results.

## Result summary

| | CRNN (fallback) | **DS-CNN + debounce (final)** |
|---|---|---|
| Threshold | 0.85 | 0.85 |
| FAR / FRR / Recall | 1.67% / 2.13% / 97.87% | **1.21% / 1.77% / 98.23%** |
| FPPH (20.6h real audio) | 1.45 | **0.44** |
| Recall / FAR under noise (SNR 10/5/0dB avg) | — | 73.35% / 1.45% |
| Company inference compatibility | Drop-in `state_dict` swap | Requires sliding-window + debounce logic |

DS-CNN + debounce is the recommended final model. CRNN is kept as a
fallback — it's a drop-in replacement for the reference repo's
checkpoint with no inference code changes, while DS-CNN requires the
device to run a sliding 1.04s window over each VAD-gated segment and
require 2 consecutive overlapping windows above threshold (not a
single whole-segment inference call).

## Project structure

```
giga/
├── REPORT.md
├── src/
│   ├── data_prep/              # data collection & preparation pipeline
│   │   ├── download_hf_dataset.py
│   │   ├── download_negatives.py
│   │   ├── record_hard_negatives.py
│   │   ├── process_friend_recordings.py
│   │   ├── generate_tts_batch.py
│   │   ├── import_aikol_dataset.py
│   │   ├── export_*_parquet.py
│   │   ├── audit_stress_pattern.py / audit_stress_by_source.py
│   │   ├── make_split.py       # merges all sources -> train/val manifests
│   │   └── check_balance.py
│   ├── train.py                 # CRNN (architecture, dataset, augmentation, training)
│   ├── train_dscnn.py           # DS-CNN architecture + training (reuses train.py's dataset)
│   ├── eval/                     # evaluation/testing scripts (run from project root)
│   │   ├── find_threshold.py        # CRNN FAR/FRR/Recall sweep
│   │   ├── live_test_vad.py         # CRNN VAD-gated live test
│   │   ├── live_test_vad_dscnn.py   # DS-CNN VAD-gated + windowed debounce live test
│   │   ├── fpph_test.py             # CRNN FPPH on long real audio
│   │   ├── fpph_test_dscnn_debounce.py   # DS-CNN FPPH, sliding window + debounce (final method)
│   │   ├── recall_debounce_test_dscnn.py # DS-CNN recall with debounce, variable-length positives
│   │   ├── far_debounce_test_dscnn.py    # DS-CNN FAR with debounce, variable-length negatives
│   │   ├── noise_robustness_test_dscnn.py # DS-CNN recall/FAR under controlled SNR (10/5/0dB)
│   │   ├── recompute_fpph.py        # re-derive FPPH at other thresholds from saved results
│   │   └── extract_clips.py         # extracts audio around suspicious FPPH hits for manual review
│   └── _archive/                 # superseded scripts, kept for the experiment trail (see below)
│       ├── eval_baseline.py           # one-off baseline check, pre-training
│       ├── find_threshold_dscnn.py    # DS-CNN sweep without debounce - superseded
│       ├── fpph_test_dscnn.py         # DS-CNN FPPH, whole-segment - superseded by debounce version
│       ├── fpph_test_dscnn_windowed.py # DS-CNN FPPH, max-over-windows - failed experiment (made FPPH worse)
│       └── live_test.py               # CRNN blind sliding-window test - superseded by live_test_vad.py
├── data/
│   ├── raw/                     # not committed (see .gitignore)
│   ├── processed/                # not committed
│   ├── metadata/                 # committed
│   ├── splits/                   # committed (train/val manifests + class weights)
│   └── exports/                  # fpph_results*.csv, audit results (committed; parquet excluded)
└── models/
    ├── akylai_kws_trained.pth                     # CRNN final
    ├── akylai_kws_trained_before_augmentation.pth  # CRNN pre-augmentation checkpoint
    ├── akylay_kws_V_1_original.pth                 # original company baseline
    └── akylai_dscnn.pth                            # DS-CNN final (recommended)
```

`src/_archive/` holds scripts from earlier iterations that are no
longer the active path but document the debugging/experiment trail
(e.g. the failed max-over-windows attempt before debounce). Not
needed to reproduce the final result.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install torch torchaudio pandas soundfile numpy scikit-learn datasets yt-dlp pyaudio
```

## Reproducing the pipeline

```
# 1. Collect data
python src\data_prep\download_hf_dataset.py
python src\data_prep\download_negatives.py
python src\data_prep\record_hard_negatives.py
python src\data_prep\process_friend_recordings.py
python src\data_prep\generate_tts_batch.py          # requires AKYLAI_API_KEY
python src\data_prep\import_aikol_dataset.py

# 2. Build train/val manifests (re-run after ANY data change)
python src\data_prep\make_split.py

# 3a. Train CRNN (resumes/fine-tunes from models/akylai_kws_trained.pth if present)
python src\train.py
python src\eval\find_threshold.py
python src\eval\live_test_vad.py
python src\eval\fpph_test.py

# 3b. Train DS-CNN (from scratch, reuses the same manifests)
python src\train_dscnn.py
python src\eval\fpph_test_dscnn_debounce.py       # FPPH with the sliding-window + debounce method
python src\eval\recall_debounce_test_dscnn.py     # recall sanity check, variable-length positives
python src\eval\far_debounce_test_dscnn.py        # FAR sanity check, variable-length negatives
python src\eval\noise_robustness_test_dscnn.py    # controlled-SNR robustness (10/5/0dB)
python src\eval\live_test_vad_dscnn.py            # live mic test
```

## Using the model

**DS-CNN + debounce (recommended):** load `models/akylai_dscnn.pth`
into the `DSCNN` class (`src/train_dscnn.py`). At inference, for each
VAD-detected speech segment, slide a 1.04s window (16640 samples,
50% hop) across it; trigger only if 2 consecutive overlapping windows
both score ≥ 0.85. See `src/eval/live_test_vad_dscnn.py` for the
reference implementation.

**CRNN (fallback):** load `models/akylai_kws_trained.pth` into the
`CRNN` class (`src/train.py`) — drop-in replacement for the reference
repo's `akylay_kws_V_1.pth`. Set the threshold to 0.85 (not the
reference repo's default 0.95).
