"""
Считает точный баланс классов (label=0 / label=1) по всему датасету.
Аудио НЕ декодируется (нам сейчас нужны только метаданные) - это и чинит
ошибку "please install torchcodec", и делает подсчёт значительно быстрее.
"""

from datasets import load_dataset, Audio

ds = load_dataset(
    "KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2",
    split="train",
    streaming=True,
)

# Говорим датасету: не декодируй аудио, оставь как есть (сырые байты/путь)
ds = ds.cast_column("audio", Audio(decode=False))

count_pos = 0  # label == 1 (есть wake word)
count_neg = 0  # label == 0 (нет wake word)
count_vad_failed = 0
total = 0

for row in ds:
    total += 1
    if row["label"] == 1:
        count_pos += 1
    else:
        count_neg += 1
    if row.get("vad_failed_status") is True:
        count_vad_failed += 1

    if total % 5000 == 0:
        print(f"Обработано {total}...")

print(f"\nВсего строк: {total}")
print(f"Позитивов (label=1): {count_pos} ({count_pos/total*100:.1f}%)")
print(f"Негативов (label=0): {count_neg} ({count_neg/total*100:.1f}%)")
print(f"С vad_failed_status=True: {count_vad_failed}")