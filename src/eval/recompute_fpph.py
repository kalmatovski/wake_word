"""
Пересчитывает FPPH на разных порогах из уже сохранённого
data/exports/fpph_results.csv - без повторного прогона VAD+модели
(который занимает ~10-20 минут). Полезно, чтобы быстро подобрать
порог, компенсирующий рост FPPH после аугментации.

Запуск:
    python recompute_fpph.py
"""

import pandas as pd

RESULTS_CSV = "data/exports/fpph_results.csv"
TOTAL_HOURS = 20.63  # из последнего полного прогона fpph_test.py
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97]

df = pd.read_csv(RESULTS_CSV)
print(f"Всего сегментов: {len(df)}, часов аудио: {TOTAL_HOURS}\n")
print(f"{'Порог':>6} | {'False Positives':>16} | {'FPPH':>8}")
print("-" * 38)

for t in THRESHOLDS:
    fp = (df["probability"] >= t).sum()
    fpph = fp / TOTAL_HOURS
    print(f"{t:>6.2f} | {fp:>16} | {fpph:>8.2f}")
