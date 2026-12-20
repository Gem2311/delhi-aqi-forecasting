# Delhi Air Quality Forecasting (PM2.5 / AQI)

Multi-horizon forecasting of hourly PM2.5 in New Delhi with **LSTM** and **Transformer** models.
The models are compared against classical baselines on 9 years of real monitoring data.
Given the last 72 hours, each model predicts the next 24 hours. The hourly forecasts are then
turned into a **day-ahead daily mean** and an **Indian National AQI category**.

## Data

- **Source:** the public [OpenAQ archive on AWS](https://openaq-data-archive.s3.amazonaws.com), location 8118,
  *US Diplomatic Post, New Delhi (Chanakyapuri)*, a reference-grade hourly PM2.5 monitor.
- **Period:** Jan 2017 to Dec 2025, 78,887 hours (`data/delhi_pm25_hourly.csv`, rebuilt by `scripts/download_openaq.py`).
- **Cleaning:** sensor error codes (-999) and values above 1000 µg/m³ are dropped. Gaps of 3 hours or less are linearly
  interpolated, and any window with longer gaps is skipped (no long imputation).
- **Features:** log(1 + PM2.5), and sine/cosine encodings of hour-of-day and day-of-year.
- **Chronological split (no leakage):** train 2017–2022 (29,555 windows), validation 2023 (3,386),
  test 2024–2025 (14,238).

## Models

| Model | Description |
|---|---|
| Persistence | Repeat the last observed hour for all 24 steps |
| Seasonal naive | Repeat the previous 24 hours |
| Ridge regression | Linear model on the flattened 72 h × 5 feature window |
| LSTM | 2-layer LSTM (128 hidden) + MLP head predicting all 24 horizons at once |
| Transformer | 3-layer encoder-only Transformer (d=64, 4 heads, sinusoidal positions) |

Both neural models predict the change from the last observed value in log space (a residual
connection), trained with Smooth-L1 loss, AdamW, LR-on-plateau and early stopping on the 2023 validation year.

## Results (test set: 2024–2025, unseen during training)

Hourly forecast error in µg/m³, from `results/metrics.md`:

| Model | MAE 1h | MAE 6h | MAE 12h | MAE 24h | RMSE (all) | R² 24h | Day-ahead daily MAE | AQI category acc. |
|---|---|---|---|---|---|---|---|---|
| Persistence | 11.7 | 35.6 | 44.6 | 34.8 | 63.1 | 0.577 | 24.5 | 66.6% |
| Seasonal naive (24 h) | 34.7 | 34.8 | 34.8 | 34.8 | 62.6 | 0.577 | 23.7 | 64.8% |
| Ridge regression | 11.0 | 25.7 | 29.0 | 30.3 | 49.4 | 0.674 | 19.6 | 69.1% |
| LSTM | 10.7 | 24.9 | 28.6 | 29.8 | 48.0 | 0.687 | 19.3 | **70.2%** |
| Transformer | **10.6** | **24.7** | **28.5** | **29.7** | **47.5** | **0.691** | **18.8** | 69.6% |

- The **Transformer** is best on every error metric. Compared with persistence it cuts overall RMSE by **25%**
  (63.1 to 47.5) and day-ahead daily-mean error by **23%** (24.5 to 18.8 µg/m³).
- Day-ahead forecasts (issued at 23:00 for the next day, 593 test days) land in the exact CPCB AQI category
  about **70%** of the time, and within one category **99.7%** of the time.
- Honest caveat: deep models beat a well-tuned linear model by only a small margin on a single univariate
  series. The biggest gains would likely come from adding meteorology (wind, boundary-layer height,
  humidity) and stubble-fire counts, which drive Delhi's winter peaks (see the large November spikes below).

![MAE by horizon](results/mae_by_horizon.png)
![Day-ahead forecast vs observed](results/day_ahead_test.png)

AQI categories use CPCB's 24-h PM2.5 breakpoints: Good ≤30, Satisfactory 31–60, Moderate 61–90,
Poor 91–120, Very Poor 121–250, Severe >250 µg/m³.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_openaq.py      # optional, data is already in data/
python -m src.run --epochs 30          # about 25 min on a 4-core CPU
```

This writes `results/metrics.json`, `results/metrics.md`, the plots and the trained weights (`lstm.pt`, `transformer.pt`).

## Layout

```
scripts/download_openaq.py   fetch hourly PM2.5 from the OpenAQ S3 archive
src/data.py                  cleaning, features, sliding windows, AQI categories
src/models.py                LSTM and Transformer forecasters
src/run.py                   baselines, training, evaluation, plots
```
