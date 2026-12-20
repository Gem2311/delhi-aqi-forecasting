"""Cleaning, feature engineering and sliding-window datasets."""
import numpy as np
import pandas as pd

# Indian National AQI (CPCB) sub-index breakpoints for 24-h PM2.5, ug/m3
AQI_BINS = [0, 30, 60, 90, 120, 250, np.inf]
AQI_LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

TRAIN_END = "2022-12-31 23:00"
VAL_END = "2023-12-31 23:00"  # test = 2024-01-01 .. 2025-12-31


def load_clean(path, max_gap=3):
    """Load hourly PM2.5, drop sensor error codes/outliers, fill short gaps only."""
    s = pd.read_csv(path, index_col=0, parse_dates=True)["pm25"]
    s.index = pd.to_datetime(s.index, utc=True).tz_convert("Asia/Kolkata")
    s = s.where((s > 0) & (s <= 1000))  # -999 = no data; >1000 = sensor fault
    s = s.interpolate(limit=max_gap, limit_area="inside")
    return s


def make_features(s):
    """Model inputs: log PM2.5 plus cyclical hour-of-day and day-of-year."""
    idx = s.index
    h = 2 * np.pi * idx.hour / 24
    d = 2 * np.pi * idx.dayofyear / 365.25
    return pd.DataFrame(
        {
            "logpm": np.log1p(s.values),
            "hsin": np.sin(h), "hcos": np.cos(h),
            "dsin": np.sin(d), "dcos": np.cos(d),
        },
        index=idx,
    )


def windows(feat, lookback, horizon, start, end):
    """Build (X, y, t0) where X = lookback hours of features and y = next
    `horizon` hours of log PM2.5. Only windows whose forecast origin t0 lies in
    [start, end] and that contain no missing values are kept."""
    v = feat.values.astype(np.float32)
    n = len(v)
    ok = ~np.isnan(v).any(1)
    # count of valid rows up to i, for O(1) "window fully valid" checks
    c = np.concatenate([[0], np.cumsum(ok)])
    t = feat.index
    i0 = np.arange(lookback, n - horizon + 1)  # first forecast step index
    valid = (c[i0 + horizon] - c[i0 - lookback]) == lookback + horizon
    origin = t[i0 - 1]
    in_range = (origin >= pd.Timestamp(start, tz=t.tz)) & (origin <= pd.Timestamp(end, tz=t.tz))
    i0 = i0[valid & np.asarray(in_range)]
    X = np.stack([v[i - lookback:i] for i in i0])
    y = np.stack([v[i:i + horizon, 0] for i in i0])
    return X, y, t[i0 - 1]


def splits(feat, lookback, horizon):
    first = feat.index[0].strftime("%Y-%m-%d %H:%M")
    last = feat.index[-1].strftime("%Y-%m-%d %H:%M")
    return {
        "train": windows(feat, lookback, horizon, first, TRAIN_END),
        "val": windows(feat, lookback, horizon, "2023-01-01 00:00", VAL_END),
        "test": windows(feat, lookback, horizon, "2024-01-01 00:00", last),
    }


def aqi_category(pm):
    return pd.cut(pm, AQI_BINS, labels=False, right=True, include_lowest=True)
