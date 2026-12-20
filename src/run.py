"""Train and evaluate all forecasters, write results/metrics.json, results/metrics.md and plots.

Usage: python -m src.run [--epochs 30] [--lookback 72] [--horizon 24]
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import AQI_LABELS, aqi_category, load_clean, make_features, splits
from .models import LSTMForecaster, TransformerForecaster

REPORT_H = [1, 6, 12, 24]


def to_pm(logv):
    return np.expm1(logv)


def metrics(y_true_log, y_pred_log):
    yt, yp = to_pm(y_true_log), to_pm(y_pred_log)
    out = {}
    for h in REPORT_H:
        t, p = yt[:, h - 1], yp[:, h - 1]
        out[f"h{h}"] = {
            "MAE": float(np.mean(np.abs(t - p))),
            "RMSE": float(np.sqrt(np.mean((t - p) ** 2))),
            "R2": float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)),
        }
    out["all"] = {
        "MAE": float(np.mean(np.abs(yt - yp))),
        "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
    }
    return out


def day_ahead(y_true_log, y_pred_log, origins):
    """Forecasts issued at 23:00 for the next calendar day: daily-mean PM2.5 error
    and Indian AQI category accuracy (6 CPCB classes)."""
    m = origins.hour == 23
    t = to_pm(y_true_log[m]).mean(1)
    p = to_pm(y_pred_log[m]).mean(1)
    ct, cp = aqi_category(t), aqi_category(p)
    return {
        "days": int(m.sum()),
        "daily_MAE": float(np.mean(np.abs(t - p))),
        "daily_MAPE_%": float(np.mean(np.abs(t - p) / t) * 100),
        "aqi_category_acc_%": float(np.mean(ct == cp) * 100),
        "aqi_within_one_%": float(np.mean(np.abs(ct - cp) <= 1) * 100),
    }


def train_torch(model, data, epochs, lr, batch, patience, name):
    Xtr, ytr = map(torch.from_numpy, data["train"][:2])
    Xva, yva = map(torch.from_numpy, data["val"][:2])
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xva), yva))
        sched.step(vl)
        print(f"[{name}] epoch {ep + 1:02d} val_loss={vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(X[i:i + 4096])) for i in range(0, len(X), 4096)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/delhi_pm25_hourly.csv")
    ap.add_argument("--lookback", type=int, default=72)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    s = load_clean(a.data)
    feat = make_features(s)
    data = splits(feat, a.lookback, a.horizon)
    for k, (X, y, t) in data.items():
        print(f"{k}: {len(X)} windows, origins {t[0]} .. {t[-1]}")
    Xte, yte, tte = data["test"]

    preds = {}
    # Baselines
    preds["Persistence"] = np.repeat(Xte[:, -1:, 0], a.horizon, 1)
    preds["Seasonal naive (24 h)"] = Xte[:, -24:, 0] if a.horizon == 24 else None
    ridge = Ridge(alpha=1.0).fit(data["train"][0].reshape(len(data["train"][0]), -1), data["train"][1])
    preds["Ridge regression"] = ridge.predict(Xte.reshape(len(Xte), -1))

    n_feat = Xte.shape[2]
    lstm = train_torch(LSTMForecaster(n_feat, a.horizon), data, a.epochs, 1e-3, 256, 5, "LSTM")
    preds["LSTM"] = predict(lstm, Xte)
    tr = train_torch(TransformerForecaster(n_feat, a.horizon), data, a.epochs, 5e-4, 256, 5, "Transformer")
    preds["Transformer"] = predict(tr, Xte)
    torch.save(lstm.state_dict(), out / "lstm.pt")
    torch.save(tr.state_dict(), out / "transformer.pt")

    results = {
        name: {"hourly": metrics(yte, p), "day_ahead": day_ahead(yte, p, tte)}
        for name, p in preds.items() if p is not None
    }
    results["_meta"] = {
        "station": "US Diplomatic Post New Delhi (OpenAQ location 8118)",
        "lookback_h": a.lookback, "horizon_h": a.horizon,
        "windows": {k: len(v[0]) for k, v in data.items()},
        "test_period": f"{tte[0]} .. {tte[-1]}",
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    # Markdown table
    names = [n for n in results if not n.startswith("_")]
    lines = ["| Model | MAE 1h | MAE 6h | MAE 12h | MAE 24h | RMSE (all) | R² 24h | Day-ahead daily MAE | AQI category acc. |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = results[n]["hourly"]
        d = results[n]["day_ahead"]
        lines.append(f"| {n} | {r['h1']['MAE']:.1f} | {r['h6']['MAE']:.1f} | {r['h12']['MAE']:.1f} | "
                     f"{r['h24']['MAE']:.1f} | {r['all']['RMSE']:.1f} | {r['h24']['R2']:.3f} | "
                     f"{d['daily_MAE']:.1f} | {d['aqi_category_acc_%']:.1f}% |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Plots
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in names:
        mae = np.mean(np.abs(to_pm(yte) - to_pm(preds[n])), 0)
        ax.plot(range(1, a.horizon + 1), mae, label=n)
    ax.set_xlabel("Forecast horizon (hours ahead)")
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_title("PM2.5 forecast error by horizon, test 2024-2025")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "mae_by_horizon.png", dpi=150)

    m = tte.hour == 23
    t = to_pm(yte[m]).mean(1)
    fig, ax = plt.subplots(figsize=(10, 4))
    days = tte[m] + np.timedelta64(1, "h")
    ax.plot(days, t, label="Observed", color="black", lw=1)
    best = min(names, key=lambda n: results[n]["day_ahead"]["daily_MAE"])
    ax.plot(days, to_pm(preds[best][m]).mean(1), label=f"{best} forecast", lw=1)
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.set_title("Day-ahead daily PM2.5, New Delhi (forecast issued 23:00 the day before)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "day_ahead_test.png", dpi=150)


if __name__ == "__main__":
    main()
