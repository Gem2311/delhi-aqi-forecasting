"""Forecasting models. All map (batch, lookback, n_features) -> (batch, horizon)."""
import math

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, n_feat, horizon, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x):
        out, _ = self.lstm(x)
        last = x[:, -1, :1]  # predict change relative to last observed log PM2.5
        return last + self.head(out[:, -1])


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class TransformerForecaster(nn.Module):
    """Encoder-only Transformer; the last token's representation predicts all horizons."""

    def __init__(self, n_feat, horizon, d_model=64, heads=4, layers=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(n_feat, d_model)
        self.pos = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x):
        h = self.encoder(self.pos(self.inp(x)))
        return x[:, -1, :1] + self.head(h[:, -1])
