# -*- coding: utf-8 -*-
"""8 Hz paylaşım NPZ: X (n, 480, 4), kanallar flow, rib, abdo, spo2."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FS = 8
T = 480
CHANNELS = ["flow", "rib", "abdo", "spo2"]
PHYSIO_ORDER = ["rib", "abdo", "flow", "spo2"]


def load_8hz(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    if X.shape[1] != T or X.shape[2] != 4:
        raise ValueError(f"{path.name}: expected (n, {T}, 4), got {X.shape}")
    return {
        "X": np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0),
        "y": d["y"].astype(np.int64),
        "valid_mask": np.asarray(d["valid_mask"]).astype(bool),
        "channels": [str(c) for c in d["channels"]],
        "fs": int(d["fs"]),
    }


def apply_spo2_lag(X: np.ndarray, delay_s: float, channels: list[str] | None = None) -> np.ndarray:
    """spo2'[t] = spo2[t + lag], lag = delay_s * 8. Pencere sonu son örnekle doldurulur."""
    if delay_s <= 0:
        return X
    ch = list(channels or CHANNELS)
    lag = int(round(delay_s * FS))
    out = X.copy()
    spo2_i = ch.index("spo2")
    src = out[:, lag:, spo2_i]
    pad = np.repeat(out[:, -1:, spo2_i], lag, axis=1)
    out[:, :, spo2_i] = np.concatenate([src, pad], axis=1)
    return out


def select_channels(X: np.ndarray, wanted: list[str], src_order: list[str] | None = None) -> np.ndarray:
    src = list(src_order or CHANNELS)
    idx = [src.index(ch) for ch in wanted]
    return X[:, :, idx]


def physio_sort(channels: list[str]) -> list[str]:
    rank = {ch: i for i, ch in enumerate(PHYSIO_ORDER)}
    return sorted(channels, key=lambda c: rank[c])
