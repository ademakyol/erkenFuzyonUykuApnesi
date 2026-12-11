# -*- coding: utf-8 -*-
"""1B-ESA (k=7, 32-64-128) ve 2B-ESA ((7,3) pad (0,1), 19-38-76)."""
from __future__ import annotations

import torch
import torch.nn as nn

KERNEL_T = 7
WIDTH_1D = (32, 64, 128)
WIDTH_2D = (19, 38, 76)


class EarlyFusion1DCNN(nn.Module):
    def __init__(self, n_channels: int, width=WIDTH_1D):
        super().__init__()
        w1, w2, w3 = width
        k = KERNEL_T
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, w1, k), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(w1, w2, k), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(w2, w3, k), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.clf = nn.Sequential(
            nn.Flatten(), nn.Linear(w3, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.clf(self.net(x.permute(0, 2, 1))).squeeze(1)


class EarlyFusion2DCNN(nn.Module):
    def __init__(self, n_channels: int, k_c: int = 3, width=WIDTH_2D):
        super().__init__()
        kc = min(int(k_c), max(1, n_channels))
        if n_channels <= 1:
            kc, pad_c = 1, 0
        elif kc == 2:
            pad_c = 1
        else:
            pad_c = kc // 2
        w1, w2, w3 = width
        self.k_c_eff = kc
        self.net = nn.Sequential(
            nn.Conv2d(1, w1, kernel_size=(KERNEL_T, kc), padding=(0, pad_c)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(w1, w2, kernel_size=(KERNEL_T, kc), padding=(0, pad_c)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(w2, w3, kernel_size=(KERNEL_T, kc), padding=(0, pad_c)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.clf = nn.Sequential(
            nn.Flatten(), nn.Linear(w3, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.clf(self.net(x.unsqueeze(1))).squeeze(1)


def build_model(name: str, n_channels: int) -> nn.Module:
    if name == "1d":
        return EarlyFusion1DCNN(n_channels)
    if name == "2d":
        return EarlyFusion2DCNN(n_channels, k_c=3)
    raise ValueError(name)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
