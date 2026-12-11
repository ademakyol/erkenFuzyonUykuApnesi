# -*- coding: utf-8 -*-
"""
Makale protokolü: 15 kanal alt kümesi, 1B + 2B-bütçe.
Denek düzeyi: Apnea 4-kat / UCD 5-kat. Birincil hizalama delay=0.
30 sn SpO₂ kaydırması yalnız Apnea, 8 Hz indeks lag=240.
"""
from __future__ import annotations

import argparse
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from folds import APNEA_ECG_FOLDS_4_STRATIFIED, UCD25_FOLDS  # noqa: E402
from load_8hz import (  # noqa: E402
    CHANNELS,
    FS,
    T,
    apply_spo2_lag,
    load_8hz,
    physio_sort,
    select_channels,
)
from models import build_model, count_params  # noqa: E402

MAX_EPOCHS = 40
PATIENCE = 6
BATCH_SIZE = 32
LR = 1e-4
SEED = 42
VAL_FRAC = 0.15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def all_combos() -> list[list[str]]:
    out = []
    for k in range(1, 5):
        for combo in combinations(CHANNELS, k):
            out.append(physio_sort(list(combo)))
    return out


def load_cohort(data_dir: Path, delay_s: float = 0.0):
    Xs, ys, subj = [], [], []
    for fp in sorted(data_dir.glob("*.npz")):
        d = load_8hz(fp)
        mask = d["valid_mask"]
        X = d["X"][mask]
        y = d["y"][mask]
        if "spo2" in d["channels"] and delay_s > 0:
            X = apply_spo2_lag(X, delay_s, d["channels"])
        Xs.append(X)
        ys.append(y)
        subj.extend([fp.stem] * len(y))
    return np.concatenate(Xs), np.concatenate(ys), np.array(subj)


def channel_norm_fold(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()
    for ch in range(X_train.shape[-1]):
        mean = X_train[:, :, ch].mean()
        std = X_train[:, :, ch].std() + 1e-8
        X_train[:, :, ch] = (X_train[:, :, ch] - mean) / std
        X_test[:, :, ch] = (X_test[:, :, ch] - mean) / std
    return X_train, X_test


def _auc(gts, probs) -> float:
    if len(np.unique(gts)) < 2:
        return float("nan")
    return float(roc_auc_score(gts, probs))


def train_one_fold(model_name, X_train, y_train, X_test, y_test, fold_id, seed):
    set_seed(seed + fold_id)
    X_train, X_test = channel_norm_fold(X_train, X_test)
    tr_idx, va_idx = train_test_split(
        np.arange(len(y_train)), test_size=VAL_FRAC, stratify=y_train, random_state=seed + fold_id,
    )
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_va, y_va = X_train[va_idx], y_train[va_idx]
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=DEVICE)

    def loader(X, y, shuffle):
        return DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))),
            batch_size=BATCH_SIZE, shuffle=shuffle,
        )

    train_loader, val_loader, test_loader = (
        loader(X_tr, y_tr, True), loader(X_va, y_va, False), loader(X_test, y_test, False),
    )
    model = build_model(model_name, int(X_train.shape[-1])).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_state, best_val, bad = None, -1.0, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        vp, vg = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                vp.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
                vg.append(yb.numpy())
        vp, vg = np.concatenate(vp), np.concatenate(vg)
        vf1 = float(f1_score(vg, (vp > 0.5).astype(int), zero_division=0))
        if vf1 > best_val + 1e-4:
            best_val, bad = vf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    probs, gts = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            probs.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
            gts.append(yb.numpy())
    probs, gts = np.concatenate(probs), np.concatenate(gts)
    pred = (probs > 0.5).astype(int)
    cm = confusion_matrix(gts, pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "fold": fold_id,
        "n_params": count_params(model),
        "accuracy": float(accuracy_score(gts, pred)),
        "precision": float(precision_score(gts, pred, zero_division=0)),
        "recall": float(recall_score(gts, pred, zero_division=0)),
        "specificity": float(spec),
        "f1": float(f1_score(gts, pred, zero_division=0)),
        "auc": _auc(gts, probs),
        "best_val_f1": float(best_val),
    }


def subject_folds(dataset: str):
    return APNEA_ECG_FOLDS_4_STRATIFIED if dataset == "apnea" else UCD25_FOLDS


def run_subject(dataset, channels, model_name, X, y, subj, seed):
    rows = []
    for i, fold in enumerate(subject_folds(dataset)):
        tr = np.isin(subj, fold["train"])
        te = np.isin(subj, fold["test"])
        rows.append(train_one_fold(model_name, X[tr], y[tr], X[te], y[te], i, seed))
    return rows


def run_segment(model_name, X, y, seed):
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        rows.append(train_one_fold(model_name, X[tr], y[tr], X[te], y[te], i, seed))
    return rows


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {"n_cells": len(df)}
    for col in ("accuracy", "precision", "recall", "specificity", "f1", "auc"):
        out[f"{col}_mean"] = float(df[col].mean())
        out[f"{col}_std"] = float(df[col].std(ddof=0))
    out["n_params"] = int(df["n_params"].iloc[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--out-dir", type=Path, default=ROOT / "cikti")
    p.add_argument("--datasets", default="apnea,ucd")
    p.add_argument("--models", default="1d,2d")
    p.add_argument("--protocol", default="subject", choices=["subject", "segment"])
    p.add_argument("--delay", type=float, default=0.0, help="SpO2 lag seconds; 30 only on 8 Hz index")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--only", default="", help="ornek: flow  veya  abdo+spo2")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    combos = all_combos()
    if args.only:
        wanted = physio_sort(args.only.split("+"))
        combos = [c for c in combos if c == wanted]
        if not combos:
            raise SystemExit(f"unknown combo {args.only}")

    master = []
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        ddir = args.data_root / ds
        print(f"load {ds} from {ddir} delay={args.delay}s (lag={int(args.delay * FS)} @ {FS} Hz)", flush=True)
        X, y, subj = load_cohort(ddir, args.delay)
        print(f"  X={X.shape} T={T} apnea={y.mean():.3f} n_subj={len(np.unique(subj))}", flush=True)
        for ch in combos:
            if args.delay > 0 and "spo2" not in ch:
                continue
            Xs = select_channels(X, ch)
            tag = "+".join(ch)
            for model_name in [x.strip() for x in args.models.split(",")]:
                print(f"  {ds} {args.protocol} {model_name} {tag}", flush=True)
                if args.protocol == "subject":
                    rows = run_subject(ds, ch, model_name, Xs, y, subj, args.seed)
                else:
                    rows = run_segment(model_name, Xs, y, args.seed)
                rec = summarize(rows)
                rec.update({
                    "dataset": ds,
                    "protocol": args.protocol,
                    "model": model_name,
                    "channels": tag,
                    "n_channels": len(ch),
                    "spo2_delay_s": args.delay,
                    "seed": args.seed,
                })
                master.append(rec)
                pd.DataFrame(rows).to_csv(
                    args.out_dir / f"{ds}_{args.protocol}_{model_name}_{tag}_d{int(args.delay)}_detail.csv",
                    index=False,
                )

    out = pd.DataFrame(master)
    out.to_csv(args.out_dir / "summary.csv", index=False)
    print(out[["dataset", "model", "channels", "f1_mean", "accuracy_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
