#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pretrain_rgb_quality_model.py

Pretrains an RGB-only HR model on the RGB-only dataset created by:
    convert_pierleoni_rgb_to_rgb90_npy.py

Expected dataset:
    rgb_only_windows/
        index.csv with columns: subject, hr, npy
        S01/*.npy

Each .npy:
    (3, 90, 96, 96)

Output:
    rgb_quality_model.pt

Usage:
    python pretrain_rgb_quality_model.py --rgb_root ./rgb_only_windows --epochs 40 --batch_size 8
"""

import argparse
from pathlib import Path
from typing import List
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from rgb_quality_model import RGBQualityHRModel


def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_subjects(subjects: List[str], seed: int, train_ratio=0.72, val_ratio=0.14):
    rng = np.random.default_rng(seed)
    subjects = sorted(list(set(subjects)))
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))

    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train = subjects[:n_train]
    val = subjects[n_train:n_train + n_val]
    test = subjects[n_train + n_val:]
    return train, val, test


class RGBOnlyWindowsDataset(Dataset):
    def __init__(self, root: Path, subjects: List[str], hr_mean=80.0, hr_scale=40.0):
        self.root = Path(root)
        self.hr_mean = float(hr_mean)
        self.hr_scale = float(hr_scale)

        df = pd.read_csv(self.root / "index.csv")
        df = df[df["subject"].isin(subjects)].reset_index(drop=True)

        if "npy" not in df.columns:
            raise ValueError("index.csv must contain column 'npy'.")
        if "hr" not in df.columns:
            raise ValueError("index.csv must contain column 'hr'.")

        df = df[pd.to_numeric(df["hr"], errors="coerce").notna()].reset_index(drop=True)
        df["hr"] = df["hr"].astype(float)
        df = df[(df["hr"] > 30) & (df["hr"] < 220)].reset_index(drop=True)

        self.df = df

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, p):
        p = Path(str(p))
        if p.is_absolute():
            return p
        if str(p).lower().startswith(str(self.root.name).lower()):
            return self.root.parent / p
        return self.root / p

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = self._resolve_path(row["npy"])

        rgb = np.load(p).astype(np.float32)

        if rgb.ndim != 4:
            raise ValueError(f"Expected 4D npy, got {rgb.shape} in {p}")

        if rgb.shape[0] != 3 and rgb.shape[-1] == 3:
            rgb = np.transpose(rgb, (3, 0, 1, 2))

        if rgb.max(initial=0.0) > 1.5:
            rgb = rgb / 255.0

        hr = float(row["hr"])
        y = (hr - self.hr_mean) / self.hr_scale

        return torch.from_numpy(rgb), torch.tensor(y, dtype=torch.float32), torch.tensor(hr, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, hr_mean, hr_scale):
    model.eval()
    preds, trues = [], []

    for rgb, _, hr_bpm in loader:
        rgb = rgb.to(device)
        pred_norm = model(rgb)
        pred_bpm = pred_norm * hr_scale + hr_mean

        preds.append(pred_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.numpy())

    if not preds:
        return {"mae": float("nan"), "rmse": float("nan")}

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    mae = float(np.mean(np.abs(preds - trues)))
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))
    return {"mae": mae, "rmse": rmse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_root", type=str, default="./rgb_only_windows")
    ap.add_argument("--save_path", type=str, default="./rgb_quality_model.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_seed(args.seed)

    root = Path(args.rgb_root)
    idx = pd.read_csv(root / "index.csv")
    subjects = sorted(idx["subject"].unique().tolist())
    train_s, val_s, test_s = split_subjects(subjects, args.seed)

    print(f"Subjects: {len(subjects)} | train/val/test = {len(train_s)}/{len(val_s)}/{len(test_s)}")

    ds_train = RGBOnlyWindowsDataset(root, train_s, args.hr_mean, args.hr_scale)
    ds_val = RGBOnlyWindowsDataset(root, val_s, args.hr_mean, args.hr_scale)
    ds_test = RGBOnlyWindowsDataset(root, test_s, args.hr_mean, args.hr_scale)

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    device = torch.device(args.device)
    model = RGBQualityHRModel().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    beta_norm = args.huber_delta_bpm / args.hr_scale
    loss_fn = nn.SmoothL1Loss(beta=beta_norm)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0

        for rgb, y_norm, _ in train_loader:
            rgb = rgb.to(device)
            y_norm = y_norm.to(device)

            pred = model(rgb)
            loss = loss_fn(pred, y_norm)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.detach().cpu().item()) * rgb.shape[0]
            n += rgb.shape[0]

        train_loss = total_loss / max(1, n)
        val_m = evaluate(model, val_loader, device, args.hr_mean, args.hr_scale)

        print(f"[{epoch:03d}/{args.epochs}] loss={train_loss:.4f} | "
              f"val_mae={val_m['mae']:.2f} | val_rmse={val_m['rmse']:.2f}")

        if val_m["mae"] < best_val:
            best_val = val_m["mae"]
            best_state = {
                "model": model.state_dict(),
                "args": vars(args),
                "hr_mean": args.hr_mean,
                "hr_scale": args.hr_scale,
                "train_subjects": train_s,
                "val_subjects": val_s,
                "test_subjects": test_s,
                "best_val_mae": best_val,
            }
            torch.save(best_state, args.save_path)

    print(f"Saved best checkpoint: {Path(args.save_path).resolve()}")
    print(f"Best val MAE: {best_val:.2f} bpm")

    if best_state is not None:
        model.load_state_dict(best_state["model"])

    test_m = evaluate(model, test_loader, device, args.hr_mean, args.hr_scale)
    print(f"TEST: MAE={test_m['mae']:.2f} | RMSE={test_m['rmse']:.2f}")


if __name__ == "__main__":
    main()
