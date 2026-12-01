#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dual-output training:
- RGB-only dataset trains rgb_head only
- RGB-D dataset trains rgb_head and depth_head independently

Outputs reported:
- RGB-only val/test MAE/RMSE from rgb_head
- RGB-D val/test MAE/RMSE from rgb_head and depth_head separately

Important:
- Filters invalid / implausible HR labels before subject splitting
- Normalizes HR during training, reports BPM metrics
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dual_hr_model import DualHRModel


def set_seed(seed: int = 123):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_subjects(subjects: List[str], seed: int, train_ratio: float = 0.72, val_ratio: float = 0.14):
    rng = np.random.default_rng(seed)
    subjects = sorted(list(set(subjects)))
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    n_test = max(1, n - n_train - n_val)

    train_subj = subjects[:n_train]
    val_subj = subjects[n_train:n_train + n_val]
    test_subj = subjects[n_train + n_val:n_train + n_val + n_test]
    return train_subj, val_subj, test_subj


def to_float01_rgb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255.0
    x = x.astype(np.float32)
    if x.max(initial=0.0) > 1.5:
        x = x / 255.0
    return x


def to_float01_depth(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d)
    if d.dtype in (np.uint16, np.int16, np.uint32, np.int32):
        d = d.astype(np.float32)
        return np.clip(d / 10000.0, 0.0, 1.0)
    d = d.astype(np.float32)
    if d.max(initial=0.0) > 2.0:
        d = d / 10000.0
    return np.clip(d, 0.0, 1.0)


def clean_subject_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["subject"] = df["subject"].astype(str).str.strip().str.upper()
    return df


def filter_hr_range(df: pd.DataFrame, hr_min: float, hr_max: float) -> pd.DataFrame:
    df = df.copy()
    df["hr"] = pd.to_numeric(df["hr"], errors="coerce")
    df = df[df["hr"].notna()]
    df = df[(df["hr"] >= hr_min) & (df["hr"] <= hr_max)]
    return df.reset_index(drop=True)


def bpm_to_norm(hr_bpm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return (hr_bpm - mean) / scale


def norm_to_bpm(y_norm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return y_norm * scale + mean


def smooth_l1_norm(pred_norm, target_norm, delta_bpm: float, scale: float) -> torch.Tensor:
    beta = float(delta_bpm) / float(scale)
    return nn.SmoothL1Loss(beta=beta)(pred_norm, target_norm)


class RGBOnlyNPYDataset(Dataset):
    def __init__(self, root: Path, subjects: List[str], hr_min: float, hr_max: float):
        self.root = Path(root)
        idx = pd.read_csv(self.root / "index.csv")
        idx = clean_subject_column(idx)
        idx = filter_hr_range(idx, hr_min, hr_max)
        idx = idx[idx["subject"].isin(subjects)].reset_index(drop=True)
        if "npy" not in idx.columns:
            raise ValueError("RGB-only index.csv must contain column 'npy'.")
        self.df = idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        rel = str(row["npy"])
        p = Path(rel)

        if p.is_absolute():
            npy_path = p
        else:
            if str(p).lower().startswith(str(self.root.name).lower()):
                npy_path = self.root.parent / p
            else:
                npy_path = self.root / p

        rgb = np.load(npy_path)  # expected (3,T,H,W)
        rgb = to_float01_rgb(rgb).astype(np.float32)
        hr = float(row["hr"])

        return {
            "rgb": torch.from_numpy(rgb),
            "depth": None,
            "has_depth": torch.tensor(0.0, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
        }


class RGBDNPZDataset(Dataset):
    def __init__(self, root: Path, subjects: List[str], hr_min: float, hr_max: float):
        self.root = Path(root)
        idx = pd.read_csv(self.root / "index.csv")
        idx = clean_subject_column(idx)
        idx = filter_hr_range(idx, hr_min, hr_max)
        idx = idx[idx["subject"].isin(subjects)].reset_index(drop=True)
        if "out_file" not in idx.columns:
            raise ValueError("RGB-D index.csv must contain column 'out_file'.")
        self.df = idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        rel = str(row["out_file"])
        p = Path(rel)

        if not p.is_absolute():
            if str(p).lower().startswith(str(self.root.name).lower()):
                p = self.root.parent / p
            else:
                p = self.root / p

        z = np.load(p)
        rgb = np.asarray(z["rgb"])
        depth = np.asarray(z["depth"])

        if rgb.ndim == 4 and rgb.shape[0] == 3:
            rgb_chwt = rgb
        elif rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb_chwt = np.transpose(rgb, (3, 0, 1, 2))
        else:
            raise ValueError(f"Unexpected rgb shape {rgb.shape} in {p}")

        if depth.ndim == 4 and depth.shape[0] == 1:
            depth_1thw = depth
        elif depth.ndim == 3:
            depth_1thw = depth[None, ...]
        else:
            raise ValueError(f"Unexpected depth shape {depth.shape} in {p}")

        rgb_chwt = to_float01_rgb(rgb_chwt).astype(np.float32)
        depth_1thw = to_float01_depth(depth_1thw).astype(np.float32)
        hr = float(row["hr"])

        return {
            "rgb": torch.from_numpy(rgb_chwt),
            "depth": torch.from_numpy(depth_1thw),
            "has_depth": torch.tensor(1.0, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
        }


def collate_mixed(batch: List[Dict]):
    rgbs = torch.stack([b["rgb"] for b in batch], dim=0)
    hrs = torch.stack([b["hr_bpm"] for b in batch], dim=0)
    has_depth = torch.stack([b["has_depth"] for b in batch], dim=0).view(-1, 1)

    if any(b["depth"] is not None for b in batch):
        ref = next(b["depth"] for b in batch if b["depth"] is not None)
        depths = torch.stack([
            ref.new_zeros(ref.shape) if b["depth"] is None else b["depth"]
            for b in batch
        ], dim=0)
    else:
        depths = None

    return {"rgb": rgbs, "depth": depths, "has_depth": has_depth, "hr_bpm": hrs}


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_mixed,
    )


def train_epoch_rgb_only(model, loader, opt, device, hr_mean, hr_scale, delta_bpm):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        hr_bpm = batch["hr_bpm"].to(device)

        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)
        y_rgb, _ = model(rgb, None)

        loss = smooth_l1_norm(y_rgb, y_true, delta_bpm=delta_bpm, scale=hr_scale)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += float(loss.detach().cpu().item()) * rgb.shape[0]
        n += rgb.shape[0]
    return total / max(1, n)


def train_epoch_rgbd(model, loader, opt, device, hr_mean, hr_scale, delta_bpm, depth_loss_weight: float = 1.0):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        hr_bpm = batch["hr_bpm"].to(device)

        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)
        y_rgb, y_depth = model(rgb, depth)

        loss_rgb = smooth_l1_norm(y_rgb, y_true, delta_bpm=delta_bpm, scale=hr_scale)
        loss_depth = smooth_l1_norm(y_depth, y_true, delta_bpm=delta_bpm, scale=hr_scale)
        loss = loss_rgb + depth_loss_weight * loss_depth

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += float(loss.detach().cpu().item()) * rgb.shape[0]
        n += rgb.shape[0]
    return total / max(1, n)


@torch.no_grad()
def evaluate_rgb_head(model, loader, device, hr_mean, hr_scale):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        rgb = batch["rgb"].to(device)
        hr_bpm = batch["hr_bpm"].to(device)

        y_rgb, _ = model(rgb, None)
        y_rgb_bpm = norm_to_bpm(y_rgb, hr_mean, hr_scale)

        preds.append(y_rgb_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())

    preds = np.concatenate(preds) if preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])
    mae = float(np.mean(np.abs(preds - trues))) if len(preds) else float("nan")
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2))) if len(preds) else float("nan")
    return {"mae": mae, "rmse": rmse}


@torch.no_grad()
def evaluate_rgbd_heads(model, loader, device, hr_mean, hr_scale):
    model.eval()
    rgb_preds, depth_preds, trues = [], [], []
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        hr_bpm = batch["hr_bpm"].to(device)

        y_rgb, y_depth = model(rgb, depth)
        y_rgb_bpm = norm_to_bpm(y_rgb, hr_mean, hr_scale)
        y_depth_bpm = norm_to_bpm(y_depth, hr_mean, hr_scale)

        rgb_preds.append(y_rgb_bpm.detach().cpu().numpy())
        depth_preds.append(y_depth_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())

    rgb_preds = np.concatenate(rgb_preds) if rgb_preds else np.array([])
    depth_preds = np.concatenate(depth_preds) if depth_preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])

    def metrics(pred):
        mae = float(np.mean(np.abs(pred - trues))) if len(pred) else float("nan")
        rmse = float(np.sqrt(np.mean((pred - trues) ** 2))) if len(pred) else float("nan")
        return {"mae": mae, "rmse": rmse}

    return {"rgb_head": metrics(rgb_preds), "depth_head": metrics(depth_preds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_only_root", type=str, default="./rgb_only_windows")
    ap.add_argument("--rgbd_root", type=str, default="./DatasetOut_pose")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--phase1_epochs", type=int, default=5)
    ap.add_argument("--phase2_epochs", type=int, default=12)

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--depth_loss_weight", type=float, default=0.5)

    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)

    ap.add_argument("--hr_min", type=float, default=40.0)
    ap.add_argument("--hr_max", type=float, default=220.0)

    ap.add_argument("--save_path", type=str, default="./dual_hr_model.pt")
    args = ap.parse_args()

    set_seed(args.seed)

    rgb_only_root = Path(args.rgb_only_root)
    rgbd_root = Path(args.rgbd_root)

    rgb_only_idx = pd.read_csv(rgb_only_root / "index.csv")
    rgb_only_idx = clean_subject_column(rgb_only_idx)
    rgb_only_idx = filter_hr_range(rgb_only_idx, args.hr_min, args.hr_max)

    rgbd_idx = pd.read_csv(rgbd_root / "index.csv")
    rgbd_idx = clean_subject_column(rgbd_idx)
    rgbd_idx = filter_hr_range(rgbd_idx, args.hr_min, args.hr_max)

    ro_subjects = sorted(rgb_only_idx["subject"].unique().tolist())
    rd_subjects = sorted(rgbd_idx["subject"].unique().tolist())

    ro_train, ro_val, ro_test = split_subjects(ro_subjects, seed=args.seed)
    rd_train, rd_val, rd_test = split_subjects(rd_subjects, seed=args.seed)

    print(f"[RGB-only cleaned] rows={len(rgb_only_idx)} | subjects={len(ro_subjects)}")
    print(f"[RGB-D cleaned]    rows={len(rgbd_idx)} | subjects={len(rd_subjects)}")
    print(f"[RGB-only split] train/val/test: {len(ro_train)}/{len(ro_val)}/{len(ro_test)}")
    print(f"[RGB-D split]    train/val/test: {len(rd_train)}/{len(rd_val)}/{len(rd_test)}")

    ds_ro_train = RGBOnlyNPYDataset(rgb_only_root, ro_train, args.hr_min, args.hr_max)
    ds_ro_val   = RGBOnlyNPYDataset(rgb_only_root, ro_val,   args.hr_min, args.hr_max)
    ds_ro_test  = RGBOnlyNPYDataset(rgb_only_root, ro_test,  args.hr_min, args.hr_max)

    ds_rd_train = RGBDNPZDataset(rgbd_root, rd_train, args.hr_min, args.hr_max)
    ds_rd_val   = RGBDNPZDataset(rgbd_root, rd_val,   args.hr_min, args.hr_max)
    ds_rd_test  = RGBDNPZDataset(rgbd_root, rd_test,  args.hr_min, args.hr_max)

    ro_train_loader = make_loader(ds_ro_train, args.batch_size, True,  args.num_workers)
    ro_val_loader   = make_loader(ds_ro_val,   args.batch_size, False, args.num_workers)
    ro_test_loader  = make_loader(ds_ro_test,  args.batch_size, False, args.num_workers)

    rd_train_loader = make_loader(ds_rd_train, args.batch_size, True,  args.num_workers)
    rd_val_loader   = make_loader(ds_rd_val,   args.batch_size, False, args.num_workers)
    rd_test_loader  = make_loader(ds_rd_test,  args.batch_size, False, args.num_workers)

    device = torch.device(args.device)
    model = DualHRModel(d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("\n=== Phase 1: RGB-only pretrain (rgb head only) ===")
    for epoch in range(1, args.phase1_epochs + 1):
        loss = train_epoch_rgb_only(
            model, ro_train_loader, opt, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm
        )
        val_rgb = evaluate_rgb_head(model, ro_val_loader, device, args.hr_mean, args.hr_scale)
        print(
            f"[P1][{epoch:02d}/{args.phase1_epochs}] "
            f"loss={loss:.4f} | val_rgb_head_mae={val_rgb['mae']:.2f} rmse={val_rgb['rmse']:.2f}"
        )

    print("\n=== Phase 2: RGB-D training (rgb head + depth head) ===")
    for epoch in range(1, args.phase2_epochs + 1):
        loss = train_epoch_rgbd(
            model, rd_train_loader, opt, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            depth_loss_weight=args.depth_loss_weight
        )
        val_rd = evaluate_rgbd_heads(model, rd_val_loader, device, args.hr_mean, args.hr_scale)
        print(
            f"[P2][{epoch:02d}/{args.phase2_epochs}] loss={loss:.4f} | "
            f"val_rgb_head_mae={val_rd['rgb_head']['mae']:.2f} | "
            f"val_depth_head_mae={val_rd['depth_head']['mae']:.2f}"
        )

    save_path = Path(args.save_path)
    torch.save({"model": model.state_dict(), "args": vars(args)}, save_path)
    print(f"\n[OK] Saved model to {save_path.resolve()}")

    print("\n=== Test evaluation ===")
    ro_test_rgb = evaluate_rgb_head(model, ro_test_loader, device, args.hr_mean, args.hr_scale)
    rd_test = evaluate_rgbd_heads(model, rd_test_loader, device, args.hr_mean, args.hr_scale)

    print(f"[RGB-only TEST / rgb_head] MAE={ro_test_rgb['mae']:.2f} RMSE={ro_test_rgb['rmse']:.2f}")
    print(f"[RGB-D TEST / rgb_head]    MAE={rd_test['rgb_head']['mae']:.2f} RMSE={rd_test['rgb_head']['rmse']:.2f}")
    print(f"[RGB-D TEST / depth_head]  MAE={rd_test['depth_head']['mae']:.2f} RMSE={rd_test['depth_head']['rmse']:.2f}")


if __name__ == "__main__":
    main()
