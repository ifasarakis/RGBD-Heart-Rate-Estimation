#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Option B (v2) training: RGB-only (npy) + RGB-D (npz) with upgrades:
  1) HR normalization (predict normalized HR, report BPM metrics)
  2) Temporal attention pooling (instead of mean)
  3) Depth dropout during joint training (prevents "bad depth" from hurting)

Defaults:
  ./rgb_only_windows/index.csv  (columns: subject, hr, npy)
  ./DatasetOut_centerROI/index.csv        (columns: subject, hr, out_file)
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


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


class RGBOnlyNPYDataset(Dataset):
    def __init__(self, root: Path, split_subjects: List[str]):
        self.root = Path(root)
        idx = pd.read_csv(self.root / "index.csv")
        idx = idx[idx["subject"].isin(split_subjects)].reset_index(drop=True)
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
            # avoid rgb_only_windows/rgb_only_windows double join
            if str(p).lower().startswith(str(self.root.name).lower()):
                npy_path = self.root.parent / p
            else:
                npy_path = self.root / p

        rgb = np.load(npy_path)  # (3,90,96,96)
        rgb = to_float01_rgb(rgb).astype(np.float32)
        hr = float(row["hr"])

        return {
            "rgb": torch.from_numpy(rgb),
            "depth": None,
            "depth_available": torch.tensor(0.0, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
        }


class RGBDNPZDataset(Dataset):
    def __init__(self, root: Path, split_subjects: List[str]):
        self.root = Path(root)
        idx = pd.read_csv(self.root / "index.csv")
        idx = idx[idx["subject"].isin(split_subjects)].reset_index(drop=True)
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

        # RGB -> (3,T,H,W)
        if rgb.ndim == 4 and rgb.shape[0] == 3:
            rgb_chwt = rgb
        elif rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb_chwt = np.transpose(rgb, (3, 0, 1, 2))
        else:
            raise ValueError(f"Unexpected rgb shape {rgb.shape} in {p}")

        rgb_chwt = to_float01_rgb(rgb_chwt).astype(np.float32)

        # Depth -> (1,T,H,W)
        if depth.ndim == 4 and depth.shape[0] == 1:
            depth_1thw = depth
        elif depth.ndim == 3:
            depth_1thw = depth[None, ...]
        else:
            raise ValueError(f"Unexpected depth shape {depth.shape} in {p}")

        depth_1thw = to_float01_depth(depth_1thw).astype(np.float32)

        hr = float(row["hr"])
        return {
            "rgb": torch.from_numpy(rgb_chwt),
            "depth": torch.from_numpy(depth_1thw),
            "depth_available": torch.tensor(1.0, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
        }


def collate_mixed(batch: List[Dict]):
    rgbs = torch.stack([b["rgb"] for b in batch], dim=0)
    hrs = torch.stack([b["hr_bpm"] for b in batch], dim=0)
    dav = torch.stack([b["depth_available"] for b in batch], dim=0).view(-1, 1)

    any_depth = any(b["depth"] is not None for b in batch)
    if not any_depth:
        depth = None
    else:
        ref = next(b["depth"] for b in batch if b["depth"] is not None)
        depth_list = []
        for b in batch:
            depth_list.append(ref.new_zeros(ref.shape) if b["depth"] is None else b["depth"])
        depth = torch.stack(depth_list, dim=0)

    return {"rgb": rgbs, "depth": depth, "depth_available": dav, "hr_bpm": hrs}


class FrameCNN(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, feat_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.out_dim = feat_ch * 4 * 4

    def forward(self, x):
        return self.net(x)


class TemporalEncoderAttnPool(nn.Module):
    """
    Per-frame CNN + Transformer + attention pooling over time.
    Input: (B, C, T, H, W)
    Output: (B, d_model)
    """
    def __init__(self, in_ch: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dim_ff: int = 256):
        super().__init__()
        self.cnn = FrameCNN(in_ch=in_ch, feat_ch=128)
        self.fc = nn.Linear(self.cnn.out_dim, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu"
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # attention weights over T
        self.attn_score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B,T,C,H,W)
        x = x.view(B * T, C, H, W)
        f = self.cnn(x).view(B * T, -1)
        f = self.fc(f).view(B, T, -1)

        f = self.tr(f)
        f = self.norm(f)

        scores = self.attn_score(f).squeeze(-1)        # (B,T)
        w = torch.softmax(scores, dim=1).unsqueeze(-1) # (B,T,1)
        return (f * w).sum(dim=1)                      # (B,d_model)


class FusionHRModelV2(nn.Module):
    """
    Predicts normalized HR. Convert to BPM outside.
    """
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.rgb_enc = TemporalEncoderAttnPool(in_ch=3, d_model=d_model)
        self.dep_enc = TemporalEncoderAttnPool(in_ch=1, d_model=d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + 1, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, rgb, depth, depth_available):
        rgb_emb = self.rgb_enc(rgb)
        if depth is None:
            dep_emb = torch.zeros_like(rgb_emb)
        else:
            dep_emb = self.dep_enc(depth) * depth_available
        x = torch.cat([rgb_emb, dep_emb, depth_available], dim=1)
        return self.head(x).squeeze(1)  # normalized HR


def bpm_to_norm(hr_bpm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return (hr_bpm - mean) / scale


def norm_to_bpm(y_norm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return y_norm * scale + mean


def smooth_l1_norm(pred_norm, target_norm, delta_bpm: float, scale: float) -> torch.Tensor:
    beta = float(delta_bpm) / float(scale)
    return nn.SmoothL1Loss(beta=beta)(pred_norm, target_norm)


@torch.no_grad()
def evaluate(model, loader, device, hr_mean: float, hr_scale: float, force_depth_off: bool = False):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"]
        dav = batch["depth_available"].to(device)

        if force_depth_off:
            depth = None
            dav = torch.zeros_like(dav)

        if depth is not None:
            depth = depth.to(device)

        hr_bpm = batch["hr_bpm"].to(device)
        y_pred_norm = model(rgb, depth, dav)
        y_pred_bpm = norm_to_bpm(y_pred_norm, hr_mean, hr_scale)

        preds.append(y_pred_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())

    preds = np.concatenate(preds) if preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])
    mae = float(np.mean(np.abs(preds - trues))) if len(preds) else float("nan")
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2))) if len(preds) else float("nan")
    return {"mae": mae, "rmse": rmse}


def train_epoch(model, loader, opt, device, hr_mean: float, hr_scale: float, delta_bpm: float):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"]
        if depth is not None:
            depth = depth.to(device)
        dav = batch["depth_available"].to(device)

        hr_bpm = batch["hr_bpm"].to(device)
        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)
        y_pred = model(rgb, depth, dav)

        loss = smooth_l1_norm(y_pred, y_true, delta_bpm=delta_bpm, scale=hr_scale)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += float(loss.detach().cpu().item()) * rgb.shape[0]
        n += rgb.shape[0]
    return total / max(1, n)


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, collate_fn=collate_mixed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_only_root", type=str, default="./rgb_only_windows")
    ap.add_argument("--rgbd_root", type=str, default="./DatasetOut_centerROI")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--phase1_epochs", type=int, default=8)
    ap.add_argument("--phase2_epochs", type=int, default=25)

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--mix_ratio_rgbd", type=float, default=0.5)

    ap.add_argument("--depth_dropout_p", type=float, default=0.5)

    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)

    ap.add_argument("--save_path", type=str, default="./fusion_model_v2.pt")
    args = ap.parse_args()

    set_seed(args.seed)

    rgb_only_root = Path(args.rgb_only_root)
    rgbd_root = Path(args.rgbd_root)

    rgb_only_idx = pd.read_csv(rgb_only_root / "index.csv")
    rgb_only_subjects = sorted(rgb_only_idx["subject"].unique().tolist())
    ro_train, ro_val, ro_test = split_subjects(rgb_only_subjects, seed=args.seed)

    rgbd_idx = pd.read_csv(rgbd_root / "index.csv")
    rgbd_subjects = sorted(rgbd_idx["subject"].unique().tolist())
    rd_train, rd_val, rd_test = split_subjects(rgbd_subjects, seed=args.seed)

    print(f"[RGB-only] subjects: {len(rgb_only_subjects)} | train/val/test: {len(ro_train)}/{len(ro_val)}/{len(ro_test)}")
    print(f"[RGB-D]    subjects: {len(rgbd_subjects)} | train/val/test: {len(rd_train)}/{len(rd_val)}/{len(rd_test)}")

    ds_ro_train = RGBOnlyNPYDataset(rgb_only_root, ro_train)
    ds_ro_val   = RGBOnlyNPYDataset(rgb_only_root, ro_val)
    ds_ro_test  = RGBOnlyNPYDataset(rgb_only_root, ro_test)

    ds_rd_train = RGBDNPZDataset(rgbd_root, rd_train)
    ds_rd_val   = RGBDNPZDataset(rgbd_root, rd_val)
    ds_rd_test  = RGBDNPZDataset(rgbd_root, rd_test)

    ro_train_loader = make_loader(ds_ro_train, args.batch_size, True, args.num_workers)
    ro_val_loader   = make_loader(ds_ro_val,   args.batch_size, False, args.num_workers)
    ro_test_loader  = make_loader(ds_ro_test,  args.batch_size, False, args.num_workers)

    rd_train_loader = make_loader(ds_rd_train, args.batch_size, True, args.num_workers)
    rd_val_loader   = make_loader(ds_rd_val,   args.batch_size, False, args.num_workers)
    rd_test_loader  = make_loader(ds_rd_test,  args.batch_size, False, args.num_workers)

    device = torch.device(args.device)
    model = FusionHRModelV2(d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("\n=== Phase 1: RGB-only pretrain (normalized HR) ===")
    for epoch in range(1, args.phase1_epochs + 1):
        loss = train_epoch(model, ro_train_loader, opt, device, args.hr_mean, args.hr_scale, args.huber_delta_bpm)
        val_m = evaluate(model, ro_val_loader, device, args.hr_mean, args.hr_scale)
        print(f"[P1][{epoch:02d}/{args.phase1_epochs}] loss={loss:.4f} | val_mae={val_m['mae']:.2f} rmse={val_m['rmse']:.2f}")

    print("\n=== Phase 2: Joint training (mixed) + depth dropout ===")
    for epoch in range(1, args.phase2_epochs + 1):
        model.train()
        ro_iter = iter(ro_train_loader)
        rd_iter = iter(rd_train_loader)
        steps = max(len(ro_train_loader), len(rd_train_loader))

        total_loss, n_items = 0.0, 0
        for _ in range(steps):
            use_rgbd = (np.random.rand() < args.mix_ratio_rgbd)
            try:
                batch = next(rd_iter) if use_rgbd else next(ro_iter)
            except StopIteration:
                if use_rgbd:
                    rd_iter = iter(rd_train_loader); batch = next(rd_iter)
                else:
                    ro_iter = iter(ro_train_loader); batch = next(ro_iter)

            rgb = batch["rgb"].to(device)
            depth = batch["depth"]
            dav = batch["depth_available"].to(device)

            # depth dropout (only when depth exists)
            if depth is not None and float(dav.mean().item()) > 0.5 and (np.random.rand() < args.depth_dropout_p):
                depth = None
                dav = torch.zeros_like(dav)

            if depth is not None:
                depth = depth.to(device)

            hr_bpm = batch["hr_bpm"].to(device)
            y_true = bpm_to_norm(hr_bpm, args.hr_mean, args.hr_scale)
            y_pred = model(rgb, depth, dav)
            loss = smooth_l1_norm(y_pred, y_true, delta_bpm=args.huber_delta_bpm, scale=args.hr_scale)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.detach().cpu().item()) * rgb.shape[0]
            n_items += rgb.shape[0]

        loss_epoch = total_loss / max(1, n_items)
        ro_val_m = evaluate(model, ro_val_loader, device, args.hr_mean, args.hr_scale)
        rd_val_m = evaluate(model, rd_val_loader, device, args.hr_mean, args.hr_scale)

        print(f"[P2][{epoch:02d}/{args.phase2_epochs}] loss={loss_epoch:.4f} | "
              f"val_rgb_mae={ro_val_m['mae']:.2f} | val_rgbd_mae={rd_val_m['mae']:.2f}")

    torch.save({"model": model.state_dict(), "args": vars(args)}, Path(args.save_path))
    print(f"\n[OK] Saved model to {Path(args.save_path).resolve()}")

    print("\n=== Test evaluation ===")
    ro_test_m = evaluate(model, ro_test_loader, device, args.hr_mean, args.hr_scale)
    rd_test_m = evaluate(model, rd_test_loader, device, args.hr_mean, args.hr_scale)
    rd_test_rgbonly = evaluate(model, rd_test_loader, device, args.hr_mean, args.hr_scale, force_depth_off=True)

    print(f"[RGB-only TEST] MAE={ro_test_m['mae']:.2f} RMSE={ro_test_m['rmse']:.2f}")
    print(f"[RGB-D TEST]    MAE={rd_test_m['mae']:.2f} RMSE={rd_test_m['rmse']:.2f}")
    print(f"[RGB-D TEST (depth OFF diagnostic)] MAE={rd_test_rgbonly['mae']:.2f} RMSE={rd_test_rgbonly['rmse']:.2f}")


if __name__ == "__main__":
    main()