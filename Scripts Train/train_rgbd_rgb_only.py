#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_rgbd_rgb_only.py

Train ONLY on your RGB-D dataset (DatasetOut_centerROI), using ONLY the RGB stream.
- Depth is ignored entirely.
- Subject-level split (train/val/test).
- Predicts normalized HR for stability; reports BPM MAE/RMSE.

Expected DatasetOut_centerROI/index.csv columns:
  subject, hr, out_file

NPZ expected keys:
  rgb: (90,96,96,3) uint8  OR (3,90,96,96) uint8/float
  depth can exist but is ignored.

Run:
  python train_rgbd_rgb_only.py --rgbd_root "C:\\Users\\fas\\Desktop\\Project Files 2\\DatasetOut_centerROI"
"""

import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# -------------------------
# Utils
# -------------------------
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


def bpm_to_norm(hr_bpm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return (hr_bpm - mean) / scale


def norm_to_bpm(y_norm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return y_norm * scale + mean


def smooth_l1_norm(pred_norm, target_norm, delta_bpm: float, scale: float) -> torch.Tensor:
    beta = float(delta_bpm) / float(scale)
    return nn.SmoothL1Loss(beta=beta)(pred_norm, target_norm)


# -------------------------
# Dataset
# -------------------------
class RGBD_RGBOnly_Dataset(Dataset):
    """
    Loads rgb from npz referenced in index.csv 'out_file'.
    Robust path handling if CSV contains prefixes like DatasetOut\\...
    """
    def __init__(self, root: Path, split_subjects: List[str]):
        self.root = Path(root)
        idx = pd.read_csv(self.root / "index.csv")
        idx = idx[idx["subject"].isin(split_subjects)].reset_index(drop=True)
        if "out_file" not in idx.columns:
            raise ValueError("RGB-D index.csv must contain column 'out_file'.")
        if "hr" not in idx.columns:
            raise ValueError("RGB-D index.csv must contain column 'hr'.")
        self.df = idx

    def __len__(self):
        return len(self.df)

    def _resolve_npz(self, rel: str) -> Path:
        rel = str(rel).replace("/", "\\")
        # Strip known prefixes if CSV includes them (old root names)
        for prefix in ["DatasetOut\\", "DatasetOut_centerROI\\"]:
            if rel.lower().startswith(prefix.lower()):
                rel = rel[len(prefix):]
        p = Path(rel)
        if p.is_absolute():
            return p
        return self.root / p

    def __getitem__(self, i: int) -> Dict:
        row = self.df.iloc[i]
        npz_path = self._resolve_npz(row["out_file"])
        z = np.load(npz_path)

        rgb = np.asarray(z["rgb"])

        # Accept THWC or CTHW
        if rgb.ndim == 4 and rgb.shape[0] == 3:
            rgb_cthw = rgb
        elif rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb_cthw = np.transpose(rgb, (3, 0, 1, 2))
        else:
            raise ValueError(f"Unexpected rgb shape {rgb.shape} in {npz_path}")

        rgb_cthw = to_float01_rgb(rgb_cthw).astype(np.float32)  # (3,90,96,96)
        hr = float(row["hr"])

        return {
            "rgb": torch.from_numpy(rgb_cthw),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
        }


def collate_rgb_only(batch: List[Dict]) -> Dict:
    rgbs = torch.stack([b["rgb"] for b in batch], dim=0)      # (B,3,T,H,W)
    hrs = torch.stack([b["hr_bpm"] for b in batch], dim=0)    # (B,)
    return {"rgb": rgbs, "hr_bpm": hrs}


# -------------------------
# Model
# -------------------------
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
    (B,C,T,H,W) -> (B,d_model)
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


class HRRegressorRGBOnly(nn.Module):
    """
    Predicts normalized HR.
    """
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.enc = TemporalEncoderAttnPool(in_ch=3, d_model=d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, rgb):
        emb = self.enc(rgb)
        return self.head(emb).squeeze(1)


# -------------------------
# Train / Eval
# -------------------------
@torch.no_grad()
def evaluate(model, loader, device, hr_mean: float, hr_scale: float):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        rgb = batch["rgb"].to(device)
        hr = batch["hr_bpm"].to(device)

        y_pred_norm = model(rgb)
        y_pred_bpm = norm_to_bpm(y_pred_norm, hr_mean, hr_scale)

        preds.append(y_pred_bpm.detach().cpu().numpy())
        trues.append(hr.detach().cpu().numpy())

    preds = np.concatenate(preds) if preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])
    mae = float(np.mean(np.abs(preds - trues))) if len(preds) else float("nan")
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2))) if len(preds) else float("nan")
    return {"mae": mae, "rmse": rmse}


def train_one_epoch(model, loader, opt, device, hr_mean: float, hr_scale: float, delta_bpm: float):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        hr = batch["hr_bpm"].to(device)

        y_true_norm = bpm_to_norm(hr, hr_mean, hr_scale)
        y_pred_norm = model(rgb)

        loss = smooth_l1_norm(y_pred_norm, y_true_norm, delta_bpm=delta_bpm, scale=hr_scale)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total += float(loss.detach().cpu().item()) * rgb.shape[0]
        n += rgb.shape[0]
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgbd_root", type=str, required=True, help="Path to DatasetOut_centerROI")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)

    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)

    ap.add_argument("--save_path", type=str, default="./rgbd_rgb_only.pt")
    args = ap.parse_args()

    set_seed(args.seed)

    rgbd_root = Path(args.rgbd_root)
    idx = pd.read_csv(rgbd_root / "index.csv")
    subjects = sorted(idx["subject"].unique().tolist())
    tr_sub, va_sub, te_sub = split_subjects(subjects, seed=args.seed)

    print(f"[RGB-D RGB-only] subjects: {len(subjects)} | train/val/test: {len(tr_sub)}/{len(va_sub)}/{len(te_sub)}")

    ds_tr = RGBD_RGBOnly_Dataset(rgbd_root, tr_sub)
    ds_va = RGBD_RGBOnly_Dataset(rgbd_root, va_sub)
    ds_te = RGBD_RGBOnly_Dataset(rgbd_root, te_sub)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,  num_workers=args.num_workers,
                       pin_memory=True, collate_fn=collate_rgb_only)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                       pin_memory=True, collate_fn=collate_rgb_only)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                       pin_memory=True, collate_fn=collate_rgb_only)

    device = torch.device(args.device)
    model = HRRegressorRGBOnly(d_model=128).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    best_mae = float("inf")
    best_state = None

    print("\n=== Training (RGB-D RGB only) ===")
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, dl_tr, opt, device, args.hr_mean, args.hr_scale, args.huber_delta_bpm)
        val_m = evaluate(model, dl_va, device, args.hr_mean, args.hr_scale)
        sched.step(val_m["mae"])

        if val_m["mae"] < best_mae:
            best_mae = val_m["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        lr_now = opt.param_groups[0]["lr"]
        print(f"[{epoch:02d}/{args.epochs}] loss={loss:.4f} | val_mae={val_m['mae']:.2f} rmse={val_m['rmse']:.2f} | lr={lr_now:.2e}")

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save({"model": model.state_dict(), "args": vars(args)}, Path(args.save_path))
    print(f"\n[OK] Saved model to {Path(args.save_path).resolve()} (best val MAE={best_mae:.2f})")

    print("\n=== Test evaluation ===")
    te = evaluate(model, dl_te, device, args.hr_mean, args.hr_scale)
    print(f"[RGB-D TEST (RGB only)] MAE={te['mae']:.2f} RMSE={te['rmse']:.2f}")


if __name__ == "__main__":
    main()