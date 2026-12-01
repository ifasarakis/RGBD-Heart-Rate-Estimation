#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_dual_pose_all.py

Training script for unified pose-built HR datasets using dual_hr_model.py.

Designed for outputs from build_all_pose_datasets.py:

Dataset roots:
    DatasetOut_pose_quality/    -> Orbbec RGB-D clean / quality-monitored
    DatasetOut_pose_noisy/      -> Orbbec RGB-D noisy
    DatasetOut_pose_pierleoni/  -> Pierleoni RGB-only with zero-depth placeholder

Expected index.csv columns:
    subject, clip, window_id, t_start, t_end, hr,
    depth_available, source, out_file

Expected NPZ keys:
    rgb              : (90, 96, 96, 3) uint8 OR (3, 90, 96, 96)
    depth            : (32, 96, 96) uint16 OR (1, 32, 96, 96)
    hr               : float32 scalar
    depth_available  : float32 scalar, 1.0 for Orbbec, 0.0 for Pierleoni
    source           : string
    rgb_src          : int32 source frame indices
    depth_src        : int32 source depth frame indices, -1 for Pierleoni

Model:
    dual_hr_model.py

Training phases:
    Phase 1: RGB pretrain on Pierleoni only
    Phase 2: RGB-D focused training on QUALITY + low-weight NOISY
    Phase 3: Mixed fine-tuning on all datasets with oversampling

Checkpoint policy in this version:
    - NOISY may participate in training with low sampling weight.
    - NOISY is still evaluated as a robustness/stress test.
    - NOISY does NOT affect best-checkpoint selection.
    - Best weights are selected only from QUAL_VAL rgb_head/depth_head MAE.

Recommended first run for low-weight noisy training + quality-only checkpoint:
    python train_dual_pose_all.py `
    --quality_root ./DatasetOut_pose_quality `
    --noisy_root ./DatasetOut_pose_noisy `
    --pierleoni_root ./DatasetOut_pose_pierleoni `
    --save_path ./best_dual_pose_low_noisy_quality_ckpt.pt `
    --log_path ./train_dual_pose_low_noisy_quality_ckpt_log.json `
    --batch_size 8 `
    --phase1_epochs 15 `
    --phase2_epochs 25 `
    --phase3_epochs 25 `
    --phase2_rgb_loss_weight 1.0 `
    --phase2_depth_loss_weight 1.0 `
    --phase3_rgb_loss_weight 1.0 `
    --phase3_depth_loss_weight 1.0 `
    --w_pierleoni 1 `
    --w_quality 4 `
    --w_noisy 0.5 `
    --lr 3e-4 `
    --lr_phase2 2e-4 `
    --lr_phase3 1e-4
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from dual_hr_model import DualHRModel


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 123) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Basic utilities
# ============================================================

def clean_subject(s) -> str:
    return str(s).strip().upper()


def split_subjects(
    subjects: Sequence[str],
    seed: int,
    train_ratio: float = 0.72,
    val_ratio: float = 0.14,
) -> Tuple[List[str], List[str], List[str]]:
    subjects = sorted(set(clean_subject(s) for s in subjects))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    if n < 3:
        # For tiny datasets, keep at least something usable.
        return subjects, subjects, subjects

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))

    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train_s = subjects[:n_train]
    val_s = subjects[n_train:n_train + n_val]
    test_s = subjects[n_train + n_val:]

    if not test_s:
        test_s = val_s

    return train_s, val_s, test_s


def to_float01_rgb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255.0
    x = x.astype(np.float32)
    if x.max(initial=0.0) > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def to_float01_depth(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d)
    if d.dtype in (np.uint16, np.int16, np.uint32, np.int32):
        d = d.astype(np.float32) / 10000.0
    else:
        d = d.astype(np.float32)
        if d.max(initial=0.0) > 2.0:
            d = d / 10000.0
    return np.clip(d, 0.0, 1.0)


def bpm_to_norm(hr_bpm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return (hr_bpm - mean) / scale


def norm_to_bpm(y_norm: torch.Tensor, mean: float, scale: float) -> torch.Tensor:
    return y_norm * scale + mean


def smooth_l1_norm(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    delta_bpm: float,
    scale: float,
) -> torch.Tensor:
    beta = float(delta_bpm) / float(scale)
    return nn.SmoothL1Loss(beta=beta)(pred_norm, target_norm)


def mae_rmse(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    if len(pred) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "n": 0}
    return {
        "mae": float(np.mean(np.abs(pred - true))),
        "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "n": int(len(pred)),
    }


# ============================================================
# Dataset
# ============================================================

class PoseUnifiedHRDataset(Dataset):
    """
    Loads one unified pose dataset root.

    Returns:
        rgb:             (3, 90, 96, 96) float32
        depth:           (1, 32, 96, 96) float32
        depth_available: scalar float32
        hr_bpm:          scalar float32
        source:          string
    """

    def __init__(
        self,
        root: Path,
        source_name: str,
        subjects: Optional[Sequence[str]] = None,
        hr_min: float = 35.0,
        hr_max: float = 210.0,
    ):
        self.root = Path(root)
        self.source_name = source_name

        idx_path = self.root / "index.csv"
        if not idx_path.exists():
            raise FileNotFoundError(f"Missing index.csv: {idx_path}")

        df = pd.read_csv(idx_path)
        required = {"subject", "hr", "out_file"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{idx_path} missing columns: {sorted(missing)}")

        df = df.copy()
        df["subject"] = df["subject"].map(clean_subject)
        df["hr"] = pd.to_numeric(df["hr"], errors="coerce")
        df = df[df["hr"].notna()]
        df = df[(df["hr"] >= hr_min) & (df["hr"] <= hr_max)]

        if subjects is not None:
            subjects = set(clean_subject(s) for s in subjects)
            df = df[df["subject"].isin(subjects)]

        if "depth_available" not in df.columns:
            # Fallback: infer from source.
            default_da = 0.0 if "pierleoni" in source_name.lower() else 1.0
            df["depth_available"] = default_da

        if "source" not in df.columns:
            df["source"] = source_name

        df = df.reset_index(drop=True)
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_npz_path(self, out_file: str) -> Path:
        p = Path(str(out_file))
        if p.is_absolute():
            return p

        # Handles CSV paths that may already start with dataset root name.
        norm = str(p).replace("\\", "/")
        root_name = self.root.name.lower()
        if norm.lower().startswith(root_name + "/"):
            return self.root.parent / p

        return self.root / p

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        npz_path = self._resolve_npz_path(row["out_file"])

        if not npz_path.exists():
            raise FileNotFoundError(f"Missing npz: {npz_path}")

        z = np.load(npz_path, allow_pickle=True)

        rgb = np.asarray(z["rgb"])
        depth = np.asarray(z["depth"])

        # RGB -> (3,T,H,W)
        if rgb.ndim == 4 and rgb.shape[0] == 3:
            rgb_cthw = rgb
        elif rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb_cthw = np.transpose(rgb, (3, 0, 1, 2))
        else:
            raise ValueError(f"Unexpected rgb shape {rgb.shape} in {npz_path}")

        # Depth -> (1,T,H,W)
        if depth.ndim == 4 and depth.shape[0] == 1:
            depth_1thw = depth
        elif depth.ndim == 3:
            depth_1thw = depth[None, ...]
        else:
            raise ValueError(f"Unexpected depth shape {depth.shape} in {npz_path}")

        rgb_cthw = to_float01_rgb(rgb_cthw).astype(np.float32)
        depth_1thw = to_float01_depth(depth_1thw).astype(np.float32)

        hr = float(row["hr"])
        depth_available = float(row.get("depth_available", 1.0))
        source = str(row.get("source", self.source_name))

        return {
            "rgb": torch.from_numpy(rgb_cthw),
            "depth": torch.from_numpy(depth_1thw),
            "depth_available": torch.tensor(depth_available, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
            "source": source,
        }


def collate_pose(batch: List[Dict]) -> Dict:
    rgb = torch.stack([b["rgb"] for b in batch], dim=0)          # (B,3,90,96,96)
    depth = torch.stack([b["depth"] for b in batch], dim=0)      # (B,1,32,96,96)
    da = torch.stack([b["depth_available"] for b in batch], dim=0).view(-1, 1)
    hr = torch.stack([b["hr_bpm"] for b in batch], dim=0)
    sources = [b["source"] for b in batch]
    return {"rgb": rgb, "depth": depth, "depth_available": da, "hr_bpm": hr, "source": sources}


# ============================================================
# DataLoader helpers
# ============================================================

def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_pose,
        drop_last=False,
    )


def make_weighted_sampler_for_concat(
    datasets: Sequence[PoseUnifiedHRDataset],
    weights_by_source_name: Dict[str, float],
    epoch_size: Optional[int] = None,
) -> WeightedRandomSampler:
    weights: List[float] = []
    for ds in datasets:
        w = float(weights_by_source_name.get(ds.source_name, 1.0))
        weights.extend([w] * len(ds))

    if epoch_size is None:
        epoch_size = len(weights)

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=int(epoch_size),
        replacement=True,
    )


# ============================================================
# Train / evaluation
# ============================================================

def train_epoch_rgb_only(
    model: DualHRModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    hr_mean: float,
    hr_scale: float,
    huber_delta_bpm: float,
) -> float:
    """
    Trains only RGB branch. Used for Pierleoni pretraining.
    """
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)
        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)

        y_rgb, _ = model(rgb, None)
        loss = smooth_l1_norm(y_rgb, y_true, huber_delta_bpm, hr_scale)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = rgb.shape[0]
        total_loss += float(loss.detach().cpu()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


def train_epoch_rgbd(
    model: DualHRModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    hr_mean: float,
    hr_scale: float,
    huber_delta_bpm: float,
    rgb_loss_weight: float = 1.0,
    depth_loss_weight: float = 1.0,
) -> float:
    """
    Trains RGB and depth branches.
    Only samples with depth_available=1 contribute to depth loss.
    """
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].to(device, non_blocking=True).view(-1)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)
        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)

        y_rgb, y_depth = model(rgb, depth)

        loss_rgb = smooth_l1_norm(y_rgb, y_true, huber_delta_bpm, hr_scale)

        if y_depth is not None and torch.any(depth_available > 0.5):
            mask = depth_available > 0.5
            loss_depth = smooth_l1_norm(y_depth[mask], y_true[mask], huber_delta_bpm, hr_scale)
        else:
            loss_depth = torch.tensor(0.0, device=device)

        loss = rgb_loss_weight * loss_rgb + depth_loss_weight * loss_depth

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = rgb.shape[0]
        total_loss += float(loss.detach().cpu()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


@torch.no_grad()
def evaluate_dual(
    model: DualHRModel,
    loader: DataLoader,
    device: torch.device,
    hr_mean: float,
    hr_scale: float,
) -> Dict[str, Dict[str, float]]:
    model.eval()

    rgb_preds, depth_preds, trues = [], [], []
    has_depth_flags = []

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].view(-1).cpu().numpy()
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)

        y_rgb, y_depth = model(rgb, depth)
        rgb_bpm = norm_to_bpm(y_rgb, hr_mean, hr_scale)

        rgb_preds.append(rgb_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())
        has_depth_flags.append(depth_available)

        if y_depth is not None:
            depth_bpm = norm_to_bpm(y_depth, hr_mean, hr_scale)
            depth_preds.append(depth_bpm.detach().cpu().numpy())

    rgb_preds = np.concatenate(rgb_preds) if rgb_preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])
    has_depth_flags = np.concatenate(has_depth_flags) if has_depth_flags else np.array([])

    out = {
        "rgb_head": mae_rmse(rgb_preds, trues),
    }

    if depth_preds:
        depth_preds = np.concatenate(depth_preds)
        mask = has_depth_flags > 0.5
        out["depth_head"] = mae_rmse(depth_preds[mask], trues[mask]) if np.any(mask) else {"mae": float("nan"), "rmse": float("nan"), "n": 0}
    else:
        out["depth_head"] = {"mae": float("nan"), "rmse": float("nan"), "n": 0}

    return out


def format_metrics(name: str, metrics: Dict[str, Dict[str, float]]) -> str:
    rgb = metrics["rgb_head"]
    dep = metrics.get("depth_head", {"mae": float("nan"), "rmse": float("nan"), "n": 0})
    return (
        f"{name:<12} | "
        f"rgb_head MAE={rgb['mae']:.2f} RMSE={rgb['rmse']:.2f} n={rgb['n']} | "
        f"depth_head MAE={dep['mae']:.2f} RMSE={dep['rmse']:.2f} n={dep['n']}"
    )


# ============================================================
# Main
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--quality_root", type=str, default="./DatasetOut_pose_quality")
    ap.add_argument("--noisy_root", type=str, default="./DatasetOut_pose_noisy")
    ap.add_argument("--pierleoni_root", type=str, default="./DatasetOut_pose_pierleoni")

    ap.add_argument("--save_path", type=str, default="./best_dual_pose_all.pt")
    ap.add_argument("--log_path", type=str, default="./train_dual_pose_all_log.json")

    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)

    # More epochs for small RGB-D datasets.
    ap.add_argument("--phase1_epochs", type=int, default=15, help="RGB pretrain on Pierleoni")
    ap.add_argument("--phase2_epochs", type=int, default=60, help="RGB-D focused train on quality+noisy")
    ap.add_argument("--phase3_epochs", type=int, default=20, help="Mixed fine-tune on all datasets")

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_phase2", type=float, default=2e-4)
    ap.add_argument("--lr_phase3", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)

    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)
    ap.add_argument("--hr_min", type=float, default=35.0)
    ap.add_argument("--hr_max", type=float, default=210.0)

    # Loss weights.
    ap.add_argument("--phase2_rgb_loss_weight", type=float, default=0.7)
    ap.add_argument("--phase2_depth_loss_weight", type=float, default=1.3)
    ap.add_argument("--phase3_rgb_loss_weight", type=float, default=1.0)
    ap.add_argument("--phase3_depth_loss_weight", type=float, default=1.0)

    # Phase 2 source sampling weights.
    # Keep noisy data in training, but make it weaker than quality data.
    ap.add_argument("--phase2_quality_weight", type=float, default=1.0)
    ap.add_argument("--phase2_noisy_weight", type=float, default=0.5)

    # Phase 3 oversampling weights.
    ap.add_argument("--w_pierleoni", type=float, default=1.0)
    ap.add_argument("--w_quality", type=float, default=4.0)
    ap.add_argument("--w_noisy", type=float, default=0.5)

    # Optional custom epoch size for phase 3.
    ap.add_argument("--phase3_epoch_size", type=int, default=0,
                    help="If >0, number of sampled windows per mixed epoch")

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    print(f"Device: {device}")

    roots = {
        "quality": Path(args.quality_root),
        "noisy": Path(args.noisy_root),
        "pierleoni": Path(args.pierleoni_root),
    }

    # --------------------------------------------------------
    # Read subjects and create source-specific splits.
    # Important: subject IDs differ by dataset, so split per source.
    # --------------------------------------------------------
    split_info = {}
    for name, root in roots.items():
        idx = pd.read_csv(root / "index.csv")
        idx["subject"] = idx["subject"].map(clean_subject)
        subjects = sorted(idx["subject"].unique().tolist())
        train_s, val_s, test_s = split_subjects(subjects, args.seed)
        split_info[name] = {"train": train_s, "val": val_s, "test": test_s}
        print(f"[{name.upper()}] subjects={len(subjects)} train/val/test={len(train_s)}/{len(val_s)}/{len(test_s)}")

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------
    ds_train_quality = PoseUnifiedHRDataset(roots["quality"], "quality", split_info["quality"]["train"], args.hr_min, args.hr_max)
    ds_val_quality = PoseUnifiedHRDataset(roots["quality"], "quality", split_info["quality"]["val"], args.hr_min, args.hr_max)
    ds_test_quality = PoseUnifiedHRDataset(roots["quality"], "quality", split_info["quality"]["test"], args.hr_min, args.hr_max)

    ds_train_noisy = PoseUnifiedHRDataset(roots["noisy"], "noisy", split_info["noisy"]["train"], args.hr_min, args.hr_max)
    ds_val_noisy = PoseUnifiedHRDataset(roots["noisy"], "noisy", split_info["noisy"]["val"], args.hr_min, args.hr_max)
    ds_test_noisy = PoseUnifiedHRDataset(roots["noisy"], "noisy", split_info["noisy"]["test"], args.hr_min, args.hr_max)

    ds_train_pier = PoseUnifiedHRDataset(roots["pierleoni"], "pierleoni", split_info["pierleoni"]["train"], args.hr_min, args.hr_max)
    ds_val_pier = PoseUnifiedHRDataset(roots["pierleoni"], "pierleoni", split_info["pierleoni"]["val"], args.hr_min, args.hr_max)
    ds_test_pier = PoseUnifiedHRDataset(roots["pierleoni"], "pierleoni", split_info["pierleoni"]["test"], args.hr_min, args.hr_max)

    print("\nWindow counts after HR filtering/split:")
    print(f"  train quality  : {len(ds_train_quality)}")
    print(f"  train noisy    : {len(ds_train_noisy)}")
    print(f"  train pierleoni: {len(ds_train_pier)}")
    print(f"  val quality    : {len(ds_val_quality)}")
    print(f"  val noisy      : {len(ds_val_noisy)}")
    print(f"  val pierleoni  : {len(ds_val_pier)}")

    # --------------------------------------------------------
    # Loaders
    # --------------------------------------------------------
    loader_pier_train = make_loader(ds_train_pier, args.batch_size, True, args.num_workers)

    ds_train_rgbd_parts = [ds_train_quality, ds_train_noisy]
    ds_train_rgbd = ConcatDataset(ds_train_rgbd_parts)
    phase2_epoch_size = len(ds_train_rgbd)
    sampler_rgbd = make_weighted_sampler_for_concat(
        ds_train_rgbd_parts,
        weights_by_source_name={
            "quality": args.phase2_quality_weight,
            "noisy": args.phase2_noisy_weight,
        },
        epoch_size=phase2_epoch_size,
    )
    loader_rgbd_train = make_loader(ds_train_rgbd, args.batch_size, False, args.num_workers, sampler=sampler_rgbd)
    print(
        f"Phase 2 sampling weights: quality={args.phase2_quality_weight}, "
        f"noisy={args.phase2_noisy_weight}"
    )

    ds_train_mixed_parts = [ds_train_pier, ds_train_quality, ds_train_noisy]
    ds_train_mixed = ConcatDataset(ds_train_mixed_parts)

    phase3_epoch_size = args.phase3_epoch_size if args.phase3_epoch_size > 0 else len(ds_train_mixed)
    sampler_mixed = make_weighted_sampler_for_concat(
        ds_train_mixed_parts,
        weights_by_source_name={
            "pierleoni": args.w_pierleoni,
            "quality": args.w_quality,
            "noisy": args.w_noisy,
        },
        epoch_size=phase3_epoch_size,
    )
    loader_mixed_train = make_loader(ds_train_mixed, args.batch_size, False, args.num_workers, sampler=sampler_mixed)

    # Evaluation loaders.
    eval_loaders = {
        "PIER_VAL": make_loader(ds_val_pier, args.batch_size, False, args.num_workers),
        "QUAL_VAL": make_loader(ds_val_quality, args.batch_size, False, args.num_workers),
        "NOISY_VAL": make_loader(ds_val_noisy, args.batch_size, False, args.num_workers),
        "PIER_TEST": make_loader(ds_test_pier, args.batch_size, False, args.num_workers),
        "QUAL_TEST": make_loader(ds_test_quality, args.batch_size, False, args.num_workers),
        "NOISY_TEST": make_loader(ds_test_noisy, args.batch_size, False, args.num_workers),
    }

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = DualHRModel(d_model=128).to(device)

    history = {
        "args": vars(args),
        "splits": split_info,
        "epochs": [],
    }

    best_score = float("inf")
    best_state = None

    def run_eval(epoch_name: str) -> Dict[str, Dict]:
        print(f"\n--- Evaluation: {epoch_name} ---")
        results = {}
        for name, loader in eval_loaders.items():
            metrics = evaluate_dual(model, loader, device, args.hr_mean, args.hr_scale)
            results[name] = metrics
            print(format_metrics(name, metrics))
        return results

    def update_best(eval_results: Dict[str, Dict], phase: str, epoch: int) -> None:
        nonlocal best_score, best_state

        # QUALITY-ONLY CHECKPOINT SELECTION.
        # Noisy validation is intentionally ignored here.
        # Noisy can participate in training with low weight and is still evaluated,
        # but it must not determine which weights are saved.
        q = eval_results.get("QUAL_VAL", {})

        vals = []
        for head in ["rgb_head", "depth_head"]:
            v = q.get(head, {}).get("mae", float("nan"))
            if not math.isnan(v):
                vals.append(v)

        if not vals:
            return

        score = float(np.mean(vals))
        if score < best_score:
            best_score = score
            best_state = {
                "model": model.state_dict(),
                "args": vars(args),
                "best_score": best_score,
                "phase": phase,
                "epoch": epoch,
                "hr_mean": args.hr_mean,
                "hr_scale": args.hr_scale,
                "splits": split_info,
                "checkpoint_selection": "QUAL_VAL only; NOISY_VAL ignored",
            }
            torch.save(best_state, args.save_path)
            print(f"[SAVE] New best QUALITY-only model: {args.save_path} | score={best_score:.3f}")

    # --------------------------------------------------------
    # Phase 1: RGB pretrain on Pierleoni
    # --------------------------------------------------------
    print("\n================ PHASE 1: RGB pretrain on Pierleoni ================")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for ep in range(1, args.phase1_epochs + 1):
        loss = train_epoch_rgb_only(
            model, loader_pier_train, opt, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
        )
        print(f"[P1][{ep:03d}/{args.phase1_epochs}] loss={loss:.5f}")

        eval_results = run_eval(f"P1 epoch {ep}")
        history["epochs"].append({"phase": "phase1", "epoch": ep, "loss": loss, "eval": eval_results})
        update_best(eval_results, "phase1", ep)

    # --------------------------------------------------------
    # Phase 2: RGB-D focused training on quality + low-weight noisy
    # --------------------------------------------------------
    print("\n================ PHASE 2: RGB-D focused training (low-weight noisy) ================")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_phase2, weight_decay=args.weight_decay)

    for ep in range(1, args.phase2_epochs + 1):
        loss = train_epoch_rgbd(
            model, loader_rgbd_train, opt, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            rgb_loss_weight=args.phase2_rgb_loss_weight,
            depth_loss_weight=args.phase2_depth_loss_weight,
        )
        print(f"[P2][{ep:03d}/{args.phase2_epochs}] loss={loss:.5f}")

        eval_results = run_eval(f"P2 epoch {ep}")
        history["epochs"].append({"phase": "phase2", "epoch": ep, "loss": loss, "eval": eval_results})
        update_best(eval_results, "phase2", ep)

    # --------------------------------------------------------
    # Phase 3: Mixed fine-tuning with oversampling
    # --------------------------------------------------------
    print("\n================ PHASE 3: Mixed fine-tuning ================")
    print(f"Oversampling weights: pierleoni={args.w_pierleoni}, quality={args.w_quality}, noisy={args.w_noisy}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_phase3, weight_decay=args.weight_decay)

    for ep in range(1, args.phase3_epochs + 1):
        loss = train_epoch_rgbd(
            model, loader_mixed_train, opt, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            rgb_loss_weight=args.phase3_rgb_loss_weight,
            depth_loss_weight=args.phase3_depth_loss_weight,
        )
        print(f"[P3][{ep:03d}/{args.phase3_epochs}] loss={loss:.5f}")

        eval_results = run_eval(f"P3 epoch {ep}")
        history["epochs"].append({"phase": "phase3", "epoch": ep, "loss": loss, "eval": eval_results})
        update_best(eval_results, "phase3", ep)

    # --------------------------------------------------------
    # Final test with best model
    # --------------------------------------------------------
    if best_state is not None:
        model.load_state_dict(best_state["model"])
        print(f"\nLoaded best model from phase={best_state['phase']} epoch={best_state['epoch']} score={best_state['best_score']:.3f}")

    final_results = run_eval("FINAL BEST")
    history["final"] = final_results
    history["best_score"] = best_score

    with open(args.log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nSaved log: {args.log_path}")
    print(f"Saved best model: {args.save_path}")
    print("Checkpoint selection used QUAL_VAL only. NOISY_VAL was evaluation-only for saving.")


if __name__ == "__main__":
    main()
