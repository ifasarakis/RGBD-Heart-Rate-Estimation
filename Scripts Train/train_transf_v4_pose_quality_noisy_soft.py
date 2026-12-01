#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_transf_v4_pose_quality_noisy_soft.py

Training script for Transformer_Model_Fusion_v4.py using the unified pose datasets,
based on the structure of train_dual_pose_all.py. This variant includes the noisy dataset
with a small sampling weight, while checkpoint selection is still based on QUALITY + Pierleoni only.

Datasets used:
    DatasetOut_pose_quality/    -> Orbbec RGB-D clean / quality-monitored dataset
    DatasetOut_pose_noisy/      -> Orbbec RGB-D noisy dataset, low training weight
    DatasetOut_pose_pierleoni/  -> Pierleoni RGB-only dataset with zero-depth placeholder

Expected index.csv columns:
    subject, clip, window_id, t_start, t_end, hr, depth_available, source, out_file

Expected NPZ keys:
    rgb              : (90, 96, 96, 3) uint8 OR (3, 90, 96, 96)
    depth            : (32, 96, 96) uint16 OR (1, 32, 96, 96)
    hr               : float32 scalar
    depth_available  : float32 scalar, 1.0 for Orbbec, 0.0 for Pierleoni
    source           : string

Model:
    Transformer_Model_Fusion_v4.FusionHRModelV4

Training phases:
    Phase 1: RGB pretrain on Pierleoni only, depth_available=0, rgb_quality=1
    Phase 2: RGB-D focused training on QUALITY + low-weight NOISY
    Phase 3: Mixed fine-tuning on Pierleoni + QUALITY + low-weight NOISY

Important:
    The noisy dataset is used for robustness training/evaluation, but not for best-checkpoint selection.

Recommended run:
    python train_transf_v4_pose_quality_only.py ^
        --quality_root ./DatasetOut_pose_quality ^
        --pierleoni_root ./DatasetOut_pose_pierleoni ^
        --save_path ./best_transf_v4_depth_ready_noisysoft.pt ^
        --log_path ./train_transf_v4_depth_ready_noisysoft_log.json ^
        --batch_size 8 ^
        --phase1_epochs 15 ^
        --phase2_epochs 35 ^
        --phase3_epochs 25 ^
        --w_pierleoni 1 ^
        --w_quality 4 ^
        --w_noisy 0.35 ^
        --lr 3e-4 ^
        --lr_phase2 2e-4 ^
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

from models.Transformer_Model_Fusion_v4 import FusionHRModelV4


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

class PoseFusionV4Dataset(Dataset):
    """
    Loads one unified pose dataset root.

    Returns:
        rgb:             (3, 90, 96, 96) float32
        depth:           (1, 32, 96, 96) float32
        depth_available: scalar float32
        rgb_quality:     scalar float32 in [0,1]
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
        default_rgb_quality: float = 1.0,
    ):
        self.root = Path(root)
        self.source_name = source_name
        self.default_rgb_quality = float(default_rgb_quality)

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
            default_da = 0.0 if "pierleoni" in source_name.lower() else 1.0
            df["depth_available"] = default_da

        if "source" not in df.columns:
            df["source"] = source_name

        if "rgb_quality" not in df.columns:
            df["rgb_quality"] = self.default_rgb_quality

        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_npz_path(self, out_file: str) -> Path:
        p = Path(str(out_file))
        if p.is_absolute():
            return p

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

        # Prefer stored NPZ rgb_quality if available; otherwise use index/default.
        if "rgb_quality" in z.files:
            rgb_quality = float(np.asarray(z["rgb_quality"]).reshape(-1)[0])
        else:
            rgb_quality = float(row.get("rgb_quality", self.default_rgb_quality))
        rgb_quality = float(np.clip(rgb_quality, 0.0, 1.0))

        source = str(row.get("source", self.source_name))

        return {
            "rgb": torch.from_numpy(rgb_cthw),
            "depth": torch.from_numpy(depth_1thw),
            "depth_available": torch.tensor(depth_available, dtype=torch.float32),
            "rgb_quality": torch.tensor(rgb_quality, dtype=torch.float32),
            "hr_bpm": torch.tensor(hr, dtype=torch.float32),
            "source": source,
        }


def collate_pose_v4(batch: List[Dict]) -> Dict:
    rgb = torch.stack([b["rgb"] for b in batch], dim=0)                    # (B,3,90,96,96)
    depth = torch.stack([b["depth"] for b in batch], dim=0)                # (B,1,32,96,96)
    da = torch.stack([b["depth_available"] for b in batch], dim=0).view(-1, 1)
    rq = torch.stack([b["rgb_quality"] for b in batch], dim=0).view(-1, 1)
    hr = torch.stack([b["hr_bpm"] for b in batch], dim=0)
    sources = [b["source"] for b in batch]
    return {"rgb": rgb, "depth": depth, "depth_available": da, "rgb_quality": rq, "hr_bpm": hr, "source": sources}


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
        collate_fn=collate_pose_v4,
        drop_last=False,
    )


def make_weighted_sampler_for_concat(
    datasets: Sequence[PoseFusionV4Dataset],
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
# Training / evaluation
# ============================================================

def maybe_jitter_rgb_quality(
    rgb_quality: torch.Tensor,
    depth_available: torch.Tensor,
    enabled: bool,
    q_min: float,
    q_max: float,
) -> torch.Tensor:
    """
    During RGB-D training, optionally randomize rgb_quality for samples that have depth.
    This teaches the V4 gate to use depth when RGB quality is low.
    """
    if not enabled:
        return rgb_quality
    q_min = float(np.clip(q_min, 0.0, 1.0))
    q_max = float(np.clip(q_max, q_min, 1.0))
    random_q = torch.empty_like(rgb_quality).uniform_(q_min, q_max)
    return torch.where(depth_available > 0.5, random_q, rgb_quality)


def train_epoch(
    model: FusionHRModelV4,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    hr_mean: float,
    hr_scale: float,
    huber_delta_bpm: float,
    jitter_rgb_quality: bool = False,
    jitter_min: float = 0.35,
    jitter_max: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].to(device, non_blocking=True)
        rgb_quality = batch["rgb_quality"].to(device, non_blocking=True)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)

        rgb_quality = maybe_jitter_rgb_quality(
            rgb_quality,
            depth_available,
            enabled=jitter_rgb_quality,
            q_min=jitter_min,
            q_max=jitter_max,
        )

        y_true = bpm_to_norm(hr_bpm, hr_mean, hr_scale)
        y_pred = model(rgb, depth, depth_available, rgb_quality)
        loss = smooth_l1_norm(y_pred, y_true, huber_delta_bpm, hr_scale)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = rgb.shape[0]
        total_loss += float(loss.detach().cpu()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


@torch.no_grad()
def evaluate(
    model: FusionHRModelV4,
    loader: DataLoader,
    device: torch.device,
    hr_mean: float,
    hr_scale: float,
    force_depth_off: bool = False,
    forced_rgb_quality: Optional[float] = None,
) -> Dict[str, float]:
    model.eval()
    preds, trues = [], []

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].to(device, non_blocking=True)
        rgb_quality = batch["rgb_quality"].to(device, non_blocking=True)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)

        if force_depth_off:
            depth_available = torch.zeros_like(depth_available)

        if forced_rgb_quality is not None:
            rgb_quality = torch.full_like(rgb_quality, float(forced_rgb_quality))

        y_pred_norm = model(rgb, depth, depth_available, rgb_quality)
        y_pred_bpm = norm_to_bpm(y_pred_norm, hr_mean, hr_scale)

        preds.append(y_pred_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())

    preds = np.concatenate(preds) if preds else np.array([])
    trues = np.concatenate(trues) if trues else np.array([])
    return mae_rmse(preds, trues)


def format_metrics(name: str, m: Dict[str, float]) -> str:
    return f"{name:<18} | MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} n={m['n']}"


# ============================================================
# CLI / main
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--quality_root", type=str, default="./DatasetOut_pose_quality")
    ap.add_argument("--noisy_root", type=str, default="./DatasetOut_pose_noisy")
    ap.add_argument("--pierleoni_root", type=str, default="./DatasetOut_pose_pierleoni")

    ap.add_argument("--save_path", type=str, default="./best_transf_v4_depth_ready_noisysoft.pt")
    ap.add_argument("--log_path", type=str, default="./train_transf_v4_depth_ready_noisysoft_log.json")

    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--phase1_epochs", type=int, default=10, help="RGB pretrain on Pierleoni")
    ap.add_argument("--phase2_epochs", type=int, default=20, help="RGB-D focused train on quality + low-weight noisy")
    ap.add_argument("--phase3_epochs", type=int, default=15, help="Mixed fine-tune on Pierleoni + quality + low-weight noisy")

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_phase2", type=float, default=2e-4)
    ap.add_argument("--lr_phase3", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)

    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)
    ap.add_argument("--hr_min", type=float, default=35.0)
    ap.add_argument("--hr_max", type=float, default=210.0)

    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--depth_dropout_p", type=float, default=0.10)

    # Default RGB quality if no rgb_quality exists in index/NPZ.
    ap.add_argument("--pierleoni_rgb_quality", type=float, default=1.0)
    ap.add_argument("--quality_rgb_quality", type=float, default=0.85)
    ap.add_argument("--noisy_rgb_quality", type=float, default=0.35)

    # Optional gate training augmentation.
    ap.add_argument("--jitter_rgb_quality", action="store_true", help="Randomize rgb_quality for depth-available training samples")
    ap.add_argument("--jitter_min", type=float, default=0.0)
    ap.add_argument("--jitter_max", type=float, default=1.0)

    # Oversampling weights for phase 3.
    ap.add_argument("--w_pierleoni", type=float, default=1.0)
    ap.add_argument("--w_quality", type=float, default=4.0)
    ap.add_argument("--w_noisy", type=float, default=0.35, help="Small sampling weight for noisy dataset")
    ap.add_argument("--phase3_epoch_size", type=int, default=0,
                    help="If >0, number of sampled windows per mixed epoch")

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    print(f"Device: {device}")
    print("Noisy dataset: INCLUDED for robustness training with small weight.")
    print("Checkpoint selection: based on QUALITY + Pierleoni validation only; noisy does not choose best weights.")

    roots = {
        "quality": Path(args.quality_root),
        "noisy": Path(args.noisy_root),
        "pierleoni": Path(args.pierleoni_root),
    }

    split_info = {}
    for name, root in roots.items():
        idx = pd.read_csv(root / "index.csv")
        idx["subject"] = idx["subject"].map(clean_subject)
        subjects = sorted(idx["subject"].unique().tolist())
        train_s, val_s, test_s = split_subjects(subjects, args.seed)
        split_info[name] = {"train": train_s, "val": val_s, "test": test_s}
        print(f"[{name.upper()}] subjects={len(subjects)} train/val/test={len(train_s)}/{len(val_s)}/{len(test_s)}")

    ds_train_quality = PoseFusionV4Dataset(
        roots["quality"], "quality", split_info["quality"]["train"],
        args.hr_min, args.hr_max, default_rgb_quality=args.quality_rgb_quality,
    )
    ds_val_quality = PoseFusionV4Dataset(
        roots["quality"], "quality", split_info["quality"]["val"],
        args.hr_min, args.hr_max, default_rgb_quality=args.quality_rgb_quality,
    )
    ds_test_quality = PoseFusionV4Dataset(
        roots["quality"], "quality", split_info["quality"]["test"],
        args.hr_min, args.hr_max, default_rgb_quality=args.quality_rgb_quality,
    )

    ds_train_noisy = PoseFusionV4Dataset(
        roots["noisy"], "noisy", split_info["noisy"]["train"],
        args.hr_min, args.hr_max, default_rgb_quality=args.noisy_rgb_quality,
    )
    ds_val_noisy = PoseFusionV4Dataset(
        roots["noisy"], "noisy", split_info["noisy"]["val"],
        args.hr_min, args.hr_max, default_rgb_quality=args.noisy_rgb_quality,
    )
    ds_test_noisy = PoseFusionV4Dataset(
        roots["noisy"], "noisy", split_info["noisy"]["test"],
        args.hr_min, args.hr_max, default_rgb_quality=args.noisy_rgb_quality,
    )

    ds_train_pier = PoseFusionV4Dataset(
        roots["pierleoni"], "pierleoni", split_info["pierleoni"]["train"],
        args.hr_min, args.hr_max, default_rgb_quality=args.pierleoni_rgb_quality,
    )
    ds_val_pier = PoseFusionV4Dataset(
        roots["pierleoni"], "pierleoni", split_info["pierleoni"]["val"],
        args.hr_min, args.hr_max, default_rgb_quality=args.pierleoni_rgb_quality,
    )
    ds_test_pier = PoseFusionV4Dataset(
        roots["pierleoni"], "pierleoni", split_info["pierleoni"]["test"],
        args.hr_min, args.hr_max, default_rgb_quality=args.pierleoni_rgb_quality,
    )

    print("\nWindow counts after HR filtering/split:")
    print(f"  train quality  : {len(ds_train_quality)}")
    print(f"  train noisy    : {len(ds_train_noisy)}")
    print(f"  train pierleoni: {len(ds_train_pier)}")
    print(f"  val quality    : {len(ds_val_quality)}")
    print(f"  val noisy      : {len(ds_val_noisy)}")
    print(f"  val pierleoni  : {len(ds_val_pier)}")

    loader_pier_train = make_loader(ds_train_pier, args.batch_size, True, args.num_workers)

    ds_train_rgbd_parts = [ds_train_quality, ds_train_noisy]
    ds_train_rgbd = ConcatDataset(ds_train_rgbd_parts)
    sampler_rgbd = make_weighted_sampler_for_concat(
        ds_train_rgbd_parts,
        weights_by_source_name={
            "quality": args.w_quality,
            "noisy": args.w_noisy,
        },
        epoch_size=len(ds_train_rgbd),
    )
    loader_rgbd_train = make_loader(ds_train_rgbd, args.batch_size, False, args.num_workers, sampler=sampler_rgbd)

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

    eval_loaders = {
        "PIER_VAL": make_loader(ds_val_pier, args.batch_size, False, args.num_workers),
        "QUAL_VAL": make_loader(ds_val_quality, args.batch_size, False, args.num_workers),
        "NOISY_VAL": make_loader(ds_val_noisy, args.batch_size, False, args.num_workers),
        "PIER_TEST": make_loader(ds_test_pier, args.batch_size, False, args.num_workers),
        "QUAL_TEST": make_loader(ds_test_quality, args.batch_size, False, args.num_workers),
        "NOISY_TEST": make_loader(ds_test_noisy, args.batch_size, False, args.num_workers),
    }

    model = FusionHRModelV4(d_model=args.d_model, depth_dropout_p=args.depth_dropout_p).to(device)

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
            metrics = evaluate(model, loader, device, args.hr_mean, args.hr_scale)
            metrics_rgb_only = evaluate(model, loader, device, args.hr_mean, args.hr_scale, force_depth_off=True)
            results[name] = {"fusion": metrics, "rgb_only_mode": metrics_rgb_only}
            print(format_metrics(name + " fusion", metrics))
            print(format_metrics(name + " rgb_offD", metrics_rgb_only))
        return results

    def update_best(eval_results: Dict[str, Dict], phase: str, epoch: int) -> None:
        nonlocal best_score, best_state

        q_fusion = eval_results.get("QUAL_VAL", {}).get("fusion", {}).get("mae", float("nan"))
        p_fusion = eval_results.get("PIER_VAL", {}).get("fusion", {}).get("mae", float("nan"))

        vals = [v for v in [q_fusion, p_fusion] if not math.isnan(v)]
        if not vals:
            return

        # Main target is quality validation; Pierleoni acts as RGB generalization stabilizer.
        score = q_fusion if not math.isnan(q_fusion) else float(np.mean(vals))
        if not math.isnan(p_fusion):
            score = 0.8 * score + 0.2 * p_fusion

        if score < best_score:
            best_score = score
            best_state = {
                "model": model.state_dict(),
                "args": vars(args),
                "splits": split_info,
                "best_score": best_score,
                "phase": phase,
                "epoch": epoch,
                "hr_mean": args.hr_mean,
                "hr_scale": args.hr_scale,
            }
            torch.save(best_state, args.save_path)
            print(f"[BEST] score={best_score:.3f} saved -> {args.save_path}")

    # ---------------- Phase 1: Pierleoni RGB pretrain ----------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print("\n=== Phase 1: RGB pretrain on Pierleoni only ===")
    for ep in range(1, args.phase1_epochs + 1):
        loss = train_epoch(
            model, loader_pier_train, optimizer, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            jitter_rgb_quality=False,
        )
        eval_results = run_eval(f"P1 epoch {ep}/{args.phase1_epochs}")
        update_best(eval_results, "phase1", ep)
        history["epochs"].append({"phase": "phase1", "epoch": ep, "loss": loss, "eval": eval_results})
        print(f"[P1][{ep:02d}/{args.phase1_epochs}] loss={loss:.5f}")

    # ---------------- Phase 2: Quality + low-weight noisy RGB-D ----------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_phase2, weight_decay=args.weight_decay)
    print("\n=== Phase 2: RGB-D focused training on QUALITY + low-weight NOISY ===")
    for ep in range(1, args.phase2_epochs + 1):
        loss = train_epoch(
            model, loader_rgbd_train, optimizer, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            jitter_rgb_quality=args.jitter_rgb_quality,
            jitter_min=args.jitter_min,
            jitter_max=args.jitter_max,
        )
        eval_results = run_eval(f"P2 epoch {ep}/{args.phase2_epochs}")
        update_best(eval_results, "phase2", ep)
        history["epochs"].append({"phase": "phase2", "epoch": ep, "loss": loss, "eval": eval_results})
        print(f"[P2][{ep:02d}/{args.phase2_epochs}] loss={loss:.5f}")

    # ---------------- Phase 3: Mixed fine-tuning ----------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_phase3, weight_decay=args.weight_decay)
    print("\n=== Phase 3: Mixed fine-tuning on Pierleoni + QUALITY + low-weight NOISY ===")
    for ep in range(1, args.phase3_epochs + 1):
        loss = train_epoch(
            model, loader_mixed_train, optimizer, device,
            args.hr_mean, args.hr_scale, args.huber_delta_bpm,
            jitter_rgb_quality=args.jitter_rgb_quality,
            jitter_min=args.jitter_min,
            jitter_max=args.jitter_max,
        )
        eval_results = run_eval(f"P3 epoch {ep}/{args.phase3_epochs}")
        update_best(eval_results, "phase3", ep)
        history["epochs"].append({"phase": "phase3", "epoch": ep, "loss": loss, "eval": eval_results})
        print(f"[P3][{ep:02d}/{args.phase3_epochs}] loss={loss:.5f}")

    if best_state is not None:
        print(f"\nBest model already saved to: {args.save_path}")
        print(f"Best score: {best_score:.3f}")
    else:
        torch.save({
            "model": model.state_dict(),
            "args": vars(args),
            "splits": split_info,
            "hr_mean": args.hr_mean,
            "hr_scale": args.hr_scale,
        }, args.save_path)
        print(f"\nSaved final model to: {args.save_path}")

    with open(args.log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training log saved to: {args.log_path}")

    print("\n=== Final evaluation with current weights ===")
    run_eval("final")


if __name__ == "__main__":
    main()
