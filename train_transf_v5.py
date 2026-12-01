#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_transf_v5.py

Transformer Fusion v5 training script for the current HR RGB-D pose datasets.

Important design decision:
- NO temporal interpolation.
- Keeps DatasetBuilder frame counts unchanged:
    RGB   : (90, 96, 96, 3) or (3, 90, 96, 96)
    Depth : (32, 96, 96)    or (1, 32, 96, 96)
- Uses optional ON-THE-FLY augmentation during training only.
- Includes optional Optuna mode for hyperparameter search.

Expected dataset roots:
    DatasetOut_pose_quality/
    DatasetOut_pose_pierleoni/
    optionally DatasetOut_pose_noisy/

Expected index.csv columns:
    subject, hr, out_file
Optional columns:
    depth_available, source

Run normal training:
    python train_transf_v5.py ^
        --quality_root ./DatasetOut_pose_quality ^
        --pierleoni_root ./DatasetOut_pose_pierleoni ^
        --save_path ./best_transf_v5.pt

Run Optuna search:
    python train_transf_v5.py ^
        --quality_root ./DatasetOut_pose_quality ^
        --pierleoni_root ./DatasetOut_pose_pierleoni ^
        --optuna --n_trials 40
"""

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

try:
    import optuna
except ImportError:
    optuna = None

from Transformer_Model_Fusion_v4 import FusionHRModelV4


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


def split_subjects(subjects: Sequence[str], seed: int, train_ratio: float = 0.72, val_ratio: float = 0.14):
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
        x = x.astype(np.float32) / 255.0
    else:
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


def smooth_l1_norm(pred_norm, target_norm, delta_bpm: float, scale: float) -> torch.Tensor:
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
# On-the-fly augmentation, training only
# ============================================================

class HRAugmentConfig:
    def __init__(
        self,
        enabled: bool = True,
        rgb_brightness: float = 0.10,
        rgb_contrast: float = 0.10,
        rgb_noise_std: float = 0.008,
        rgb_low_light_prob: float = 0.10,
        rgb_blur_prob: float = 0.05,
        depth_noise_mm: float = 8.0,
        depth_hole_prob: float = 0.01,
        depth_scale_jitter: float = 0.01,
        roi_drift_px: int = 2,
        copy_check_min_rgb_mae: float = 0.0005,
        copy_check_min_depth_mae: float = 0.00005,
    ):
        self.enabled = bool(enabled)
        self.rgb_brightness = float(rgb_brightness)
        self.rgb_contrast = float(rgb_contrast)
        self.rgb_noise_std = float(rgb_noise_std)
        self.rgb_low_light_prob = float(rgb_low_light_prob)
        self.rgb_blur_prob = float(rgb_blur_prob)
        self.depth_noise_mm = float(depth_noise_mm)
        self.depth_hole_prob = float(depth_hole_prob)
        self.depth_scale_jitter = float(depth_scale_jitter)
        self.roi_drift_px = int(roi_drift_px)
        self.copy_check_min_rgb_mae = float(copy_check_min_rgb_mae)
        self.copy_check_min_depth_mae = float(copy_check_min_depth_mae)


def _roll_hw(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    # x is C,T,H,W. Roll and zero-fill exposed borders to avoid wrap-around artifacts.
    if dx == 0 and dy == 0:
        return x
    y = np.roll(x, shift=(dy, dx), axis=(-2, -1))
    if dy > 0:
        y[..., :dy, :] = 0
    elif dy < 0:
        y[..., dy:, :] = 0
    if dx > 0:
        y[..., :, :dx] = 0
    elif dx < 0:
        y[..., :, dx:] = 0
    return y


def augment_rgb_depth(rgb: np.ndarray, depth: np.ndarray, cfg: HRAugmentConfig, rng: np.random.Generator):
    """Augments RGB and depth without changing temporal length.

    rgb   : (3,90,H,W), float [0,1]
    depth : (1,32,H,W), float [0,1]
    """
    if not cfg.enabled:
        return rgb, depth, 1.0, {"ops": ["none"]}

    rgb0 = rgb.copy()
    dep0 = depth.copy()
    ops = []

    # Small shared ROI drift, same spatial shift direction for RGB and depth.
    if cfg.roi_drift_px > 0:
        dx = int(rng.integers(-cfg.roi_drift_px, cfg.roi_drift_px + 1))
        dy = int(rng.integers(-cfg.roi_drift_px, cfg.roi_drift_px + 1))
        if dx != 0 or dy != 0:
            rgb = _roll_hw(rgb, dy, dx)
            depth = _roll_hw(depth, dy, dx)
            ops.append(f"roi_drift(dx={dx},dy={dy})")

    # RGB brightness / contrast, kept mild because rPPG is color-sensitive.
    if cfg.rgb_brightness > 0:
        b = float(rng.uniform(-cfg.rgb_brightness, cfg.rgb_brightness))
        rgb = rgb + b
        ops.append(f"rgb_brightness({b:.4f})")

    if cfg.rgb_contrast > 0:
        c = float(rng.uniform(1.0 - cfg.rgb_contrast, 1.0 + cfg.rgb_contrast))
        rgb = (rgb - 0.5) * c + 0.5
        ops.append(f"rgb_contrast({c:.4f})")

    if rng.random() < cfg.rgb_low_light_prob:
        factor = float(rng.uniform(0.35, 0.75))
        rgb = rgb * factor
        ops.append(f"rgb_low_light({factor:.4f})")

    if cfg.rgb_noise_std > 0:
        noise = rng.normal(0.0, cfg.rgb_noise_std, size=rgb.shape).astype(np.float32)
        rgb = rgb + noise
        ops.append(f"rgb_noise(std={cfg.rgb_noise_std:.4f})")

    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    if rng.random() < cfg.rgb_blur_prob:
        # Apply mild blur per frame.
        out = np.empty_like(rgb)
        for t in range(rgb.shape[1]):
            frame = np.transpose(rgb[:, t], (1, 2, 0))
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
            out[:, t] = np.transpose(frame, (2, 0, 1))
        rgb = out
        ops.append("rgb_mild_blur")

    # Depth noise in millimeters. Since normalized depth uses /10000, convert mm to normalized units.
    if cfg.depth_noise_mm > 0:
        sigma = cfg.depth_noise_mm / 10000.0
        depth = depth + rng.normal(0.0, sigma, size=depth.shape).astype(np.float32)
        ops.append(f"depth_noise_mm({cfg.depth_noise_mm:.2f})")

    if cfg.depth_scale_jitter > 0:
        s = float(rng.uniform(1.0 - cfg.depth_scale_jitter, 1.0 + cfg.depth_scale_jitter))
        depth = depth * s
        ops.append(f"depth_scale({s:.4f})")

    if cfg.depth_hole_prob > 0:
        mask = rng.random(depth.shape) < cfg.depth_hole_prob
        if mask.any():
            depth = depth.copy()
            depth[mask] = 0.0
            ops.append(f"depth_holes(p={cfg.depth_hole_prob:.4f})")

    depth = np.clip(depth, 0.0, 1.0).astype(np.float32)

    rgb_mae = float(np.mean(np.abs(rgb - rgb0)))
    dep_mae = float(np.mean(np.abs(depth - dep0)))

    # Copy-check: if augmentation barely changed anything, force a tiny RGB brightness perturbation.
    if rgb_mae < cfg.copy_check_min_rgb_mae and dep_mae < cfg.copy_check_min_depth_mae:
        rgb = np.clip(rgb + 0.01, 0.0, 1.0).astype(np.float32)
        rgb_mae = float(np.mean(np.abs(rgb - rgb0)))
        ops.append("copy_check_forced_rgb_delta")

    # Approximate RGB quality after augmentation.
    # Low light / blur / high noise lower it. Clean RGB remains near 1.
    rgb_quality = 1.0
    if any("low_light" in op for op in ops):
        rgb_quality -= 0.35
    if any("blur" in op for op in ops):
        rgb_quality -= 0.15
    rgb_quality -= min(0.25, cfg.rgb_noise_std * 5.0)
    rgb_quality = float(np.clip(rgb_quality, 0.05, 1.0))

    return rgb, depth, rgb_quality, {"ops": ops, "rgb_mae": rgb_mae, "depth_mae": dep_mae}


# ============================================================
# Dataset
# ============================================================

class PoseFusionDataset(Dataset):
    def __init__(
        self,
        root: Path,
        source_name: str,
        subjects: Optional[Sequence[str]],
        hr_min: float,
        hr_max: float,
        augment: bool = False,
        aug_cfg: Optional[HRAugmentConfig] = None,
        seed: int = 123,
    ):
        self.root = Path(root)
        self.source_name = source_name
        self.augment = bool(augment)
        self.aug_cfg = aug_cfg or HRAugmentConfig(enabled=False)
        self.seed = int(seed)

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
            df["depth_available"] = 0.0 if "pierleoni" in source_name.lower() else 1.0
        if "source" not in df.columns:
            df["source"] = source_name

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
        z = np.load(npz_path, allow_pickle=True)

        rgb = np.asarray(z["rgb"])
        depth = np.asarray(z["depth"])

        if rgb.ndim == 4 and rgb.shape[0] == 3:
            rgb_cthw = rgb
        elif rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb_cthw = np.transpose(rgb, (3, 0, 1, 2))
        else:
            raise ValueError(f"Unexpected rgb shape {rgb.shape} in {npz_path}")

        if depth.ndim == 4 and depth.shape[0] == 1:
            depth_1thw = depth
        elif depth.ndim == 3:
            depth_1thw = depth[None, ...]
        else:
            raise ValueError(f"Unexpected depth shape {depth.shape} in {npz_path}")

        rgb_cthw = to_float01_rgb(rgb_cthw).astype(np.float32)
        depth_1thw = to_float01_depth(depth_1thw).astype(np.float32)
        rgb_quality = 1.0
        aug_meta = {"ops": ["none"]}

        if self.augment:
            rng = np.random.default_rng(self.seed + idx + random.randint(0, 10_000_000))
            rgb_cthw, depth_1thw, rgb_quality, aug_meta = augment_rgb_depth(rgb_cthw, depth_1thw, self.aug_cfg, rng)

        return {
            "rgb": torch.from_numpy(rgb_cthw),
            "depth": torch.from_numpy(depth_1thw),
            "depth_available": torch.tensor(float(row.get("depth_available", 1.0)), dtype=torch.float32),
            "rgb_quality": torch.tensor(float(rgb_quality), dtype=torch.float32),
            "hr_bpm": torch.tensor(float(row["hr"]), dtype=torch.float32),
            "source": str(row.get("source", self.source_name)),
            "aug_meta": aug_meta,
        }


def collate_pose(batch: List[Dict]) -> Dict:
    return {
        "rgb": torch.stack([b["rgb"] for b in batch], dim=0),
        "depth": torch.stack([b["depth"] for b in batch], dim=0),
        "depth_available": torch.stack([b["depth_available"] for b in batch], dim=0).view(-1, 1),
        "rgb_quality": torch.stack([b["rgb_quality"] for b in batch], dim=0).view(-1, 1),
        "hr_bpm": torch.stack([b["hr_bpm"] for b in batch], dim=0),
        "source": [b["source"] for b in batch],
    }


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, sampler=None) -> DataLoader:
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


def make_weighted_sampler_for_concat(datasets: Sequence[PoseFusionDataset], weights: Dict[str, float], epoch_size: Optional[int] = None):
    sample_weights = []
    for ds in datasets:
        w = float(weights.get(ds.source_name, 1.0))
        sample_weights.extend([w] * len(ds))
    if epoch_size is None:
        epoch_size = len(sample_weights)
    return WeightedRandomSampler(torch.DoubleTensor(sample_weights), num_samples=int(epoch_size), replacement=True)


# ============================================================
# Training / evaluation
# ============================================================

def train_epoch(model, loader, optimizer, device, hr_mean, hr_scale, huber_delta_bpm):
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].to(device, non_blocking=True)
        rgb_quality = batch["rgb_quality"].to(device, non_blocking=True)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)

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
def evaluate(model, loader, device, hr_mean, hr_scale, force_depth_off: bool = False):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        depth_available = batch["depth_available"].to(device, non_blocking=True)
        rgb_quality = batch["rgb_quality"].to(device, non_blocking=True)
        hr_bpm = batch["hr_bpm"].to(device, non_blocking=True)

        if force_depth_off:
            depth = None
            depth_available = torch.zeros_like(depth_available)

        y_norm = model(rgb, depth, depth_available, rgb_quality)
        y_bpm = norm_to_bpm(y_norm, hr_mean, hr_scale)
        preds.append(y_bpm.detach().cpu().numpy())
        trues.append(hr_bpm.detach().cpu().numpy())

    if not preds:
        return {"mae": float("nan"), "rmse": float("nan"), "n": 0}
    return mae_rmse(np.concatenate(preds), np.concatenate(trues))


# ============================================================
# Dataset construction
# ============================================================

def read_subjects(root: Path) -> List[str]:
    df = pd.read_csv(Path(root) / "index.csv")
    return sorted(df["subject"].map(clean_subject).unique().tolist())


def build_datasets(args, aug_cfg: HRAugmentConfig):
    seed = args.seed
    q_train, q_val, q_test = split_subjects(read_subjects(Path(args.quality_root)), seed)
    p_train, p_val, p_test = split_subjects(read_subjects(Path(args.pierleoni_root)), seed)

    train_sets = [
        PoseFusionDataset(Path(args.quality_root), "quality", q_train, args.hr_min, args.hr_max, augment=args.augment, aug_cfg=aug_cfg, seed=seed),
        PoseFusionDataset(Path(args.pierleoni_root), "pierleoni", p_train, args.hr_min, args.hr_max, augment=args.augment, aug_cfg=aug_cfg, seed=seed + 11),
    ]

    val_sets = {
        "QUAL_VAL": PoseFusionDataset(Path(args.quality_root), "quality", q_val, args.hr_min, args.hr_max, augment=False),
        "PIER_VAL": PoseFusionDataset(Path(args.pierleoni_root), "pierleoni", p_val, args.hr_min, args.hr_max, augment=False),
    }
    test_sets = {
        "QUAL_TEST": PoseFusionDataset(Path(args.quality_root), "quality", q_test, args.hr_min, args.hr_max, augment=False),
        "PIER_TEST": PoseFusionDataset(Path(args.pierleoni_root), "pierleoni", p_test, args.hr_min, args.hr_max, augment=False),
    }

    if args.noisy_root and Path(args.noisy_root).exists():
        n_train, n_val, n_test = split_subjects(read_subjects(Path(args.noisy_root)), seed)
        if args.w_noisy > 0:
            train_sets.append(PoseFusionDataset(Path(args.noisy_root), "noisy", n_train, args.hr_min, args.hr_max, augment=args.augment, aug_cfg=aug_cfg, seed=seed + 22))
        val_sets["NOISY_VAL"] = PoseFusionDataset(Path(args.noisy_root), "noisy", n_val, args.hr_min, args.hr_max, augment=False)
        test_sets["NOISY_TEST"] = PoseFusionDataset(Path(args.noisy_root), "noisy", n_test, args.hr_min, args.hr_max, augment=False)

    return train_sets, val_sets, test_sets


def make_model(args):
    return FusionHRModelV4(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_ff=args.dim_ff,
        dropout=args.dropout,
        depth_dropout_p=args.depth_dropout_p,
    )


def run_training(args, trial=None):
    set_seed(args.seed)
    device = torch.device(args.device)

    aug_cfg = HRAugmentConfig(
        enabled=args.augment,
        rgb_brightness=args.rgb_brightness,
        rgb_contrast=args.rgb_contrast,
        rgb_noise_std=args.rgb_noise_std,
        rgb_low_light_prob=args.rgb_low_light_prob,
        rgb_blur_prob=args.rgb_blur_prob,
        depth_noise_mm=args.depth_noise_mm,
        depth_hole_prob=args.depth_hole_prob,
        depth_scale_jitter=args.depth_scale_jitter,
        roi_drift_px=args.roi_drift_px,
    )

    train_sets, val_sets, test_sets = build_datasets(args, aug_cfg)
    train_ds = ConcatDataset(train_sets)
    weights = {"quality": args.w_quality, "pierleoni": args.w_pierleoni, "noisy": args.w_noisy}
    sampler = make_weighted_sampler_for_concat(train_sets, weights, epoch_size=args.epoch_size)
    train_loader = make_loader(train_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, sampler=sampler)

    val_loaders = {k: make_loader(v, args.batch_size, False, args.num_workers) for k, v in val_sets.items()}
    test_loaders = {k: make_loader(v, args.batch_size, False, args.num_workers) for k, v in test_sets.items()}

    model = make_model(args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = float("inf")
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, opt, device, args.hr_mean, args.hr_scale, args.huber_delta_bpm)

        vals = {name: evaluate(model, loader, device, args.hr_mean, args.hr_scale) for name, loader in val_loaders.items()}
        pier = vals.get("PIER_VAL", {}).get("mae", float("nan"))
        qual = vals.get("QUAL_VAL", {}).get("mae", float("nan"))

        # Noisy is deliberately excluded from score/checkpoint.
        score = args.score_w_pier * pier + args.score_w_qual * qual
        rec = {"epoch": epoch, "loss": loss, "score": score, "val": vals}
        history.append(rec)

        print(f"[E{epoch:03d}/{args.epochs}] loss={loss:.5f} score={score:.3f}")
        for name, m in vals.items():
            print(f"  {name:10s} MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} n={m['n']}")

        if trial is not None:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            if not args.optuna:
                torch.save({
                    "model": best_state,
                    "args": vars(args),
                    "best_score": best_score,
                    "epoch": epoch,
                    "hr_mean": args.hr_mean,
                    "hr_scale": args.hr_scale,
                }, args.save_path)
                print(f"  [SAVE] {args.save_path}")

    if best_state is not None:
        model.load_state_dict(best_state)

    tests = {name: evaluate(model, loader, device, args.hr_mean, args.hr_scale) for name, loader in test_loaders.items()}
    print("\n=== TEST at best validation checkpoint ===")
    for name, m in tests.items():
        print(f"{name:10s} MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} n={m['n']}")

    if args.log_path and not args.optuna:
        Path(args.log_path).write_text(json.dumps({"history": history, "test": tests, "best_score": best_score}, indent=2), encoding="utf-8")

    return best_score, {"history": history, "test": tests, "best_score": best_score}


# ============================================================
# Optuna objective
# ============================================================

def objective_factory(base_args):
    def objective(trial):
        args = copy.deepcopy(base_args)

        args.lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)
        args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        args.dropout = trial.suggest_float("dropout", 0.05, 0.40)
        args.depth_dropout_p = trial.suggest_float("depth_dropout_p", 0.10, 0.60)
        args.huber_delta_bpm = trial.suggest_float("huber_delta_bpm", 3.0, 10.0)
        args.batch_size = trial.suggest_categorical("batch_size", [4, 8, 12])

        args.rgb_brightness = trial.suggest_float("rgb_brightness", 0.00, 0.25)
        args.rgb_contrast = trial.suggest_float("rgb_contrast", 0.00, 0.25)
        args.rgb_noise_std = trial.suggest_float("rgb_noise_std", 0.00, 0.03)
        args.rgb_low_light_prob = trial.suggest_float("rgb_low_light_prob", 0.00, 0.50)
        args.rgb_blur_prob = trial.suggest_float("rgb_blur_prob", 0.00, 0.30)
        args.depth_noise_mm = trial.suggest_float("depth_noise_mm", 0.0, 35.0)
        args.depth_hole_prob = trial.suggest_float("depth_hole_prob", 0.0, 0.08)
        args.depth_scale_jitter = trial.suggest_float("depth_scale_jitter", 0.0, 0.03)
        args.roi_drift_px = trial.suggest_int("roi_drift_px", 0, 8)

        args.w_quality = trial.suggest_float("w_quality", 1.0, 5.0)
        args.w_pierleoni = trial.suggest_float("w_pierleoni", 0.5, 3.0)
        args.w_noisy = trial.suggest_float("w_noisy", 0.0, 0.5) if args.noisy_root else 0.0

        # Keep Optuna trials shorter unless user explicitly sets epochs.
        if base_args.optuna_fast_epochs > 0:
            args.epochs = base_args.optuna_fast_epochs

        score, _ = run_training(args, trial=trial)
        return score
    return objective


# ============================================================
# CLI
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality_root", default="./DatasetOut_pose_quality")
    ap.add_argument("--pierleoni_root", default="./DatasetOut_pose_pierleoni")
    ap.add_argument("--noisy_root", default="", help="Optional. Noisy is reported; checkpoint score excludes it.")
    ap.add_argument("--save_path", default="./best_transf_v5.pt")
    ap.add_argument("--log_path", default="./train_transf_v5_log.json")

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epoch_size", type=int, default=0, help="0 = one weighted epoch equal to concat dataset length")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--huber_delta_bpm", type=float, default=5.0)
    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--hr_min", type=float, default=35.0)
    ap.add_argument("--hr_max", type=float, default=210.0)

    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dim_ff", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--depth_dropout_p", type=float, default=0.20)

    ap.add_argument("--augment", action="store_true", help="Enable on-the-fly train-only augmentation.")
    ap.add_argument("--rgb_brightness", type=float, default=0.10)
    ap.add_argument("--rgb_contrast", type=float, default=0.10)
    ap.add_argument("--rgb_noise_std", type=float, default=0.008)
    ap.add_argument("--rgb_low_light_prob", type=float, default=0.10)
    ap.add_argument("--rgb_blur_prob", type=float, default=0.05)
    ap.add_argument("--depth_noise_mm", type=float, default=8.0)
    ap.add_argument("--depth_hole_prob", type=float, default=0.01)
    ap.add_argument("--depth_scale_jitter", type=float, default=0.01)
    ap.add_argument("--roi_drift_px", type=int, default=2)

    ap.add_argument("--w_quality", type=float, default=4.0)
    ap.add_argument("--w_pierleoni", type=float, default=1.0)
    ap.add_argument("--w_noisy", type=float, default=0.0)
    ap.add_argument("--score_w_pier", type=float, default=0.4)
    ap.add_argument("--score_w_qual", type=float, default=0.6)

    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--optuna", action="store_true")
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--optuna_fast_epochs", type=int, default=5)
    ap.add_argument("--study_name", default="transf_v5_hr_search")
    ap.add_argument("--storage", default="", help="Optional sqlite path, e.g. sqlite:///optuna_transf_v5.db")

    args = ap.parse_args()
    if args.epoch_size <= 0:
        args.epoch_size = None
    if args.noisy_root == "":
        args.noisy_root = None
    return args


def main():
    args = parse_args()
    if args.optuna:
        if optuna is None:
            raise ImportError("Optuna is not installed. Run: pip install optuna")
        args.augment = True
        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage or None,
            direction="minimize",
            load_if_exists=bool(args.storage),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
        )
        study.optimize(objective_factory(args), n_trials=args.n_trials)
        print("\n=== OPTUNA BEST ===")
        print("Best score:", study.best_value)
        print("Best params:")
        for k, v in study.best_params.items():
            print(f"  {k}: {v}")
        Path("optuna_best_transf_v5.json").write_text(json.dumps({"best_value": study.best_value, "best_params": study.best_params}, indent=2), encoding="utf-8")
    else:
        run_training(args, trial=None)


if __name__ == "__main__":
    main()
