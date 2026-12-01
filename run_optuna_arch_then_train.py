#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_optuna_arch_then_train.py

Outer Optuna runner for train_transf_v5.py.
This version searches MODEL ARCHITECTURE parameters plus training/augmentation parameters.
It does NOT use train_transf_v5.py --optuna. Instead, each Optuna trial launches a short
training run and parses the best validation score from stdout.

Use from project folder:
    cd "C:\\Users\\fas\\Desktop\\Project Files 2"
    C:\\Users\\fas\\miniconda3\\envs\\hr_gpu\\python.exe run_optuna_arch_then_train.py

Requirements:
    C:\\Users\\fas\\miniconda3\\envs\\hr_gpu\\python.exe -m pip install optuna

Outputs:
    optuna_best_transf_v5_arch.json
    best_transf_v5_arch_final.pt
    train_transf_v5_arch_final_log.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import optuna
except ImportError as exc:
    raise ImportError("Optuna is not installed. Run: python -m pip install optuna") from exc


SCORE_RE = re.compile(r"score\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
TEST_RE = re.compile(r"===\s*TEST", re.IGNORECASE)


def as_float(x: Any) -> float:
    return float(x)


def run_cmd_stream(cmd: List[str], cwd: Path) -> Tuple[int, str]:
    """Run command, stream output live, and return (returncode, collected_output)."""
    print("\nRunning command:")
    print(" ".join([repr(c) if " " in c else c for c in cmd]))
    print()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    p = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    lines: List[str] = []
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="")
        lines.append(line)

    rc = p.wait()
    return rc, "".join(lines)


def parse_best_score(output: str) -> Optional[float]:
    """Parse lowest validation score printed by train_transf_v5.py."""
    scores = []
    for m in SCORE_RE.finditer(output):
        try:
            scores.append(float(m.group(1)))
        except Exception:
            pass
    if not scores:
        return None
    return min(scores)


def suggest_architecture(trial: "optuna.Trial") -> Dict[str, Any]:
    """
    Suggest architecture safely.
    Important: d_model must be divisible by nhead.
    """
    d_model = trial.suggest_categorical("d_model", [64, 96, 128, 192, 256])
    valid_heads = [h for h in [2, 4, 8] if d_model % h == 0]
    nhead = trial.suggest_categorical("nhead", valid_heads)

    return {
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": trial.suggest_int("num_layers", 1, 4),
        "dim_ff": trial.suggest_categorical("dim_ff", [128, 256, 384, 512, 768, 1024]),
    }


def suggest_training_and_aug(trial: "optuna.Trial") -> Dict[str, Any]:
    return {
        "lr": trial.suggest_float("lr", 1e-5, 3e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.05, 0.40),
        "depth_dropout_p": trial.suggest_float("depth_dropout_p", 0.10, 0.70),
        "huber_delta_bpm": trial.suggest_float("huber_delta_bpm", 3.0, 10.0),
        "batch_size": trial.suggest_categorical("batch_size", [4, 8, 12]),
        # RGB augmentation
        "rgb_brightness": trial.suggest_float("rgb_brightness", 0.0, 0.25),
        "rgb_contrast": trial.suggest_float("rgb_contrast", 0.0, 0.20),
        "rgb_noise_std": trial.suggest_float("rgb_noise_std", 0.0, 0.025),
        "rgb_low_light_prob": trial.suggest_float("rgb_low_light_prob", 0.0, 0.50),
        "rgb_blur_prob": trial.suggest_float("rgb_blur_prob", 0.0, 0.30),
        # Depth augmentation
        "depth_noise_mm": trial.suggest_float("depth_noise_mm", 0.0, 35.0),
        "depth_hole_prob": trial.suggest_float("depth_hole_prob", 0.0, 0.08),
        "depth_scale_jitter": trial.suggest_float("depth_scale_jitter", 0.0, 0.03),
        "roi_drift_px": trial.suggest_int("roi_drift_px", 0, 8),
        # Sampling weights
        "w_quality": trial.suggest_float("w_quality", 1.0, 5.0),
        "w_pierleoni": trial.suggest_float("w_pierleoni", 0.5, 3.0),
    }


def build_train_cmd(args: argparse.Namespace, params: Dict[str, Any], epochs: int, save_path: str, log_path: str) -> List[str]:
    cmd = [
        args.python,
        args.train_script,
        "--quality_root", args.quality_root,
        "--pierleoni_root", args.pierleoni_root,
        "--epoch_size", str(args.epoch_size),
        "--hr_mean", str(args.hr_mean),
        "--hr_scale", str(args.hr_scale),
        "--hr_min", str(args.hr_min),
        "--hr_max", str(args.hr_max),
        "--score_w_pier", str(args.score_w_pier),
        "--score_w_qual", str(args.score_w_qual),
        "--seed", str(args.seed),
        "--num_workers", str(args.num_workers),
        "--device", args.device,
        "--augment",
        "--epochs", str(epochs),
        "--save_path", save_path,
        "--log_path", log_path,
    ]

    for k, v in params.items():
        cmd += [f"--{k}", str(v)]

    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()

    # Paths
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--train_script", default="train_transf_v5.py")
    ap.add_argument("--quality_root", default="./DatasetOut_pose_quality")
    ap.add_argument("--pierleoni_root", default="./DatasetOut_pose_pierleoni")

    # Fixed global settings
    ap.add_argument("--epoch_size", type=int, default=0)
    ap.add_argument("--hr_mean", type=float, default=80.0)
    ap.add_argument("--hr_scale", type=float, default=40.0)
    ap.add_argument("--hr_min", type=float, default=35.0)
    ap.add_argument("--hr_max", type=float, default=210.0)
    ap.add_argument("--score_w_pier", type=float, default=0.4)
    ap.add_argument("--score_w_qual", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda")

    # Optuna control
    ap.add_argument("--n_trials", type=int, default=30)
    ap.add_argument("--fast_epochs", type=int, default=5)
    ap.add_argument("--final_epochs", type=int, default=35)
    ap.add_argument("--study_name", default="transf_v5_arch_search")
    ap.add_argument("--storage", default=None, help="Optional sqlite storage, e.g. sqlite:///transf_v5_arch.db")
    ap.add_argument("--best_json", default="optuna_best_transf_v5_arch.json")
    ap.add_argument("--final_save_path", default="./best_transf_v5_arch_final.pt")
    ap.add_argument("--final_log_path", default="./train_transf_v5_arch_final_log.json")

    args = ap.parse_args()
    cwd = Path.cwd()

    if not (cwd / args.train_script).exists():
        raise FileNotFoundError(f"Cannot find {args.train_script} in {cwd}")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=args.storage,
        load_if_exists=bool(args.storage),
    )

    def objective(trial: "optuna.Trial") -> float:
        params: Dict[str, Any] = {}
        params.update(suggest_architecture(trial))
        params.update(suggest_training_and_aug(trial))

        trial_save = f"./_optuna_arch_trial_{trial.number}.pt"
        trial_log = f"./_optuna_arch_trial_{trial.number}.json"
        cmd = build_train_cmd(args, params, args.fast_epochs, trial_save, trial_log)

        rc, out = run_cmd_stream(cmd, cwd)
        if rc != 0:
            raise optuna.TrialPruned(f"Training command failed with rc={rc}")

        score = parse_best_score(out)
        if score is None or not math.isfinite(score):
            raise optuna.TrialPruned("Could not parse validation score from output")

        # Store for inspection.
        trial.set_user_attr("parsed_best_score", score)
        return score

    study.optimize(objective, n_trials=args.n_trials)

    best_params = dict(study.best_trial.params)
    best_score = float(study.best_value)

    print("\n=== OPTUNA ARCHITECTURE BEST ===")
    print(f"Best score: {best_score}")
    print("Best params:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    payload = {
        "best_score": best_score,
        "best_params": best_params,
        "study_name": args.study_name,
        "fast_epochs": args.fast_epochs,
        "final_epochs": args.final_epochs,
    }
    Path(args.best_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved best params to: {args.best_json}")

    print("\nRunning final training with best architecture + best training params...")
    final_cmd = build_train_cmd(args, best_params, args.final_epochs, args.final_save_path, args.final_log_path)
    rc, _ = run_cmd_stream(final_cmd, cwd)
    if rc != 0:
        raise SystemExit(rc)

    print("\nDone.")
    print(f"Final checkpoint: {args.final_save_path}")
    print(f"Final log:        {args.final_log_path}")
    print(f"Optuna best:      {args.best_json}")


if __name__ == "__main__":
    main()
