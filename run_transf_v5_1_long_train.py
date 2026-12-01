#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
run_transf_v5_1_long_train.py

V5.1 long stable training runner.

Purpose:
- Keep the best Optuna architecture fixed.
- Train longer using the best discovered hyperparameters.
- Save a new checkpoint/log  results.

"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


# Best architecture + hyperparameters from Optuna architecture search
BEST_PARAMS: Dict[str, Any] = {
    "d_model": 64,
    "nhead": 8,
    "num_layers": 3,
    "dim_ff": 512,
    "lr": 3.872216488027649e-05,
    "weight_decay": 0.0008953268791955241,
    "dropout": 0.113872105658725,
    "depth_dropout_p": 0.20527105368849552,
    "huber_delta_bpm": 6.720859616892868,
    "batch_size": 12,
    "rgb_brightness": 0.1811138312151588,
    "rgb_contrast": 0.12220470213551658,
    "rgb_noise_std": 0.021673301477106645,
    "rgb_low_light_prob": 0.1614794569265891,
    "rgb_blur_prob": 0.10853659668669423,
    "depth_noise_mm": 7.989213080763447,
    "depth_hole_prob": 0.02349712371110635,
    "depth_scale_jitter": 0.018929283715634633,
    "roi_drift_px": 0,
    "w_quality": 2.593229983887995,
    "w_pierleoni": 1.5771569083241095,
}


BASE_ARGS = [
    "--quality_root", "./DatasetOut_pose_quality",
    "--pierleoni_root", "./DatasetOut_pose_pierleoni",
    "--epoch_size", "0",
    "--hr_mean", "80.0",
    "--hr_scale", "40.0",
    "--hr_min", "35.0",
    "--hr_max", "210.0",
    "--score_w_pier", "0.4",
    "--score_w_qual", "0.6",
    "--seed", "123",
    "--num_workers", "0",
    "--device", "cuda",
]


def add_params(cmd: list[str], params: Dict[str, Any]) -> list[str]:
    for key, value in params.items():
        cmd.extend([f"--{key}", str(value)])
    return cmd


def run_cmd(cmd: list[str]) -> None:
    print("\nRunning command:")
    print(" ".join(cmd))
    print()
    subprocess.run(cmd, check=True)


def maybe_load_params_from_json(path: Path) -> Dict[str, Any]:
    """Optional: load optuna_arch_best.json if present and valid; fallback to embedded params."""
    if not path.exists():
        return dict(BEST_PARAMS)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        print(f"[WARN] Could not read {path}. Using embedded BEST_PARAMS.")
        return dict(BEST_PARAMS)

    # Accept common structures: {"params": {...}}, {"best_params": {...}}, or direct params.
    if isinstance(data, dict):
        if isinstance(data.get("params"), dict):
            params = data["params"]
        elif isinstance(data.get("best_params"), dict):
            params = data["best_params"]
        else:
            params = data
    else:
        print(f"[WARN] Unexpected format in {path}. Using embedded BEST_PARAMS.")
        return dict(BEST_PARAMS)

    required = set(BEST_PARAMS.keys())
    if not required.issubset(set(params.keys())):
        missing = sorted(required - set(params.keys()))
        print(f"[WARN] {path} is missing keys: {missing}. Using embedded BEST_PARAMS.")
        return dict(BEST_PARAMS)

    return {k: params[k] for k in BEST_PARAMS.keys()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V5.1 fixed-architecture long training runner")
    p.add_argument("--epochs", type=int, default=80,
                   help="Long training epochs. Default: 80")
    p.add_argument("--save_path", type=str, default="./best_transf_v5_1_long.pt")
    p.add_argument("--log_path", type=str, default="./train_transf_v5_1_long_log.json")
    p.add_argument("--best_json", type=str, default="./optuna_arch_best.json",
                   help="Optional JSON with best Optuna architecture parameters. Fallback to embedded params.")
    p.add_argument("--python", type=str, default=sys.executable,
                   help="Python executable to use. Default: current Python executable.")
    p.add_argument("--train_script", type=str, default="train_transf_v5.py")
    p.add_argument("--no_augment", action="store_true",
                   help="Disable augmentation. Default keeps augmentation enabled.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    train_script = Path(args.train_script)
    if not train_script.exists():
        raise FileNotFoundError(
            f"Could not find {train_script}. Run this script from Project Files 2, "
            "where train_transf_v5.py exists."
        )

    params = maybe_load_params_from_json(Path(args.best_json))

    print("=== V5.1 LONG TRAINING ===")
    print("Fixed architecture:")
    for k in ["d_model", "nhead", "num_layers", "dim_ff", "dropout", "depth_dropout_p"]:
        print(f"  {k}: {params[k]}")
    print(f"Epochs: {args.epochs}")
    print(f"Save:   {args.save_path}")
    print(f"Log:    {args.log_path}")

    cmd = [args.python, str(train_script)]
    cmd.extend(BASE_ARGS)
    if not args.no_augment:
        cmd.append("--augment")
    cmd.extend([
        "--epochs", str(args.epochs),
        "--save_path", args.save_path,
        "--log_path", args.log_path,
    ])
    add_params(cmd, params)

    run_cmd(cmd)

    print("\nDone.")
    print(f"V5.1 checkpoint: {args.save_path}")
    print(f"V5.1 log:        {args.log_path}")


if __name__ == "__main__":
    main()
