#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_all_pose_datasets.py

Unified dataset builder for three HR datasets using identical output parameters:

1) DataSamplesRawQuality  -> RGB-D clean/quality-monitored Orbbec dataset
2) DataSamplesRaw         -> RGB-D noisy Orbbec dataset
3) Pierleoni RGB dataset  -> RGB-only dataset, saved with zero-depth placeholder

Default outputs:
    DatasetOut_pose_quality/
    DatasetOut_pose_noisy/
    DatasetOut_pose_pierleoni/

Standardized NPZ contents:
    rgb              : (90, 96, 96, 3) uint8
    depth            : (32, 96, 96) uint16
    hr               : float32 scalar
    depth_available  : float32 scalar, 1.0 for Orbbec RGB-D, 0.0 for Pierleoni RGB-only
    source           : string
    rgb_src          : source RGB frame indices, int32
    depth_src        : source depth frame indices, int32, -1 for Pierleoni placeholder depth

Index columns:
    subject, clip, window_id, t_start, t_end, hr, depth_available, source, out_file

Main shared parameters:
    window_sec = 3.8
    stride_sec = 1.0
    rgb_T = 90
    depth_T = 32
    resize = 96

Orbbec ROI logic:
    RGB   -> face ROI from YOLO-pose
    Depth -> chest ROI from YOLO-pose, scaled from RGB coordinates to depth coordinates
    Fallback -> fixed center ROI if pose/keypoints fail

Pierleoni logic:
    RGB video windows only.
    Depth is saved as zeros with depth_available=0.0.

Example usage:
    python build_all_pose_datasets.py \
        --quality_root DataSamplesRawQuality \
        --noisy_root DataSamplesRaw \
        --pierleoni_root dataset \
        --out_quality DatasetOut_pose_quality \
        --out_noisy DatasetOut_pose_noisy \
        --out_pierleoni DatasetOut_pose_pierleoni
Current best usage:
    python train_dual_pose_all.py ^
        --quality_root ./DatasetOut_pose_quality ^
        --noisy_root ./DatasetOut_pose_noisy ^
        --pierleoni_root ./DatasetOut_pose_pierleoni ^
        --save_path ./best_dual_pose_all_run2.pt ^
        --log_path ./train_dual_pose_all_run2_log.json ^
        --batch_size 8 ^
        --phase1_epochs 15 ^
        --phase2_epochs 25 ^
        --phase3_epochs 25 ^
        --phase2_rgb_loss_weight 0.7 ^
        --phase2_depth_loss_weight 1.0 ^
        --phase3_rgb_loss_weight 1.0 ^
        --phase3_depth_loss_weight 1.0 ^
        --w_pierleoni 1 ^
        --w_quality 4 ^
        --w_noisy 0 ^  (excluded from training in this run to test generalization from quality-only training)
        --lr 3e-4 ^
        --lr_phase2 2e-4 ^
        --lr_phase3 1e-4
"""

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# -----------------------------
# Shared utility functions
# -----------------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def clamp_xyxy(x1, y1, x2, y2, w, h) -> Tuple[int, int, int, int]:
    x1 = int(max(0, min(x1, w - 1)))
    y1 = int(max(0, min(y1, h - 1)))
    x2 = int(max(x1 + 1, min(x2, w)))
    y2 = int(max(y1 + 1, min(y2, h)))
    return x1, y1, x2, y2


def fixed_center_roi_xyxy(
    w: int,
    h: int,
    x1f: float = 0.15,
    x2f: float = 0.85,
    y1f: float = 0.10,
    y2f: float = 0.85,
) -> Tuple[int, int, int, int]:
    x1 = int(round(w * x1f))
    x2 = int(round(w * x2f))
    y1 = int(round(h * y1f))
    y2 = int(round(h * y2f))
    return clamp_xyxy(x1, y1, x2, y2, w, h)


def scale_bbox_xyxy(
    bbox: Tuple[int, int, int, int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return clamp_xyxy(x1 * sx, y1 * sy, x2 * sx, y2 * sy, dst_w, dst_h)


def nearest_index(times: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(times, t, side="left"))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if abs(times[i] - t) < abs(t - times[i - 1]) else i - 1


def safe_float_hr(text: str) -> float:
    s = str(text).strip()
    if not s or s.upper() == "UNKNOWN":
        return -1.0
    try:
        return float(s)
    except Exception:
        return -1.0


# -----------------------------
# Pose ROI extractor
# -----------------------------

class PoseROIExtractor:
    def __init__(self, weights: str = "yolov8n-pose.pt", conf: float = 0.25):
        self.model = YOLO(weights)
        self.conf = float(conf)

    def get_keypoints(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        try:
            res = self.model(img_bgr, conf=self.conf, verbose=False)
        except Exception:
            return None
        if not res or res[0].keypoints is None:
            return None
        kpts = res[0].keypoints.xy.cpu().numpy()
        if len(kpts) == 0:
            return None
        return kpts[0]  # assume one main subject

    @staticmethod
    def face_bbox(kpts: np.ndarray, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        # COCO: 0 nose, 1 left_eye, 2 right_eye
        if kpts is None or kpts.shape[0] < 3:
            return None
        pts = [kpts[i] for i in [0, 1, 2] if not np.isnan(kpts[i]).any()]
        if len(pts) < 2:
            return None
        pts = np.asarray(pts)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad_x = max(1.0, (x2 - x1) * 0.6)
        pad_y = max(1.0, (y2 - y1) * 1.2)
        return clamp_xyxy(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, w, h)

    @staticmethod
    def chest_bbox(kpts: np.ndarray, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        # COCO: 5 left_shoulder, 6 right_shoulder
        if kpts is None or kpts.shape[0] < 7:
            return None
        if np.isnan(kpts[5]).any() or np.isnan(kpts[6]).any():
            return None
        x1, y1 = kpts[5]
        x2, y2 = kpts[6]
        cx = (x1 + x2) / 2.0
        width = max(2.0, abs(x2 - x1))
        box_w = width * 1.2
        box_h = width * 1.0
        return clamp_xyxy(cx - box_w / 2.0, y1, cx + box_w / 2.0, y1 + box_h, w, h)

    def extract(self, img_bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
        h, w = img_bgr.shape[:2]
        kpts = self.get_keypoints(img_bgr)
        if kpts is None:
            return None, None
        return self.face_bbox(kpts, w, h), self.chest_bbox(kpts, w, h)


# -----------------------------
# Orbbec / Femto RGB-D builders
# -----------------------------

def read_meta_csv(path: Path) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append({
                "frame": int(r["frame"]),
                "timestamp": float(r["timestamp"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
            })
    rows.sort(key=lambda x: x["timestamp"])
    if not rows:
        raise RuntimeError(f"No metadata rows in {path}")
    return rows


def load_depth_raw(path: Path, h: int, w: int) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint16)
    if arr.size != h * w:
        raise RuntimeError(f"Depth size mismatch for {path}: got {arr.size}, expected {h*w}")
    return arr.reshape(h, w)


def read_orbbec_hr(clipdir: Path) -> float:
    p = clipdir / "hr.txt"
    if not p.exists():
        return -1.0
    return safe_float_hr(p.read_text(encoding="utf-8", errors="ignore"))


def iter_orbbec_clips(in_root: Path):
    if not in_root.exists():
        print(f"[WARN] Missing Orbbec root: {in_root}")
        return
    for sdir in sorted(in_root.iterdir()):
        if not sdir.is_dir():
            continue
        for clipdir in sorted(sdir.iterdir()):
            if not clipdir.is_dir():
                continue
            if (clipdir / "color_meta.csv").exists() and (clipdir / "depth_meta.csv").exists():
                yield sdir.name, clipdir.name, clipdir


def sample_orbbec_rgb(
    meta: List[Dict],
    frame_dir: Path,
    t_targets: np.ndarray,
    resize: int,
    crop_xyxy: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    times = np.array([r["timestamp"] for r in meta], dtype=np.float64)
    frames, src = [], []
    for tt in t_targets:
        idx = nearest_index(times, float(tt))
        fr = meta[idx]["frame"]
        src.append(fr)
        img = cv2.imread(str(frame_dir / f"frame_{fr:06d}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read RGB frame_{fr:06d}.jpg")
        h, w = img.shape[:2]
        x1, y1, x2, y2 = clamp_xyxy(*crop_xyxy, w, h)
        img = img[y1:y2, x1:x2]
        img = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img.astype(np.uint8))
    return np.stack(frames, axis=0), np.asarray(src, dtype=np.int32)


def sample_orbbec_depth(
    meta: List[Dict],
    frame_dir: Path,
    t_targets: np.ndarray,
    resize: int,
    crop_xyxy: Tuple[int, int, int, int],
    depth_fill_zeros: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    times = np.array([r["timestamp"] for r in meta], dtype=np.float64)
    h0, w0 = meta[0]["height"], meta[0]["width"]
    frames, src = [], []
    for tt in t_targets:
        idx = nearest_index(times, float(tt))
        fr = meta[idx]["frame"]
        src.append(fr)
        d = load_depth_raw(frame_dir / f"frame_{fr:06d}.raw", h0, w0)
        x1, y1, x2, y2 = clamp_xyxy(*crop_xyxy, w0, h0)
        d = d[y1:y2, x1:x2]
        if depth_fill_zeros and np.any(d == 0) and np.any(d > 0):
            med = np.median(d[d > 0]).astype(np.float32)
            d = d.astype(np.float32)
            d[d == 0] = med
            d = d.astype(np.uint16)
        d = cv2.resize(d, (resize, resize), interpolation=cv2.INTER_NEAREST)
        frames.append(d.astype(np.uint16))
    return np.stack(frames, axis=0), np.asarray(src, dtype=np.int32)


def build_orbbec_dataset(
    in_root: Path,
    out_root: Path,
    source_name: str,
    pose: PoseROIExtractor,
    args,
) -> int:
    ensure_dir(out_root)
    index_path = out_root / "index.csv"

    total_windows = 0
    skipped_short = 0
    pose_failures = 0
    errors = 0

    with open(index_path, "w", newline="", encoding="utf-8") as fidx:
        writer = csv.writer(fidx)
        writer.writerow(["subject", "clip", "window_id", "t_start", "t_end", "hr", "depth_available", "source", "out_file"])

        for subj, clip, clipdir in iter_orbbec_clips(in_root):
            try:
                hr = read_orbbec_hr(clipdir)
                cmeta = read_meta_csv(clipdir / "color_meta.csv")
                dmeta = read_meta_csv(clipdir / "depth_meta.csv")

                times_rgb = np.array([r["timestamp"] for r in cmeta], dtype=np.float64)
                times_depth = np.array([r["timestamp"] for r in dmeta], dtype=np.float64)

                # Use only common time region to avoid RGB/depth mismatch.
                t0 = max(times_rgb[0], times_depth[0])
                t1 = min(times_rgb[-1], times_depth[-1])
                if (t1 - t0) < args.window_sec:
                    skipped_short += 1
                    continue

                starts = np.arange(t0, t1 - args.window_sec + 1e-6, args.stride_sec, dtype=np.float64)
                out_dir = out_root / subj / clip
                ensure_dir(out_dir)

                for wi, ts in enumerate(starts):
                    te = float(ts + args.window_sec)
                    t_rgb = np.linspace(ts, te, args.rgb_T, dtype=np.float64, endpoint=False)
                    t_depth = np.linspace(ts, te, args.depth_T, dtype=np.float64, endpoint=False)

                    # Detect pose on middle RGB frame of this window.
                    mid_idx = nearest_index(times_rgb, float(t_rgb[len(t_rgb) // 2]))
                    mid_frame = cmeta[mid_idx]["frame"]
                    img_mid = cv2.imread(str(clipdir / "color" / f"frame_{mid_frame:06d}.jpg"), cv2.IMREAD_COLOR)
                    if img_mid is None:
                        errors += 1
                        continue

                    Hrgb, Wrgb = img_mid.shape[:2]
                    face_box, chest_box_rgb = pose.extract(img_mid)

                    if face_box is None:
                        face_box = fixed_center_roi_xyxy(Wrgb, Hrgb, args.roi_x1f, args.roi_x2f, args.roi_y1f, args.roi_y2f)
                        pose_failures += 1

                    if chest_box_rgb is None:
                        chest_box_rgb = fixed_center_roi_xyxy(Wrgb, Hrgb, args.roi_x1f, args.roi_x2f, args.roi_y1f, args.roi_y2f)
                        pose_failures += 1

                    Hd, Wd = dmeta[0]["height"], dmeta[0]["width"]
                    chest_box_depth = scale_bbox_xyxy(chest_box_rgb, Wrgb, Hrgb, Wd, Hd)

                    rgb, rgb_src = sample_orbbec_rgb(cmeta, clipdir / "color", t_rgb, args.resize, face_box)
                    depth, depth_src = sample_orbbec_depth(
                        dmeta,
                        clipdir / "depth",
                        t_depth,
                        args.resize,
                        chest_box_depth,
                        args.depth_fill_zeros,
                    )

                    out_file = out_dir / f"win_{wi:06d}.npz"
                    np.savez_compressed(
                        out_file,
                        rgb=rgb,
                        depth=depth,
                        hr=np.float32(hr),
                        depth_available=np.float32(1.0),
                        source=np.array(source_name),
                        rgb_src=rgb_src,
                        depth_src=depth_src,
                    )
                    writer.writerow([subj, clip, wi, f"{ts:.6f}", f"{te:.6f}", hr, 1.0, source_name, str(out_file)])
                    total_windows += 1

            except Exception as e:
                errors += 1
                print(f"[ERROR][{source_name}] {clipdir}: {e}")

    print(f"\n[{source_name}] Done")
    print(f"  output          : {out_root}")
    print(f"  windows         : {total_windows}")
    print(f"  skipped short   : {skipped_short}")
    print(f"  pose fallbacks  : {pose_failures}")
    print(f"  errors          : {errors}")
    return total_windows


# -----------------------------
# Pierleoni RGB-only builder
# -----------------------------

def parse_pierleoni_hr_txt(txt_path: Path) -> Dict[str, float]:
    hr: Dict[str, float] = {}
    if not txt_path.exists():
        return hr

    pattern = re.compile(
        r"^\s*([A-Za-z0-9_]+)\s*[:=\s]+\s*([0-9]+(?:\.[0-9]+)?)\s*(?:bpm)?\s*$",
        re.IGNORECASE,
    )

    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    # Also support compact brace/list style by splitting on commas/newlines.
    parts = []
    for line in text.splitlines():
        parts.extend(line.strip().strip("{}").split(","))

    for part in parts:
        s = part.strip().strip("{}").strip()
        if not s:
            continue
        m = pattern.match(s)
        if m:
            hr[m.group(1)] = float(m.group(2))
    return hr


def find_pierleoni_hr_txt(subj_dir: Path, subject: str) -> Optional[Path]:
    candidates = [
        subj_dir / f"{subject}.txt",
        subj_dir / "S" / f"{subject}.txt",
    ]
    for c in candidates:
        if c.exists():
            return c
    txts = sorted(subj_dir.rglob("*.txt"))
    return txts[0] if txts else None


def safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps < 1e-3:
        fps = 30.0
    return fps


def sample_pierleoni_rgb_window(
    cap: cv2.VideoCapture,
    start_sec: float,
    args,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    fps = safe_video_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        return None, None

    ts = np.linspace(start_sec, start_sec + args.window_sec, args.rgb_T, endpoint=False)
    frame_idxs = np.clip(np.rint(ts * fps).astype(int), 0, total_frames - 1)

    frames = []
    for idx in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return None, None
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        x1, y1, x2, y2 = fixed_center_roi_xyxy(w, h, args.roi_x1f, args.roi_x2f, args.roi_y1f, args.roi_y2f)
        frame_rgb = frame_rgb[y1:y2, x1:x2]
        frame_rgb = cv2.resize(frame_rgb, (args.resize, args.resize), interpolation=cv2.INTER_AREA)
        frames.append(frame_rgb.astype(np.uint8))

    return np.stack(frames, axis=0), frame_idxs.astype(np.int32)


def build_pierleoni_dataset(in_root: Path, out_root: Path, args) -> int:
    ensure_dir(out_root)
    index_path = out_root / "index.csv"

    # Accept either ./dataset or ./dataset/Data as root.
    data_root = in_root / "Data" if (in_root / "Data").exists() else in_root
    if not data_root.exists():
        print(f"[WARN] Missing Pierleoni root: {in_root}")
        return 0

    total_windows = 0
    skipped = 0
    errors = 0

    with open(index_path, "w", newline="", encoding="utf-8") as fidx:
        writer = csv.writer(fidx)
        writer.writerow(["subject", "clip", "window_id", "t_start", "t_end", "hr", "depth_available", "source", "out_file"])

        subjects = sorted([p for p in data_root.iterdir() if p.is_dir() and p.name.upper().startswith("S")])
        for subj_dir in subjects:
            subject = subj_dir.name
            r_dir = subj_dir / "R"
            if not r_dir.exists():
                skipped += 1
                continue

            hr_txt = find_pierleoni_hr_txt(subj_dir, subject)
            if hr_txt is None:
                print(f"[WARN][pierleoni] No HR txt for {subject}; skipping subject")
                skipped += 1
                continue

            hr_map = parse_pierleoni_hr_txt(hr_txt)
            if not hr_map:
                print(f"[WARN][pierleoni] HR txt parsed 0 labels: {hr_txt}")
                skipped += 1
                continue

            for vid_path in sorted(r_dir.glob("*.avi")):
                clip = vid_path.stem
                hr = hr_map.get(clip, -1.0)
                if hr < 0:
                    print(f"[WARN][pierleoni] Missing HR for {clip}; skipping video")
                    skipped += 1
                    continue

                cap = cv2.VideoCapture(str(vid_path))
                if not cap.isOpened():
                    print(f"[WARN][pierleoni] Cannot open {vid_path}")
                    skipped += 1
                    continue

                try:
                    fps = safe_video_fps(cap)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    duration = total_frames / fps if fps > 0 else 0.0
                    if duration < args.window_sec:
                        skipped += 1
                        cap.release()
                        continue

                    starts = np.arange(0.0, duration - args.window_sec + 1e-6, args.stride_sec, dtype=np.float64)
                    if args.pierleoni_max_windows_per_video > 0:
                        starts = starts[: args.pierleoni_max_windows_per_video]

                    out_dir = out_root / subject / clip
                    ensure_dir(out_dir)

                    for wi, ts in enumerate(starts):
                        te = float(ts + args.window_sec)
                        rgb, rgb_src = sample_pierleoni_rgb_window(cap, float(ts), args)
                        if rgb is None:
                            skipped += 1
                            continue

                        depth = np.zeros((args.depth_T, args.resize, args.resize), dtype=np.uint16)
                        depth_src = np.full((args.depth_T,), -1, dtype=np.int32)

                        out_file = out_dir / f"win_{wi:06d}.npz"
                        np.savez_compressed(
                            out_file,
                            rgb=rgb,
                            depth=depth,
                            hr=np.float32(hr),
                            depth_available=np.float32(0.0),
                            source=np.array("pierleoni_rgb_only"),
                            rgb_src=rgb_src,
                            depth_src=depth_src,
                        )
                        writer.writerow([subject, clip, wi, f"{ts:.6f}", f"{te:.6f}", hr, 0.0, "pierleoni_rgb_only", str(out_file)])
                        total_windows += 1

                except Exception as e:
                    errors += 1
                    print(f"[ERROR][pierleoni] {vid_path}: {e}")
                finally:
                    cap.release()

    print("\n[pierleoni_rgb_only] Done")
    print(f"  output        : {out_root}")
    print(f"  windows       : {total_windows}")
    print(f"  skipped       : {skipped}")
    print(f"  errors        : {errors}")
    return total_windows


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    ap = argparse.ArgumentParser()

    # Inputs
    ap.add_argument("--quality_root", type=str, default="DataSamplesRawQuality")
    ap.add_argument("--noisy_root", type=str, default="DataSamplesRaw")
    ap.add_argument("--pierleoni_root", type=str, default="dataset")

    # Outputs
    ap.add_argument("--out_quality", type=str, default="DatasetOut_pose_quality")
    ap.add_argument("--out_noisy", type=str, default="DatasetOut_pose_noisy")
    ap.add_argument("--out_pierleoni", type=str, default="DatasetOut_pose_pierleoni")

    # Shared dataset parameters
    ap.add_argument("--window_sec", type=float, default=3.8)
    ap.add_argument("--stride_sec", type=float, default=1.0)
    ap.add_argument("--rgb_T", type=int, default=90)
    ap.add_argument("--depth_T", type=int, default=32)
    ap.add_argument("--resize", type=int, default=96)

    # Pose parameters
    ap.add_argument("--pose_weights", type=str, default="yolov8n-pose.pt")
    ap.add_argument("--pose_conf", type=float, default=0.25)

    # Fallback fixed center ROI fractions
    ap.add_argument("--roi_x1f", type=float, default=0.15)
    ap.add_argument("--roi_x2f", type=float, default=0.85)
    ap.add_argument("--roi_y1f", type=float, default=0.10)
    ap.add_argument("--roi_y2f", type=float, default=0.85)

    # Depth cleanup
    ap.add_argument("--depth_fill_zeros", action="store_true", help="Fill depth holes with median valid depth inside ROI")

    # Pierleoni control. Use 0 for all possible windows.
    ap.add_argument("--pierleoni_max_windows_per_video", type=int, default=0)

    # Selective processing
    ap.add_argument("--skip_quality", action="store_true")
    ap.add_argument("--skip_noisy", action="store_true")
    ap.add_argument("--skip_pierleoni", action="store_true")

    return ap.parse_args()


def main():
    args = parse_args()

    print("Unified pose dataset builder")
    print("Parameters:")
    print(f"  window_sec = {args.window_sec}")
    print(f"  stride_sec = {args.stride_sec}")
    print(f"  rgb_T      = {args.rgb_T}")
    print(f"  depth_T    = {args.depth_T}")
    print(f"  resize     = {args.resize}")
    print(f"  pose       = {args.pose_weights}, conf={args.pose_conf}")
    print(f"  fallback ROI fractions = x[{args.roi_x1f},{args.roi_x2f}], y[{args.roi_y1f},{args.roi_y2f}]")

    pose = None
    if not (args.skip_quality and args.skip_noisy):
        pose = PoseROIExtractor(weights=args.pose_weights, conf=args.pose_conf)

    count_quality = 0
    count_noisy = 0
    count_pierleoni = 0

    if not args.skip_quality:
        count_quality = build_orbbec_dataset(
            in_root=Path(args.quality_root),
            out_root=Path(args.out_quality),
            source_name="orbbec_rgbd_quality",
            pose=pose,
            args=args,
        )

    if not args.skip_noisy:
        count_noisy = build_orbbec_dataset(
            in_root=Path(args.noisy_root),
            out_root=Path(args.out_noisy),
            source_name="orbbec_rgbd_noisy",
            pose=pose,
            args=args,
        )

    if not args.skip_pierleoni:
        count_pierleoni = build_pierleoni_dataset(
            in_root=Path(args.pierleoni_root),
            out_root=Path(args.out_pierleoni),
            args=args,
        )

    print("\n===== DATASET SUMMARY =====")
    print(f"[QUALITY]   Created windows: {count_quality}")
    print(f"[NOISY]     Created windows: {count_noisy}")
    print(f"[PIERLEONI] Created windows: {count_pierleoni}")
    print(f"[TOTAL]     Created windows: {count_quality + count_noisy + count_pierleoni}")
    print("\nAll requested datasets finished.")


if __name__ == "__main__":
    main()
