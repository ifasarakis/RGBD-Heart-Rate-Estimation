#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convert Pierleoni-style RGB-only videos into fixed-length RGB windows saved as .npy,
compatible with RGB branch of RGB+Depth (Option B) training.

DEFAULT BEHAVIOR (no arguments needed):
- Assumes this script is placed next to your 'dataset' folder.
- Uses:
    in_root  = ./dataset
    out_root = ./rgb_only_windows
- Generates 5 windows per video
- Each window:
    duration = 4.0 seconds
    RGB_T    = 90 frames
    size     = 96x96
- Sampling strategy = evenly spaced across video

Expected Pierleoni-style structure (your case):
  ./dataset/Data/S01/R/*.avi
  ./dataset/Data/S01/S/S01.txt   (HR labels)
  ./dataset/Data/S01/H/*.mat     (ignored)

HR txt line format examples supported:
  S01_1:76bpm
  S01_1: 76 bpm
  S01_1 = 76
  S01_1 76
  {S01_1:76bpm ...}
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd


# =========================
# DEFAULT PARAMETERS
# =========================
IN_ROOT = Path("./dataset")
OUT_ROOT = Path("./rgb_only_windows")
WINDOWS_PER_VIDEO = 5
WINDOW_SEC = 4.0
RGB_T = 90
SIZE = 96
STRATEGY = "even"   # "even" or "random"
SEED = 123


def parse_hr_txt(txt_path: Path) -> Dict[str, float]:
    """Parse HR mappings into dict like {'S01_1': 76.0}."""
    hr: Dict[str, float] = {}
    if not txt_path.exists():
        return hr

    # Accept multiple separators and optional 'bpm'
    # Examples: S01_1:76bpm, S01_1 = 76, S01_1 76
    pattern = re.compile(
        r'^\s*([A-Za-z0-9_]+)\s*[:=\s]+\s*([0-9]+(?:\.[0-9]+)?)\s*(?:bpm)?\s*$',
        re.IGNORECASE
    )

    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip().strip("{").strip("}").strip(",")
        if not line:
            continue
        m = pattern.match(line)
        if m:
            hr[m.group(1)] = float(m.group(2))
    return hr


def safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps < 1e-3:
        fps = 30.0
    return fps


def read_frame_at_index(cap: cv2.VideoCapture, idx: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    chw = np.transpose(frame_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return chw


def sample_window(cap: cv2.VideoCapture, start_sec: float) -> Optional[np.ndarray]:
    fps = safe_video_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        return None

    ts = np.linspace(start_sec, start_sec + WINDOW_SEC, num=RGB_T, endpoint=False)
    frame_idxs = np.clip(np.rint(ts * fps).astype(int), 0, total_frames - 1)

    frames = []
    for idx in frame_idxs:
        fr = read_frame_at_index(cap, int(idx))
        if fr is None:
            return None
        frames.append(preprocess_frame(fr))

    arr = np.stack(frames, axis=0)         # (T,3,H,W)
    arr = np.transpose(arr, (1, 0, 2, 3))  # (3,T,H,W)
    return arr


def window_starts(duration: float) -> List[float]:
    max_start = duration - WINDOW_SEC
    if max_start < 0:
        return []
    if WINDOWS_PER_VIDEO <= 1:
        return [0.0]
    if STRATEGY == "random":
        return list(np.random.uniform(0.0, max_start, size=WINDOWS_PER_VIDEO))
    return list(np.linspace(0.0, max_start, num=WINDOWS_PER_VIDEO))


def find_hr_txt_for_subject(subj_dir: Path, subject: str) -> Optional[Path]:
    """Try common locations and fall back to any txt under subject."""
    candidate1 = subj_dir / f"{subject}.txt"            # Data/S01/S01.txt
    candidate2 = subj_dir / "S" / f"{subject}.txt"      # Data/S01/S/S01.txt (your case)

    if candidate1.exists():
        return candidate1
    if candidate2.exists():
        return candidate2

    # Fallback: first txt found anywhere under the subject directory
    txt_files = list(subj_dir.rglob("*.txt"))
    if txt_files:
        return sorted(txt_files)[0]

    return None


def main():
    np.random.seed(SEED)

    in_root = IN_ROOT
    out_root = OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)

    data_root = in_root / "Data"
    if not data_root.exists():
        raise FileNotFoundError(f"Expected {data_root} to exist. (Place script next to 'dataset' folder.)")

    rows = []
    subjects = sorted([p for p in data_root.iterdir() if p.is_dir() and p.name.upper().startswith("S")])

    for subj_dir in subjects:
        subject = subj_dir.name
        r_dir = subj_dir / "R"
        if not r_dir.exists():
            continue

        hr_txt = find_hr_txt_for_subject(subj_dir, subject)
        if hr_txt is None:
            print(f"[WARN] No HR txt found for {subject}. Skipping subject.")
            continue

        hr_map = parse_hr_txt(hr_txt)
        if not hr_map:
            print(f"[WARN] HR txt found but parsed 0 entries: {hr_txt}. Skipping subject.")
            continue

        out_subj = out_root / subject
        out_subj.mkdir(parents=True, exist_ok=True)

        for vid_path in sorted(r_dir.glob("*.avi")):
            stem = vid_path.stem  # e.g., S01_1
            hr_val = hr_map.get(stem)
            if hr_val is None:
                print(f"[WARN] Missing HR for {stem} (HR file: {hr_txt.name}). Skipping.")
                continue

            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                print(f"[WARN] Cannot open {vid_path}")
                continue

            fps = safe_video_fps(cap)
            frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            duration = frame_count / fps if fps > 0 else 0.0

            starts = window_starts(duration)
            if not starts:
                print(f"[WARN] Video too short for {WINDOW_SEC}s: {vid_path}")
                cap.release()
                continue

            for wi, start in enumerate(starts):
                arr = sample_window(cap, float(start))
                if arr is None:
                    print(f"[WARN] Failed window {wi} for {vid_path}")
                    continue

                out_name = f"{stem}_w{wi:03d}.npy"
                out_file = out_subj / out_name
                np.save(out_file, arr.astype(np.float32))

                rows.append({
                    "subject": subject,
                    "source_video": str(vid_path),
                    "window_idx": int(wi),
                    "start_sec": float(start),
                    "fps_reported": float(fps),
                    "hr": float(hr_val),
                    "npy": str(out_file),
                    "depth_available": 0
                })

            cap.release()

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_root / "index.csv", index=False)
        print(f"[OK] Created {len(df)} windows in {out_root}")
        print("[OK] index.csv saved.")
    else:
        print("[WARN] No windows created.")


if __name__ == "__main__":
    main()
