"""
Dataset Builder (4s): RGB(90) + Depth(32) + HR from hr.txt
----------------------------------------------------------

Input clip structure:
DataSamplesRaw/<subject>/<clip>/
  color/, depth/, color_meta.csv, depth_meta.csv, hr.txt

- Reads hr.txt once per clip:
    - numeric -> used as label
    - missing/UNKNOWN/invalid -> hr = -1.0

Output:
DatasetOut/index.csv with hr column
DatasetOut/<subject>/<clip>/win_000000.npz (includes hr key)

Usage:
  python dataset_builder_4s_rgb90_depth32_with_hr.py --in_root DataSamplesRaw --out_root DatasetOut --stride_sec 1.0
"""

import csv, argparse
from pathlib import Path
import numpy as np
import cv2

def clamp_xyxy(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(x1 + 1, min(int(x2), w))
    y2 = max(y1 + 1, min(int(y2), h))
    return x1, y1, x2, y2


def fixed_center_roi_xyxy(w: int, h: int, x1f=0.15, x2f=0.85, y1f=0.10, y2f=0.85):
    """Deterministic center ROI to include face + upper torso.

    Fractions are relative to full frame size.
    Defaults tuned for: RGB 1280x720, depth 512x512 with centered subject.
    """
    x1 = int(round(w * float(x1f)))
    x2 = int(round(w * float(x2f)))
    y1 = int(round(h * float(y1f)))
    y2 = int(round(h * float(y2f)))
    return clamp_xyxy(x1, y1, x2, y2, w, h)


def read_meta_csv(path: Path):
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
        raise RuntimeError(f"No rows in {path}")
    return rows


def nearest_index(times: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(times, t, side="left"))
    if i <= 0: return 0
    if i >= len(times): return len(times) - 1
    return i if abs(times[i] - t) < abs(t - times[i-1]) else (i-1)


def load_depth_raw(path: Path, h: int, w: int) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint16)
    if arr.size != h*w:
        raise RuntimeError(f"Depth size mismatch for {path}: got {arr.size}, expected {h*w}")
    return arr.reshape(h, w)


def sample_rgb(meta, frame_dir: Path, t_targets: np.ndarray, resize: int, roi_fracs,):
    times = np.array([r["timestamp"] for r in meta], dtype=np.float64)
    frames, src = [], []
    for tt in t_targets:
        idx = nearest_index(times, float(tt))
        fr = meta[idx]["frame"]
        src.append(fr)
        img = cv2.imread(str(frame_dir / f"frame_{fr:06d}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read RGB frame_{fr:06d}.jpg")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Fixed center ROI crop
        x1f, x2f, y1f, y2f = roi_fracs
        Hc, Wc = img.shape[:2]
        x1, y1, x2, y2 = fixed_center_roi_xyxy(Wc, Hc, x1f=x1f, x2f=x2f, y1f=y1f, y2f=y2f)
        img = img[y1:y2, x1:x2]
        if resize > 0:
            img = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_AREA)
        frames.append(img.astype(np.uint8))
    return np.stack(frames, 0), np.array(src, dtype=np.int32)


def sample_depth(meta, frame_dir: Path, t_targets: np.ndarray, resize: int, roi_fracs, depth_fill_zeros: bool):
    times = np.array([r["timestamp"] for r in meta], dtype=np.float64)
    h0, w0 = meta[0]["height"], meta[0]["width"]
    frames, src = [], []
    for tt in t_targets:
        idx = nearest_index(times, float(tt))
        fr = meta[idx]["frame"]
        src.append(fr)
        d = load_depth_raw(frame_dir / f"frame_{fr:06d}.raw", h0, w0)
        # Fixed center ROI crop
        x1f, x2f, y1f, y2f = roi_fracs
        x1, y1, x2, y2 = fixed_center_roi_xyxy(w0, h0, x1f=x1f, x2f=x2f, y1f=y1f, y2f=y2f)
        d = d[y1:y2, x1:x2]
        # Optional: replace zeros (holes/outside valid FOV) with median(depth>0)
        if depth_fill_zeros and np.any(d == 0) and np.any(d > 0):
            med = np.median(d[d > 0]).astype(np.float32)
            d = d.astype(np.float32)
            d[d == 0] = med
            d = d.astype(np.uint16)
        if resize > 0:
            d = cv2.resize(d, (resize, resize), interpolation=cv2.INTER_NEAREST)
        frames.append(d.astype(np.uint16))
    return np.stack(frames, 0), np.array(src, dtype=np.int32)


def read_hr(clipdir: Path) -> float:
    p = clipdir / "hr.txt"
    if not p.exists():
        return -1.0
    s = p.read_text(encoding="utf-8").strip()
    if not s or s.upper() == "UNKNOWN":
        return -1.0
    try:
        return float(s)
    except Exception:
        return -1.0


def iter_clips(in_root: Path):
    for sdir in in_root.iterdir():
        if not sdir.is_dir():
            continue
        for clipdir in sdir.iterdir():
            if not clipdir.is_dir():
                continue
            if (clipdir / "color_meta.csv").exists() and (clipdir / "depth_meta.csv").exists():
                yield sdir.name, clipdir.name, clipdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", type=str, default="DataSamplesRaw")
    ap.add_argument("--out_root", type=str, default="DatasetOut")
    ap.add_argument("--window_sec", type=float, default=4.0)
    ap.add_argument("--stride_sec", type=float, default=1.0)
    ap.add_argument("--rgb_T", type=int, default=90)
    ap.add_argument("--depth_T", type=int, default=32)
    ap.add_argument("--rgb_resize", type=int, default=96)
    ap.add_argument("--depth_resize", type=int, default=96)

    # FIXED CENTER ROI (only)
    ap.add_argument("--roi_x1f", type=float, default=0.15)
    ap.add_argument("--roi_x2f", type=float, default=0.85)
    ap.add_argument("--roi_y1f", type=float, default=0.10)
    ap.add_argument("--roi_y2f", type=float, default=0.85)
    ap.add_argument("--depth_fill_zeros", action="store_true",
                    help="Replace depth==0 inside ROI by median(depth>0) before resize (recommended)")
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    index_path = out_root / "index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as fidx:
        w = csv.writer(fidx)
        w.writerow(["subject","clip","window_id","t_start","t_end","hr","out_file"])

        total = 0
        for subj, clip, clipdir in iter_clips(in_root):
            hr = read_hr(clipdir)
            cmeta = read_meta_csv(clipdir / "color_meta.csv")
            dmeta = read_meta_csv(clipdir / "depth_meta.csv")

            t0 = max(cmeta[0]["timestamp"], dmeta[0]["timestamp"])
            t_last = min(cmeta[-1]["timestamp"], dmeta[-1]["timestamp"])
            if (t_last - t0) < args.window_sec:
                continue

            starts = np.arange(t0, t_last - args.window_sec + 1e-6, args.stride_sec, dtype=np.float64)
            out_dir = out_root / subj / clip
            out_dir.mkdir(parents=True, exist_ok=True)

            for wi, ts in enumerate(starts):
                te = float(ts + args.window_sec)
                t_rgb = np.linspace(ts, te, args.rgb_T, dtype=np.float64)
                t_d = np.linspace(ts, te, args.depth_T, dtype=np.float64)

                roi_fracs = (args.roi_x1f, args.roi_x2f, args.roi_y1f, args.roi_y2f)
                rgb, rgb_src = sample_rgb(cmeta, clipdir / "color", t_rgb, args.rgb_resize, roi_fracs)
                depth, d_src = sample_depth(dmeta, clipdir / "depth", t_d, args.depth_resize, roi_fracs, args.depth_fill_zeros)

                out_file = out_dir / f"win_{wi:06d}.npz"
                np.savez_compressed(
                    out_file,
                    rgb=rgb, depth=depth,
                    t_rgb=t_rgb, t_d=t_d,
                    rgb_src=rgb_src, depth_src=d_src,
                    window_start=np.float64(ts), window_end=np.float64(te),
                    subject=subj, clip=clip,
                    hr=np.float32(hr),
                )
                w.writerow([subj, clip, wi, f"{ts:.6f}", f"{te:.6f}", f"{hr:.4f}", str(out_file)])
                total += 1

    print("Wrote:", index_path)
    print("Total windows:", total)


if __name__ == "__main__":
    main()
