"""
Dataset Builder: 4-second windows -> RGB(90) + Depth(32)
--------------------------------------------------------

Reads clips recorded by the split recorder:
  DataSamplesRaw/<subject>/<session>/<clip>/
    color/ frame_XXXXXX.jpg
    depth/ frame_XXXXXX.raw
    color_meta.csv
    depth_meta.csv

Creates fixed-size samples using TIMESTAMP-BASED resampling across the FULL 4s window:
- RGB: 90 frames (evenly spaced in time)
- Depth: 32 frames (evenly spaced in time)

Outputs one .npz per window + an index.csv.

Default behavior:
- One window per clip (from clip start to start+4s) if stride_sec <= 0
- Or multiple sliding windows with stride_sec (default 1.0s)

Output structure:
  <out_root>/
    index.csv
    <subject>/<session>/<clip>/win_000000.npz
    ...

Each .npz contains:
  rgb   uint8  (90, H, W, 3)  RGB order
  depth uint16 (32, h, w)
  t_rgb float64 (90,)
  t_d   float64 (32,)
  src   dict-like metadata arrays (see info keys)

Usage:
  python dataset_builder_4s_rgb90_depth32.py --in_root DataSamplesRaw --out_root DatasetOut
  python dataset_builder_4s_rgb90_depth32.py --subject default --session S1
  python dataset_builder_4s_rgb90_depth32.py --stride_sec 1.0
  python dataset_builder_4s_rgb90_depth32.py --rgb_resize 64 --depth_resize 64

Notes:
- Depth .raw assumed little-endian uint16, reshaped using width/height from depth_meta.csv.
- RGB decoded with OpenCV. If your saved .jpg are MJPG bytes, cv2.imread should work.
"""

import csv
import argparse
from pathlib import Path
import numpy as np
import cv2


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
                "format": int(r["format"]),
            })
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    # ensure sorted by timestamp
    rows.sort(key=lambda x: x["timestamp"])
    return rows


def nearest_index(times: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(times, t, side="left"))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if abs(times[i] - t) < abs(t - times[i-1]) else (i - 1)


def load_depth_raw(path: Path, h: int, w: int) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint16)
    if arr.size != h * w:
        raise RuntimeError(f"Depth size mismatch: {path} got {arr.size} expected {h*w}")
    return arr.reshape(h, w)


def sample_stream(meta_rows, frame_dir: Path, t_targets: np.ndarray, kind: str, resize: int):
    times = np.array([r["timestamp"] for r in meta_rows], dtype=np.float64)
    h0 = meta_rows[0]["height"]
    w0 = meta_rows[0]["width"]

    frames_out = []
    src_frames = []

    for tt in t_targets:
        idx = nearest_index(times, float(tt))
        fr = meta_rows[idx]["frame"]
        src_frames.append(fr)
        fname = f"frame_{fr:06d}"
        if kind == "rgb":
            img = cv2.imread(str(frame_dir / f"{fname}.jpg"), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read RGB {frame_dir / (fname + '.jpg')}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if resize and resize > 0:
                img = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_AREA)
            frames_out.append(img.astype(np.uint8))
        else:
            depth = load_depth_raw(frame_dir / f"{fname}.raw", h0, w0)
            if resize and resize > 0:
                depth = cv2.resize(depth, (resize, resize), interpolation=cv2.INTER_NEAREST)
            frames_out.append(depth.astype(np.uint16))

    frames_arr = np.stack(frames_out, axis=0)
    return frames_arr, np.array(src_frames, dtype=np.int32), times


def iter_clips(in_root: Path, subject: str | None, session: str | None):
    # expected structure: in_root/subject/session/clip/
    if subject:
        subjects = [in_root / subject]
    else:
        subjects = [p for p in in_root.iterdir() if p.is_dir()]

    for sdir in subjects:
        if not sdir.exists():
            continue
        if session:
            sessions = [sdir / session]
        else:
            sessions = [p for p in sdir.iterdir() if p.is_dir()]
        for sessdir in sessions:
            if not sessdir.exists():
                continue
            for clipdir in sessdir.iterdir():
                if clipdir.is_dir():
                    if (clipdir / "color_meta.csv").exists() and (clipdir / "depth_meta.csv").exists():
                        yield sdir.name, sessdir.name, clipdir.name, clipdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", type=str, default="DataSamplesRaw")
    ap.add_argument("--out_root", type=str, default="DatasetOut")
    ap.add_argument("--subject", type=str, default=None)
    ap.add_argument("--session", type=str, default=None)
    ap.add_argument("--window_sec", type=float, default=4.0)
    ap.add_argument("--stride_sec", type=float, default=1.0, help="<=0 means one window per clip")
    ap.add_argument("--rgb_T", type=int, default=90)
    ap.add_argument("--depth_T", type=int, default=32)
    ap.add_argument("--rgb_resize", type=int, default=64)
    ap.add_argument("--depth_resize", type=int, default=64)
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    index_path = out_root / "index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as fidx:
        widx = csv.writer(fidx)
        widx.writerow(["subject","session","clip","window_id","t_start","t_end","out_file"])

        total_windows = 0

        for subj, sess, clip, clipdir in iter_clips(in_root, args.subject, args.session):
            color_meta = read_meta_csv(clipdir / "color_meta.csv")
            depth_meta = read_meta_csv(clipdir / "depth_meta.csv")

            t0 = max(color_meta[0]["timestamp"], depth_meta[0]["timestamp"])
            t_last = min(color_meta[-1]["timestamp"], depth_meta[-1]["timestamp"])
            if (t_last - t0) < args.window_sec:
                # clip too short
                continue

            # window start times
            if args.stride_sec and args.stride_sec > 0:
                starts = np.arange(t0, t_last - args.window_sec + 1e-6, args.stride_sec, dtype=np.float64)
            else:
                starts = np.array([t0], dtype=np.float64)

            out_dir = out_root / subj / sess / clip
            out_dir.mkdir(parents=True, exist_ok=True)

            for wi, ts in enumerate(starts):
                te = float(ts + args.window_sec)

                t_rgb = np.linspace(ts, te, args.rgb_T, dtype=np.float64)
                t_d = np.linspace(ts, te, args.depth_T, dtype=np.float64)

                rgb, rgb_src, _ = sample_stream(color_meta, clipdir / "color", t_rgb, "rgb", args.rgb_resize)
                depth, d_src, _ = sample_stream(depth_meta, clipdir / "depth", t_d, "depth", args.depth_resize)

                out_file = out_dir / f"win_{wi:06d}.npz"
                np.savez_compressed(
                    out_file,
                    rgb=rgb,
                    depth=depth,
                    t_rgb=t_rgb,
                    t_d=t_d,
                    rgb_src=rgb_src,
                    depth_src=d_src,
                    window_start=np.float64(ts),
                    window_end=np.float64(te),
                    subject=subj,
                    session=sess,
                    clip=clip,
                )

                widx.writerow([subj, sess, clip, wi, f"{ts:.6f}", f"{te:.6f}", str(out_file)])
                total_windows += 1

        print("Wrote:", index_path)
        print("Total windows:", total_windows)


if __name__ == "__main__":
    main()
