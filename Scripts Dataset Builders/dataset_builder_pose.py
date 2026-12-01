#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import argparse
from pathlib import Path

import numpy as np
import cv2
from ultralytics import YOLO


class PoseROIExtractor:
    def __init__(self, weights="yolov8n-pose.pt", conf=0.25):
        self.model = YOLO(weights)
        self.conf = conf

    def get_keypoints(self, img):
        res = self.model(img, conf=self.conf, verbose=False)
        if not res or res[0].keypoints is None:
            return None
        kpts = res[0].keypoints.xy.cpu().numpy()
        if len(kpts) == 0:
            return None
        return kpts[0]  # (17,2)

    def face_bbox(self, kpts, w, h):
        if kpts.shape[0] < 3:
            return None

        pts = [kpts[i] for i in [0, 1, 2] if not np.isnan(kpts[i]).any()]
        if len(pts) < 2:
            return None

        pts = np.array(pts)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)

        pad_x = (x2 - x1) * 0.6
        pad_y = (y2 - y1) * 1.2

        return self.clamp(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, w, h)

    def chest_bbox(self, kpts, w, h):
        if kpts.shape[0] < 7:
            return None
        if np.isnan(kpts[5]).any() or np.isnan(kpts[6]).any():
            return None

        x1, y1 = kpts[5]
        x2, y2 = kpts[6]

        cx = (x1 + x2) / 2.0
        width = abs(x2 - x1)

        box_w = width * 1.2
        box_h = width * 1.0

        return self.clamp(cx - box_w / 2, y1, cx + box_w / 2, y1 + box_h, w, h)

    @staticmethod
    def clamp(x1, y1, x2, y2, w, h):
        x1 = int(max(0, min(x1, w - 1)))
        y1 = int(max(0, min(y1, h - 1)))
        x2 = int(max(x1 + 1, min(x2, w)))
        y2 = int(max(y1 + 1, min(y2, h)))
        return x1, y1, x2, y2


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
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if abs(times[i] - t) < abs(t - times[i - 1]) else i - 1


def load_depth_raw(path: Path, h: int, w: int) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint16)
    if arr.size != h * w:
        raise RuntimeError(f"Depth size mismatch for {path}: got {arr.size}, expected {h*w}")
    return arr.reshape(h, w)


def read_hr(clipdir: Path) -> float:
    p = clipdir / "hr.txt"
    if not p.exists():
        return -1.0
    try:
        return float(p.read_text(encoding="utf-8").strip())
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


def center_crop_depth(d: np.ndarray, frac: float = 0.5) -> np.ndarray:
    h, w = d.shape[:2]
    crop_w = max(1, int(w * frac))
    crop_h = max(1, int(h * frac))
    x1 = max(0, (w - crop_w) // 2)
    y1 = max(0, (h - crop_h) // 2)
    x2 = min(w, x1 + crop_w)
    y2 = min(h, y1 + crop_h)
    return d[y1:y2, x1:x2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", default="DataSamplesRaw")
    ap.add_argument("--out_root", default="DatasetOut_pose")
    ap.add_argument("--window_sec", type=float, default=3.8)
    ap.add_argument("--stride_sec", type=float, default=1.0)
    ap.add_argument("--rgb_T", type=int, default=90)
    ap.add_argument("--depth_T", type=int, default=32)
    ap.add_argument("--resize", type=int, default=96)
    ap.add_argument("--pose_weights", type=str, default="yolov8n-pose.pt")
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    pose = PoseROIExtractor(weights=args.pose_weights)

    index_path = out_root / "index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as fidx:
        writer = csv.writer(fidx)
        writer.writerow(["subject", "clip", "window_id", "hr", "out_file"])

        for subj, clip, clipdir in iter_clips(in_root):
            hr = read_hr(clipdir)

            cmeta = read_meta_csv(clipdir / "color_meta.csv")
            dmeta = read_meta_csv(clipdir / "depth_meta.csv")

            times_rgb = np.array([r["timestamp"] for r in cmeta], dtype=np.float64)
            times_depth = np.array([r["timestamp"] for r in dmeta], dtype=np.float64)

            # overlap only
            t0 = max(times_rgb[0], times_depth[0])
            t1 = min(times_rgb[-1], times_depth[-1])

            if (t1 - t0) < args.window_sec:
                continue

            starts = np.arange(t0, t1 - args.window_sec + 1e-6, args.stride_sec)

            for wi, ts in enumerate(starts):
                te = ts + args.window_sec
                t_rgb = np.linspace(ts, te, args.rgb_T, dtype=np.float64)
                t_d = np.linspace(ts, te, args.depth_T, dtype=np.float64)

                # detect on middle RGB frame
                mid_idx = nearest_index(times_rgb, float(t_rgb[len(t_rgb) // 2]))
                fr_mid = cmeta[mid_idx]["frame"]
                img_mid = cv2.imread(str(clipdir / "color" / f"frame_{fr_mid:06d}.jpg"), cv2.IMREAD_COLOR)

                if img_mid is None:
                    continue

                kpts = pose.get_keypoints(img_mid)

                face_box = None
                chest_box_rgb = None
                if kpts is not None:
                    Hrgb, Wrgb = img_mid.shape[:2]
                    face_box = pose.face_bbox(kpts, Wrgb, Hrgb)
                    chest_box_rgb = pose.chest_bbox(kpts, Wrgb, Hrgb)

                rgb_frames = []
                depth_frames = []

                # RGB from face ROI
                for tt in t_rgb:
                    idx = nearest_index(times_rgb, float(tt))
                    fr = cmeta[idx]["frame"]
                    img = cv2.imread(str(clipdir / "color" / f"frame_{fr:06d}.jpg"), cv2.IMREAD_COLOR)
                    if img is None:
                        raise RuntimeError(f"Failed to read RGB frame_{fr:06d}.jpg in {clipdir}")

                    if face_box is not None:
                        x1, y1, x2, y2 = face_box
                        crop = img[y1:y2, x1:x2]
                        if crop.size > 0:
                            img = crop

                    img = cv2.resize(img, (args.resize, args.resize), interpolation=cv2.INTER_AREA)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    rgb_frames.append(img)

                # Depth from chest ROI, scaled from RGB -> Depth coords
                depth_h = dmeta[0]["height"]
                depth_w = dmeta[0]["width"]
                Hrgb, Wrgb = img_mid.shape[:2]

                for tt in t_d:
                    idx = nearest_index(times_depth, float(tt))
                    fr = dmeta[idx]["frame"]

                    d = load_depth_raw(
                        clipdir / "depth" / f"frame_{fr:06d}.raw",
                        depth_h,
                        depth_w
                    )

                    if chest_box_rgb is not None:
                        x1, y1, x2, y2 = chest_box_rgb

                        sx = depth_w / float(Wrgb)
                        sy = depth_h / float(Hrgb)

                        x1d = int(round(x1 * sx))
                        x2d = int(round(x2 * sx))
                        y1d = int(round(y1 * sy))
                        y2d = int(round(y2 * sy))

                        x1d = max(0, min(x1d, depth_w - 1))
                        x2d = max(x1d + 1, min(x2d, depth_w))
                        y1d = max(0, min(y1d, depth_h - 1))
                        y2d = max(y1d + 1, min(y2d, depth_h))

                        crop_d = d[y1d:y2d, x1d:x2d]

                        if crop_d.size > 0:
                            d = crop_d
                        else:
                            d = center_crop_depth(d, frac=0.5)
                    else:
                        d = center_crop_depth(d, frac=0.5)

                    if d.size == 0:
                        raise RuntimeError(f"Empty depth crop in {clipdir}, frame {fr}")

                    d = cv2.resize(d, (args.resize, args.resize), interpolation=cv2.INTER_NEAREST)
                    depth_frames.append(d)

                out_file = out_root / subj / clip / f"win_{wi:06d}.npz"
                out_file.parent.mkdir(parents=True, exist_ok=True)

                np.savez_compressed(
                    out_file,
                    rgb=np.array(rgb_frames, dtype=np.uint8),      # (90,96,96,3)
                    depth=np.array(depth_frames, dtype=np.uint16), # (32,96,96)
                    hr=np.float32(hr),
                )

                writer.writerow([subj, clip, wi, hr, str(out_file)])

    print("DONE")
    print(f"Wrote: {index_path}")


if __name__ == "__main__":
    main()