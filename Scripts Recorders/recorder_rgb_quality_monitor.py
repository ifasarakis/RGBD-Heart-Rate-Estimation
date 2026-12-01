#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
recorder_rgb_quality_monitor.py

Recorder + online RGB quality monitor.

Purpose:
- Record 4s RGB-D clips as before
- Load pretrained RGB-only weights
- Score current RGB quality online
- Save rgb_quality.json inside every recorded clip

Before using:
1) Create RGB-only windows:
   python convert_pierleoni_rgb_to_rgb90_npy.py

2) Pretrain RGB quality model:
   python pretrain_rgb_quality_model.py --rgb_root ./rgb_only_windows --epochs 40 --save_path ./rgb_quality_model.pt

3) Run recorder:
   python recorder_rgb_quality_monitor.py --rgb_ckpt ./rgb_quality_model.pt

Output:
DataSamplesRaw/<Subject>/<Clip...>/
  color/
  depth/
  color_meta.csv
  depth_meta.csv
  hr.txt
  rgb_quality.json
"""

import argparse
import csv
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import pyorbbecsdk as ob
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode

from rgb_quality_scorer import RGBQualityScorer


DURATION_SEC = 4.0


class AsyncByteWriter:
    def __init__(self, maxsize=50000):
        self.q = queue.Queue(maxsize=maxsize)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def submit(self, path: Path, data: bytes):
        self.q.put((str(path), data))

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            path, data = item
            try:
                with open(path, "wb") as f:
                    f.write(data)
            except Exception as e:
                print(f"[Writer] {e} writing {path}")
            finally:
                self.q.task_done()

    def close(self):
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
        self.t.join(timeout=3.0)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def try_profile(plist, w, h, fmt, fps):
    try:
        return plist.get_video_stream_profile(w, h, fmt, fps)
    except Exception:
        return None


def pick_color_profile(pipeline: Pipeline):
    c_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    for w, h, fmt, fps in [
        (1280, 720, ob.OBFormat.MJPG, 30),
        (1280, 720, ob.OBFormat.MJPG, 25),
        (640, 480, ob.OBFormat.MJPG, 30),
        (640, 480, ob.OBFormat.MJPG, 25),
    ]:
        p = try_profile(c_list, w, h, fmt, fps)
        if p:
            return p
    return c_list.get_default_video_stream_profile()


def pick_depth_profile(pipeline: Pipeline):
    d_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    for fps in (25, 30, 20, 15, 12, 10, 6):
        p = try_profile(d_list, 512, 512, ob.OBFormat.Y16, fps)
        if p:
            return p
    return d_list.get_default_video_stream_profile()


def decode_mjpg_bytes(jpeg_bytes: bytes):
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def prompt_hr() -> str:
    s = input("Enter HR for this clip (bpm) or press Enter to fill later: ").strip()
    if not s:
        return "UNKNOWN"
    try:
        float(s)
        return s
    except Exception:
        print("Invalid number. Writing UNKNOWN. Edit hr.txt later.")
        return "UNKNOWN"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="DataSamplesRawQuality")
    ap.add_argument("--rgb_ckpt", default="rgb_quality_model.pt")
    ap.add_argument("--device", default=None, help="cuda or cpu. Default: auto")
    ap.add_argument("--score_interval", type=float, default=1.0)
    ap.add_argument("--rgb_t", type=int, default=90)
    ap.add_argument("--rgb_size", type=int, default=96)
    ap.add_argument("--roi_x1f", type=float, default=0.15)
    ap.add_argument("--roi_x2f", type=float, default=0.85)
    ap.add_argument("--roi_y1f", type=float, default=0.10)
    ap.add_argument("--roi_y2f", type=float, default=0.85)
    return ap.parse_args()


def main():
    args = parse_args()

    root = Path(args.root)
    subject = input("Enter Subject ID: ").strip()
    if not subject:
        print("Subject cannot be empty.")
        return

    scorer = RGBQualityScorer(
        checkpoint_path=args.rgb_ckpt,
        device=args.device,
        rgb_t=args.rgb_t,
        size=args.rgb_size,
        roi_fracs=(args.roi_x1f, args.roi_x2f, args.roi_y1f, args.roi_y2f),
    )

    pipeline = Pipeline()
    config = Config()

    color_prof = pick_color_profile(pipeline)
    depth_prof = pick_depth_profile(pipeline)
    config.enable_stream(color_prof)
    config.enable_stream(depth_prof)

    config.set_align_mode(OBAlignMode.SW_MODE)

    print("\nPress 'c' to record 4s clip | 'q' quit")
    print("RGB quality monitor starts after 90 RGB frames are buffered.\n")

    pipeline.start(config)
    writer = AsyncByteWriter()

    last_preview = np.zeros((480, 640, 3), dtype=np.uint8)
    last_score_time = 0.0
    last_quality = None

    try:
        while True:
            frames = pipeline.wait_for_frames(200)
            color_frame = frames.get_color_frame() if frames else None

            if color_frame is not None:
                try:
                    img = decode_mjpg_bytes(color_frame.get_data())
                    if img is not None:
                        last_preview = img
                        scorer.add_bgr_frame(img)
                except Exception as e:
                    print("[Preview decode]", e)

            now = time.time()
            if scorer.ready() and (now - last_score_time >= args.score_interval):
                try:
                    last_quality = scorer.predict_and_score()
                except Exception as e:
                    print("[RGB quality scoring error]", e)
                last_score_time = now

            disp = last_preview.copy()

            if last_quality is None:
                txt = "RGB Quality: buffering..."
                color = (255, 255, 255)
            else:
                q = last_quality["rgb_quality"]
                hr = last_quality["rgb_hr_bpm"]
                label = last_quality["quality_label"]
                txt = f"RGB-HR: {hr:.0f} BPM | RGB-Q: {q:.2f} {label}"

                if label == "GOOD":
                    color = (0, 255, 0)
                elif label == "MID":
                    color = (0, 255, 255)
                else:
                    color = (0, 0, 255)

            cv2.putText(disp, "Press 'c' record 4s | 'q' quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(disp, txt,
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            cv2.imshow("Recorder + RGB Quality Monitor", disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c"):
                hr_text = prompt_hr()

                clip_name = time.strftime("Clip%Y%m%d_%H%M%S")
                clip_dir = root / subject / clip_name
                color_dir = clip_dir / "color"
                depth_dir = clip_dir / "depth"
                ensure_dir(color_dir)
                ensure_dir(depth_dir)

                (clip_dir / "hr.txt").write_text(hr_text, encoding="utf-8")
                quality_at_start = last_quality

                color_meta = open(clip_dir / "color_meta.csv", "w", newline="", encoding="utf-8")
                depth_meta = open(clip_dir / "depth_meta.csv", "w", newline="", encoding="utf-8")
                cw = csv.writer(color_meta)
                dw = csv.writer(depth_meta)
                cw.writerow(["frame", "timestamp", "width", "height", "format"])
                dw.writerow(["frame", "timestamp", "width", "height", "format"])

                c_idx = 0
                d_idx = 0
                rec_start = time.time()

                print(f"Recording to {clip_dir} | HR={hr_text}")
                quality_samples = []
                if quality_at_start is not None:
                    quality_samples.append(quality_at_start)

                while time.time() - rec_start < DURATION_SEC:
                    frames2 = pipeline.wait_for_frames(120)
                    tnow = time.time()
                    c = frames2.get_color_frame() if frames2 else None
                    d = frames2.get_depth_frame() if frames2 else None

                    if c is not None:
                        fname = f"frame_{c_idx:06d}"
                        writer.submit(color_dir / f"{fname}.jpg", c.get_data())
                        cw.writerow([c_idx, f"{tnow:.6f}", c.get_width(), c.get_height(), int(c.get_format())])
                        c_idx += 1

                        try:
                            img = decode_mjpg_bytes(c.get_data())
                            if img is not None:
                                scorer.add_bgr_frame(img)
                        except Exception:
                            pass

                    if d is not None:
                        fname = f"frame_{d_idx:06d}"
                        writer.submit(depth_dir / f"{fname}.raw", d.get_data())
                        dw.writerow([d_idx, f"{tnow:.6f}", d.get_width(), d.get_height(), int(d.get_format())])
                        d_idx += 1

                    if scorer.ready() and (tnow - last_score_time >= args.score_interval):
                        try:
                            last_quality = scorer.predict_and_score()
                            quality_samples.append(last_quality)
                        except Exception as e:
                            print("[RGB quality scoring error]", e)
                        last_score_time = tnow

                color_meta.close()
                depth_meta.close()

                if quality_samples:
                    q_vals = [x["rgb_quality"] for x in quality_samples]
                    hr_vals = [x["rgb_hr_bpm"] for x in quality_samples]
                    comp_keys = ["prediction_stability", "brightness", "motion", "sharpness"]

                    comp_mean = {}
                    for k in comp_keys:
                        comp_mean[k] = float(np.mean([x["components"][k] for x in quality_samples]))

                    mean_q = float(np.mean(q_vals))
                    quality_summary = {
                        "clip": clip_name,
                        "subject": subject,
                        "manual_hr": hr_text,
                        "mean_rgb_hr_bpm": float(np.mean(hr_vals)),
                        "std_rgb_hr_bpm": float(np.std(hr_vals)),
                        "mean_rgb_quality": mean_q,
                        "min_rgb_quality": float(np.min(q_vals)),
                        "max_rgb_quality": float(np.max(q_vals)),
                        "quality_label": "GOOD" if mean_q >= 0.70 else "MID" if mean_q >= 0.45 else "BAD",
                        "component_mean": comp_mean,
                        "samples": quality_samples,
                    }
                else:
                    quality_summary = {
                        "clip": clip_name,
                        "subject": subject,
                        "manual_hr": hr_text,
                        "mean_rgb_quality": None,
                        "quality_label": "UNKNOWN",
                        "samples": [],
                    }

                (clip_dir / "rgb_quality.json").write_text(
                    json.dumps(quality_summary, indent=2),
                    encoding="utf-8"
                )

                print(f"Saved: RGB={c_idx}, Depth={d_idx}, HR={hr_text}, "
                      f"RGB-Q={quality_summary.get('mean_rgb_quality')}\n")

    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
        try:
            writer.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
