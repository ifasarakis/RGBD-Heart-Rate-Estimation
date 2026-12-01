#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
realtime_pose_deepsort_4s_pipeline.py

4-second multi-person RGB-D capture + pose ROI pipeline.

Pipeline
--------
Orbbec Femto Bolt RGB + Depth (software aligned)
    -> YOLOv8 Pose person detection / keypoints
    -> DeepSORT identity tracking
    -> per tracked person:
         person bounding box
         RGB face ROI (nose + eyes)
         Depth chest ROI (shoulders)
    -> collect for exactly 4 seconds after pressing 'c'
    -> timestamp-resample each valid track to:
         RGB   : 90 x 96 x 96 x 3 uint8
         Depth : 32 x 96 x 96 uint16
    -> save one model-ready .npz per tracked person
    -> optional FusionHRModelV4 / train_transf_v5 checkpoint inference

Controls
--------
c : start a 4-second capture
q : quit

Important design choices
------------------------
1) DeepSORT detections are passed in LTWH format:
       [left, top, width, height]

2) YOLO Pose is used for BOTH person detection and pose keypoints.

3) Face ROI:
       nose + left eye + right eye
   Chest ROI:
       left shoulder + right shoulder

4) The camera uses software depth-to-color alignment. Bounding boxes are
   still scaled if RGB/depth dimensions differ.

5) This creates the newer training format directly:
       RGB   (90, 96, 96, 3)
       Depth (32, 96, 96)

6) --prompt_hr is optional and should normally be used only for single-person
   labelled captures.

Example
-------
python realtime_pose_deepsort_4s_pipeline.py --device cuda

Latest V5.1 HR inference is enabled by default:
python realtime_pose_deepsort_4s_pipeline.py --device cuda

The default checkpoint is:
    ./best_transf_v5_1_long.pt

To use another checkpoint:
python realtime_pose_deepsort_4s_pipeline.py ^
    --device cuda ^
    --checkpoint path_to_checkpoint.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

import pyorbbecsdk as ob
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode


DURATION_SEC = 4.0
RGB_T = 90
DEPTH_T = 32
OUT_SIZE = 96


@dataclass
class PoseDetection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    keypoints_xy: Optional[np.ndarray] = None
    keypoints_conf: Optional[np.ndarray] = None


@dataclass
class TrackSample:
    t: float
    face_rgb: np.ndarray
    chest_depth: np.ndarray
    person_bbox: Tuple[int, int, int, int]
    face_bbox: Tuple[int, int, int, int]
    chest_bbox: Tuple[int, int, int, int]
    pose_matched: bool


@dataclass
class TrackBuffer:
    track_id: str
    samples: List[TrackSample] = field(default_factory=list)

    def add(self, s: TrackSample) -> None:
        self.samples.append(s)

    @property
    def first_t(self) -> float:
        return self.samples[0].t if self.samples else math.nan

    @property
    def last_t(self) -> float:
        return self.samples[-1].t if self.samples else math.nan

    @property
    def duration(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return max(0.0, self.last_t - self.first_t)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def track_key(track_id: Any) -> str:
    try:
        return f"id_{int(track_id):04d}"
    except (TypeError, ValueError):
        return f"id_{str(track_id)}"


def clamp_xyxy(x1, y1, x2, y2, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = int(max(0, min(round(float(x1)), w - 1)))
    y1 = int(max(0, min(round(float(y1)), h - 1)))
    x2 = int(max(x1 + 1, min(round(float(x2)), w)))
    y2 = int(max(y1 + 1, min(round(float(y2)), h)))
    return x1, y1, x2, y2


def scale_bbox(
    box: Tuple[int, int, int, int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    sx = dst_w / float(max(1, src_w))
    sy = dst_h / float(max(1, src_h))
    return clamp_xyxy(x1 * sx, y1 * sy, x2 * sx, y2 * sy, dst_w, dst_h)


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def get_track_xyxy(track) -> Tuple[int, int, int, int]:
    if hasattr(track, "to_ltrb"):
        vals = track.to_ltrb()
    elif hasattr(track, "to_tlbr"):
        vals = track.to_tlbr()
    else:
        raise AttributeError("DeepSORT Track has neither to_ltrb() nor to_tlbr().")
    x1, y1, x2, y2 = [int(v) for v in vals]
    return x1, y1, x2, y2


def nearest_indices(times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    if len(times) == 0:
        raise ValueError("Cannot resample an empty sequence.")
    idxs = []
    for tt in target_times:
        i = int(np.searchsorted(times, tt, side="left"))
        if i <= 0:
            idxs.append(0)
        elif i >= len(times):
            idxs.append(len(times) - 1)
        else:
            prev_i = i - 1
            idxs.append(i if abs(times[i] - tt) < abs(tt - times[prev_i]) else prev_i)
    return np.asarray(idxs, dtype=np.int32)


def normalize_depth_for_model(depth: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32)
    return np.clip(d / 10000.0, 0.0, 1.0)


def _keypoint_valid(
    kpts: np.ndarray,
    idx: int,
    confs: Optional[np.ndarray],
    min_conf: float,
) -> bool:
    if kpts is None or idx >= len(kpts):
        return False
    x, y = kpts[idx]
    if not np.isfinite(x) or not np.isfinite(y):
        return False
    if x <= 0 and y <= 0:
        return False
    if confs is not None and idx < len(confs):
        if not np.isfinite(confs[idx]) or float(confs[idx]) < min_conf:
            return False
    return True


def face_bbox_from_pose(
    kpts: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    person_box: Tuple[int, int, int, int],
    w: int,
    h: int,
    min_kpt_conf: float,
) -> Tuple[Tuple[int, int, int, int], bool]:
    if kpts is not None:
        ids = [i for i in (0, 1, 2) if _keypoint_valid(kpts, i, confs, min_kpt_conf)]
        if len(ids) >= 2:
            pts = np.asarray([kpts[i] for i in ids], dtype=np.float32)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            pad_x = max(4.0, (x2 - x1) * 0.6)
            pad_y = max(6.0, (y2 - y1) * 1.2)
            return clamp_xyxy(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, w, h), True

    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    fallback = clamp_xyxy(
        px1 + 0.20 * pw,
        py1 + 0.02 * ph,
        px1 + 0.80 * pw,
        py1 + 0.36 * ph,
        w, h,
    )
    return fallback, False


def chest_bbox_from_pose(
    kpts: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    person_box: Tuple[int, int, int, int],
    w: int,
    h: int,
    min_kpt_conf: float,
) -> Tuple[Tuple[int, int, int, int], bool]:
    if kpts is not None:
        if (
            _keypoint_valid(kpts, 5, confs, min_kpt_conf)
            and _keypoint_valid(kpts, 6, confs, min_kpt_conf)
        ):
            x1, y1 = kpts[5]
            x2, y2 = kpts[6]
            cx = (x1 + x2) / 2.0
            shoulder_w = max(4.0, abs(x2 - x1))
            box_w = shoulder_w * 1.2
            box_h = shoulder_w * 1.0
            return clamp_xyxy(
                cx - box_w / 2.0,
                min(y1, y2),
                cx + box_w / 2.0,
                min(y1, y2) + box_h,
                w,
                h,
            ), True

    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    fallback = clamp_xyxy(
        px1 + 0.12 * pw,
        py1 + 0.22 * ph,
        px1 + 0.88 * pw,
        py1 + 0.62 * ph,
        w, h,
    )
    return fallback, False


def try_profile(plist, w, h, fmt, fps):
    try:
        return plist.get_video_stream_profile(w, h, fmt, fps)
    except Exception:
        return None


def pick_color_profile(pipeline: Pipeline):
    profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    for w, h, fmt, fps in [
        (1280, 720, ob.OBFormat.MJPG, 30),
        (1280, 720, ob.OBFormat.MJPG, 25),
        (640, 480, ob.OBFormat.MJPG, 30),
        (640, 480, ob.OBFormat.RGB, 30),
    ]:
        p = try_profile(profiles, w, h, fmt, fps)
        if p:
            return p
    return profiles.get_default_video_stream_profile()


def pick_depth_profile(pipeline: Pipeline):
    profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    for fps in (30, 25, 20, 15, 12, 10, 6):
        p = try_profile(profiles, 512, 512, ob.OBFormat.Y16, fps)
        if p:
            return p
    return profiles.get_default_video_stream_profile()


def decode_color_frame(color_frame) -> np.ndarray:
    h, w = color_frame.get_height(), color_frame.get_width()
    fmt = color_frame.get_format()
    buf = np.frombuffer(color_frame.get_data(), dtype=np.uint8)

    if fmt == ob.OBFormat.RGB:
        rgb = buf.reshape(h, w, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == ob.OBFormat.BGR:
        return buf.reshape(h, w, 3)
    if fmt == ob.OBFormat.MJPG:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode MJPG color frame.")
        return img
    if fmt == ob.OBFormat.YUYV:
        yuyv = buf.reshape(h, w, 2)
        return cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUY2)
    if fmt == ob.OBFormat.NV12:
        yuv = buf.reshape((h * 3) // 2, w)
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)

    raise RuntimeError(f"Unsupported color format: {fmt}")


def decode_depth_frame(depth_frame) -> np.ndarray:
    h, w = depth_frame.get_height(), depth_frame.get_width()
    d = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
    if d.size != h * w:
        raise RuntimeError(f"Unexpected depth buffer size {d.size}, expected {h*w}")
    return d.reshape(h, w)


def run_pose_detection(
    pose_model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
) -> List[PoseDetection]:
    result_list = pose_model(frame_bgr, conf=conf, classes=[0], verbose=False)
    if not result_list:
        return []

    result = result_list[0]
    if result.boxes is None:
        return []

    all_xy = None
    all_kconf = None
    if result.keypoints is not None:
        try:
            all_xy = result.keypoints.xy.detach().cpu().numpy()
        except Exception:
            all_xy = None
        try:
            if result.keypoints.conf is not None:
                all_kconf = result.keypoints.conf.detach().cpu().numpy()
        except Exception:
            all_kconf = None

    out: List[PoseDetection] = []
    H, W = frame_bgr.shape[:2]

    for i, box in enumerate(result.boxes):
        cls = int(box.cls[0])
        if cls != 0:
            continue
        x1, y1, x2, y2 = box.xyxy[0].detach().cpu().tolist()
        bbox = clamp_xyxy(x1, y1, x2, y2, W, H)
        score = float(box.conf[0])
        kxy = all_xy[i] if all_xy is not None and i < len(all_xy) else None
        kconf = all_kconf[i] if all_kconf is not None and i < len(all_kconf) else None
        out.append(PoseDetection(bbox=bbox, confidence=score, keypoints_xy=kxy, keypoints_conf=kconf))

    return out


def deep_sort_detections(pose_dets: List[PoseDetection]):
    raw = []
    for d in pose_dets:
        x1, y1, x2, y2 = d.bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        raw.append(([x1, y1, bw, bh], d.confidence, "person"))
    return raw


def match_track_to_pose(
    track_box: Tuple[int, int, int, int],
    pose_dets: List[PoseDetection],
    min_iou: float,
) -> Optional[PoseDetection]:
    best = None
    best_iou = 0.0
    for d in pose_dets:
        score = bbox_iou(track_box, d.bbox)
        if score > best_iou:
            best_iou = score
            best = d
    return best if best is not None and best_iou >= min_iou else None


def import_fusion_model():
    try:
        from Transformer_Model_Fusion_v4 import FusionHRModelV4
        return FusionHRModelV4
    except ImportError:
        from models.Transformer_Model_Fusion_v4 import FusionHRModelV4
        return FusionHRModelV4


class FusionPredictor:
    def __init__(self, checkpoint: str, device: str, forced_rgb_quality: float):
        FusionHRModelV4 = import_fusion_model()

        self.device = torch.device(device)
        self.forced_rgb_quality = float(np.clip(forced_rgb_quality, 0.0, 1.0))

        ckpt = torch.load(checkpoint, map_location=self.device)
        if not isinstance(ckpt, dict):
            raise RuntimeError("Expected checkpoint dict from train_transf_v5.py.")
        state = ckpt.get("model", ckpt)
        cfg = ckpt.get("args", {}) or {}

        def cfgv(name, default):
            return cfg.get(name, default)

        self.hr_mean = float(ckpt.get("hr_mean", cfgv("hr_mean", 80.0)))
        self.hr_scale = float(ckpt.get("hr_scale", cfgv("hr_scale", 40.0)))

        self.model = FusionHRModelV4(
            d_model=int(cfgv("d_model", 128)),
            nhead=int(cfgv("nhead", 4)),
            num_layers=int(cfgv("num_layers", 2)),
            dim_ff=int(cfgv("dim_ff", 256)),
            dropout=float(cfgv("dropout", 0.1)),
            depth_dropout_p=float(cfgv("depth_dropout_p", 0.5)),
        ).to(self.device)

        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.no_grad()
    def predict_bpm(self, rgb90: np.ndarray, depth32: np.ndarray) -> float:
        rgb = rgb90.astype(np.float32) / 255.0
        rgb = np.transpose(rgb, (3, 0, 1, 2))[None, ...]
        depth = normalize_depth_for_model(depth32)[None, None, ...]

        rgb_t = torch.from_numpy(rgb).to(self.device)
        depth_t = torch.from_numpy(depth).to(self.device)
        depth_available = torch.ones((1, 1), dtype=torch.float32, device=self.device)
        rgb_quality = torch.full(
            (1, 1),
            self.forced_rgb_quality,
            dtype=torch.float32,
            device=self.device,
        )

        y_norm = self.model(rgb_t, depth_t, depth_available, rgb_quality)
        bpm = y_norm * self.hr_scale + self.hr_mean
        value = float(bpm.reshape(-1)[0].detach().cpu())
        if not np.isfinite(value):
            raise RuntimeError("Model returned non-finite HR prediction.")
        return value


def build_model_window(
    buf: TrackBuffer,
    capture_start: float,
    capture_end: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray([s.t for s in buf.samples], dtype=np.float64)

    rgb_targets = np.linspace(capture_start, capture_end, RGB_T, endpoint=False, dtype=np.float64)
    depth_targets = np.linspace(capture_start, capture_end, DEPTH_T, endpoint=False, dtype=np.float64)

    rgb_idx = nearest_indices(times, rgb_targets)
    depth_idx = nearest_indices(times, depth_targets)

    rgb90 = np.stack([buf.samples[i].face_rgb for i in rgb_idx], axis=0).astype(np.uint8)
    depth32 = np.stack([buf.samples[i].chest_depth for i in depth_idx], axis=0).astype(np.uint16)

    rgb_src_t = times[rgb_idx]
    depth_src_t = times[depth_idx]
    return rgb90, depth32, rgb_src_t, depth_src_t


def save_capture(
    clip_dir: Path,
    buffers: Dict[str, TrackBuffer],
    capture_start: float,
    capture_end: float,
    args,
    manual_hr: float,
    predictor: Optional[FusionPredictor],
) -> Dict[str, Any]:
    ensure_dir(clip_dir)
    tracks_dir = clip_dir / "tracks"
    ensure_dir(tracks_dir)

    summary: Dict[str, Any] = {
        "clip": clip_dir.name,
        "duration_sec": float(capture_end - capture_start),
        "manual_hr": None if manual_hr < 0 else float(manual_hr),
        "rgb_T": RGB_T,
        "depth_T": DEPTH_T,
        "size": OUT_SIZE,
        "tracks": {},
    }

    for key, buf in sorted(buffers.items()):
        if not buf.samples:
            continue

        if buf.duration < args.min_track_sec:
            summary["tracks"][key] = {
                "saved": False,
                "reason": f"visible only {buf.duration:.2f}s < min {args.min_track_sec:.2f}s",
                "samples": len(buf.samples),
            }
            continue

        rgb90, depth32, rgb_src_t, depth_src_t = build_model_window(
            buf, capture_start, capture_end
        )

        pose_fraction = float(np.mean([1.0 if s.pose_matched else 0.0 for s in buf.samples]))

        track_dir = tracks_dir / key
        ensure_dir(track_dir)
        out_npz = track_dir / "window_4s.npz"

        np.savez_compressed(
            out_npz,
            rgb=rgb90,
            depth=depth32,
            hr=np.float32(manual_hr),
            depth_available=np.float32(1.0),
            rgb_quality=np.float32(args.rgb_quality),
            source=np.array("orbbec_tracked_pose_4s"),
            track_id=np.array(str(buf.track_id)),
            rgb_src_t=rgb_src_t.astype(np.float64),
            depth_src_t=depth_src_t.astype(np.float64),
        )

        pred_bpm = None
        pred_error = None
        if predictor is not None:
            try:
                pred_bpm = predictor.predict_bpm(rgb90, depth32)
            except Exception as e:
                pred_error = str(e)

        meta = {
            "saved": True,
            "npz": str(out_npz),
            "samples_collected": len(buf.samples),
            "visible_duration_sec": float(buf.duration),
            "first_seen_offset_sec": float(buf.first_t - capture_start),
            "last_seen_offset_sec": float(buf.last_t - capture_start),
            "pose_match_fraction": pose_fraction,
            "predicted_hr_bpm": pred_bpm,
            "prediction_error": pred_error,
        }
        summary["tracks"][key] = meta

        (track_dir / "track_meta.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )

    (clip_dir / "clip_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="4s Orbbec + YOLO Pose + DeepSORT tracked HR data pipeline"
    )

    p.add_argument("--out_root", default="./TrackedPose4s")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pose_weights", default="yolov8n-pose.pt")
    p.add_argument("--pose_conf", type=float, default=0.35)
    p.add_argument("--kpt_conf", type=float, default=0.20)
    p.add_argument("--track_pose_iou", type=float, default=0.20)

    p.add_argument("--max_age", type=int, default=60)
    p.add_argument("--n_init", type=int, default=3)

    p.add_argument(
        "--min_track_sec",
        type=float,
        default=2.5,
        help="Minimum visible duration inside the 4s capture to save a track.",
    )

    p.add_argument(
        "--prompt_hr",
        action="store_true",
        help="Ask for one HR label before each 4s capture. Use for single-person clips.",
    )

    p.add_argument(
        "--checkpoint",
        default="./best_transf_v5_1_long.pt",
        help="Latest V5.1 long-trained checkpoint. Default: ./best_transf_v5_1_long.pt",
    )
    p.add_argument(
        "--rgb_quality",
        type=float,
        default=1.0,
        help="Constant RGB quality sent to FusionHRModelV4 if inference is enabled.",
    )

    return p.parse_args()


def prompt_manual_hr() -> float:
    s = input("Enter HR for this 4s clip (bpm), or Enter for UNKNOWN: ").strip()
    if not s:
        return -1.0
    try:
        v = float(s)
        return v if np.isfinite(v) else -1.0
    except Exception:
        print("Invalid HR -> using UNKNOWN (-1).")
        return -1.0


def main():
    args = parse_args()
    out_root = Path(args.out_root)
    ensure_dir(out_root)

    print("Loading YOLO Pose...")
    pose_model = YOLO(args.pose_weights)
    try:
        pose_model.to(args.device)
    except Exception:
        pass

    tracker = DeepSort(max_age=args.max_age, n_init=args.n_init)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Latest HR checkpoint not found: {checkpoint_path}\n"
            "Expected the V5.1 long-trained weights: best_transf_v5_1_long.pt\n"
            "Place the checkpoint next to this script or pass --checkpoint <path>."
        )

    print(f"Loading latest HR checkpoint: {checkpoint_path}")
    predictor = FusionPredictor(
        checkpoint=str(checkpoint_path),
        device=args.device,
        forced_rgb_quality=args.rgb_quality,
    )
    print(
        f"HR model loaded | hr_mean={predictor.hr_mean:.1f} "
        f"| hr_scale={predictor.hr_scale:.1f}"
    )

    pipeline = Pipeline()
    config = Config()

    color_profile = pick_color_profile(pipeline)
    depth_profile = pick_depth_profile(pipeline)

    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    config.set_align_mode(OBAlignMode.SW_MODE)

    print(
        "COLOR:",
        f"{color_profile.get_width()}x{color_profile.get_height()}",
        f"fps={color_profile.get_fps()}",
    )
    print(
        "DEPTH:",
        f"{depth_profile.get_width()}x{depth_profile.get_height()}",
        f"fps={depth_profile.get_fps()}",
    )

    print("\nControls: 'c' = record exactly 4s | 'q' = quit\n")
    pipeline.start(config)

    recording = False
    capture_start = 0.0
    capture_end_target = 0.0
    capture_clip_dir: Optional[Path] = None
    capture_buffers: Dict[str, TrackBuffer] = {}
    capture_hr = -1.0
    latest_predictions: Dict[str, float] = {}

    try:
        while True:
            frameset = pipeline.wait_for_frames(200)
            if not frameset:
                continue

            color_frame = frameset.get_color_frame()
            depth_frame = frameset.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            now = time.time()

            try:
                frame_bgr = decode_color_frame(color_frame)
                frame_depth = decode_depth_frame(depth_frame)
            except Exception as e:
                print("[frame decode error]", e)
                continue

            H, W = frame_bgr.shape[:2]
            DH, DW = frame_depth.shape[:2]

            pose_dets = run_pose_detection(
                pose_model=pose_model,
                frame_bgr=frame_bgr,
                conf=args.pose_conf,
            )

            tracks = tracker.update_tracks(
                deep_sort_detections(pose_dets),
                frame=frame_bgr,
            )

            vis = frame_bgr.copy()

            for tr in tracks:
                if not tr.is_confirmed():
                    continue

                tid = tr.track_id
                key = track_key(tid)

                try:
                    tx1, ty1, tx2, ty2 = get_track_xyxy(tr)
                    person_box = clamp_xyxy(tx1, ty1, tx2, ty2, W, H)
                except Exception:
                    continue

                pose_det = match_track_to_pose(
                    person_box,
                    pose_dets,
                    min_iou=args.track_pose_iou,
                )

                kpts = pose_det.keypoints_xy if pose_det is not None else None
                kconf = pose_det.keypoints_conf if pose_det is not None else None

                face_box, face_pose = face_bbox_from_pose(
                    kpts, kconf, person_box, W, H, args.kpt_conf
                )
                chest_box_rgb, chest_pose = chest_bbox_from_pose(
                    kpts, kconf, person_box, W, H, args.kpt_conf
                )

                fx1, fy1, fx2, fy2 = face_box
                face_bgr = frame_bgr[fy1:fy2, fx1:fx2]

                chest_box_depth = scale_bbox(
                    chest_box_rgb,
                    src_w=W,
                    src_h=H,
                    dst_w=DW,
                    dst_h=DH,
                )
                dx1, dy1, dx2, dy2 = chest_box_depth
                chest_depth = frame_depth[dy1:dy2, dx1:dx2]

                if face_bgr.size == 0 or chest_depth.size == 0:
                    continue

                face_bgr_96 = cv2.resize(
                    face_bgr, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA
                )
                face_rgb_96 = cv2.cvtColor(face_bgr_96, cv2.COLOR_BGR2RGB)

                chest_depth_96 = cv2.resize(
                    chest_depth,
                    (OUT_SIZE, OUT_SIZE),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.uint16)

                if recording:
                    buf = capture_buffers.setdefault(
                        key, TrackBuffer(track_id=str(tid))
                    )
                    buf.add(
                        TrackSample(
                            t=now,
                            face_rgb=face_rgb_96.astype(np.uint8),
                            chest_depth=chest_depth_96,
                            person_bbox=person_box,
                            face_bbox=face_box,
                            chest_bbox=chest_box_rgb,
                            pose_matched=bool(face_pose and chest_pose),
                        )
                    )

                x1, y1, x2, y2 = person_box
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (255, 255, 0), 2)
                cx1, cy1, cx2, cy2 = chest_box_rgb
                cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (255, 0, 255), 2)

                pose_text = "POSE" if (face_pose and chest_pose) else "FALLBACK"
                hr_now = latest_predictions.get(key)
                hr_text = f" | HR {hr_now:.0f} BPM" if hr_now is not None else ""
                cv2.putText(
                    vis,
                    f"{key} {pose_text}{hr_text}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            if recording and now >= capture_end_target:
                recording = False
                capture_end = now

                assert capture_clip_dir is not None
                summary = save_capture(
                    clip_dir=capture_clip_dir,
                    buffers=capture_buffers,
                    capture_start=capture_start,
                    capture_end=capture_end,
                    args=args,
                    manual_hr=capture_hr,
                    predictor=predictor,
                )

                saved = sum(
                    1 for x in summary["tracks"].values() if x.get("saved", False)
                )
                print(
                    f"\n4s capture finished: {capture_clip_dir}\n"
                    f"Tracks seen={len(capture_buffers)} | model-ready tracks saved={saved}\n"
                )
                for key, meta in summary["tracks"].items():
                    if meta.get("saved"):
                        pred = meta.get("predicted_hr_bpm")
                        if isinstance(pred, (float, int)) and np.isfinite(pred):
                            latest_predictions[key] = float(pred)
                        pred_txt = f" | HR={pred:.1f} BPM" if isinstance(pred, (float, int)) else ""
                        print(
                            f"  {key}: samples={meta['samples_collected']} "
                            f"duration={meta['visible_duration_sec']:.2f}s"
                            f"{pred_txt}"
                        )
                    else:
                        print(f"  {key}: skipped ({meta.get('reason')})")

                capture_buffers = {}
                capture_clip_dir = None

            if recording:
                remaining = max(0.0, capture_end_target - now)
                cv2.putText(
                    vis,
                    f"REC 4s | remaining {remaining:.1f}s",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    vis,
                    "Press 'c' = capture 4s | 'q' = quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

            cv2.putText(
                vis,
                "green=person | cyan=face RGB | magenta=chest depth",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow("4s Pose + DeepSORT RGB-D HR Pipeline", vis)
            keypress = cv2.waitKey(1) & 0xFF

            if keypress == ord("q"):
                break

            if keypress == ord("c") and not recording:
                capture_hr = prompt_manual_hr() if args.prompt_hr else -1.0

                clip_name = time.strftime("Clip%Y%m%d_%H%M%S")
                capture_clip_dir = out_root / clip_name
                ensure_dir(capture_clip_dir)

                capture_buffers = {}
                capture_start = time.time()
                capture_end_target = capture_start + DURATION_SEC
                recording = True

                print(
                    f"\nRecording exactly {DURATION_SEC:.1f}s -> {capture_clip_dir}"
                )

    finally:
        if recording and capture_clip_dir is not None and capture_buffers:
            capture_end = time.time()
            try:
                save_capture(
                    clip_dir=capture_clip_dir,
                    buffers=capture_buffers,
                    capture_start=capture_start,
                    capture_end=capture_end,
                    args=args,
                    manual_hr=capture_hr,
                    predictor=predictor,
                )
                print(f"Saved partial capture: {capture_clip_dir}")
            except Exception as e:
                print("[partial save error]", e)

        try:
            pipeline.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
