#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rgb_quality_scorer.py

Online RGB quality scorer.

Uses:
1) pretrained RGB-only HR model
2) prediction stability over recent windows
3) brightness quality
4) motion quality
5) sharpness quality
"""

from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from rgb_quality_model import RGBQualityHRModel


def clamp01(x):
    return float(max(0.0, min(1.0, x)))


def fixed_center_crop(img, x1f=0.15, x2f=0.85, y1f=0.10, y2f=0.85):
    h, w = img.shape[:2]
    x1 = int(round(w * x1f))
    x2 = int(round(w * x2f))
    y1 = int(round(h * y1f))
    y2 = int(round(h * y2f))
    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(y1 + 1, min(y2, h))
    return img[y1:y2, x1:x2]


def brightness_score(frames_rgb):
    if len(frames_rgb) == 0:
        return 0.0
    means = []
    sat_low = []
    sat_high = []

    for fr in frames_rgb:
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        means.append(float(gray.mean()))
        sat_low.append(float((gray < 8).mean()))
        sat_high.append(float((gray > 247).mean()))

    mean_luma = float(np.mean(means))
    low_clip = float(np.mean(sat_low))
    high_clip = float(np.mean(sat_high))

    if mean_luma < 25:
        q_luma = 0.05
    elif mean_luma < 55:
        q_luma = (mean_luma - 25) / 30.0 * 0.5
    elif mean_luma <= 190:
        q_luma = 1.0
    elif mean_luma <= 230:
        q_luma = 1.0 - (mean_luma - 190) / 40.0 * 0.6
    else:
        q_luma = 0.2

    q_clip = 1.0 - min(1.0, (low_clip + high_clip) * 4.0)
    return clamp01(0.75 * q_luma + 0.25 * q_clip)


def motion_score(frames_rgb):
    if len(frames_rgb) < 3:
        return 0.5

    diffs = []
    prev = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    for fr in frames_rgb[1:]:
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        diffs.append(float(np.mean(np.abs(gray - prev))))
        prev = gray

    m = float(np.mean(diffs))
    return clamp01(1.0 - (m / 0.08))


def sharpness_score(frames_rgb):
    if len(frames_rgb) == 0:
        return 0.0
    vals = []
    step = max(1, len(frames_rgb) // 12)
    for fr in frames_rgb[::step]:
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    v = float(np.mean(vals))
    return clamp01((v - 10.0) / 80.0)


def prediction_stability_score(pred_history, min_preds=3):
    vals = np.array(list(pred_history), dtype=np.float32)
    if len(vals) < min_preds:
        return 0.5

    std = float(np.std(vals[-min(6, len(vals)):]))
    return clamp01(1.0 - (std / 10.0))


class RGBQualityScorer:
    def __init__(
        self,
        checkpoint_path="rgb_quality_model.pt",
        device=None,
        rgb_t=90,
        size=96,
        pred_history=8,
        roi_fracs=(0.15, 0.85, 0.10, 0.85),
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rgb_t = int(rgb_t)
        self.size = int(size)
        self.roi_fracs = roi_fracs

        self.model = RGBQualityHRModel().to(self.device)
        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device)

        if isinstance(ckpt, dict) and "model" in ckpt:
            self.model.load_state_dict(ckpt["model"])
            self.hr_mean = float(ckpt.get("hr_mean", ckpt.get("args", {}).get("hr_mean", 80.0)))
            self.hr_scale = float(ckpt.get("hr_scale", ckpt.get("args", {}).get("hr_scale", 40.0)))
        else:
            self.model.load_state_dict(ckpt)
            self.hr_mean = 80.0
            self.hr_scale = 40.0

        self.model.eval()

        self.frame_buffer = deque(maxlen=self.rgb_t)
        self.pred_history = deque(maxlen=int(pred_history))
        self.last_result = None

    def add_bgr_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x1f, x2f, y1f, y2f = self.roi_fracs
        roi = fixed_center_crop(rgb, x1f=x1f, x2f=x2f, y1f=y1f, y2f=y2f)
        roi = cv2.resize(roi, (self.size, self.size), interpolation=cv2.INTER_AREA)
        self.frame_buffer.append(roi)

    def ready(self):
        return len(self.frame_buffer) >= self.rgb_t

    def _make_tensor(self):
        frames = list(self.frame_buffer)
        arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
        arr = np.transpose(arr, (3, 0, 1, 2))
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_and_score(self):
        if not self.ready():
            return None

        frames = list(self.frame_buffer)
        x = self._make_tensor()

        pred_norm = self.model(x)
        hr_bpm = float((pred_norm * self.hr_scale + self.hr_mean).detach().cpu().item())

        if 30.0 <= hr_bpm <= 220.0:
            self.pred_history.append(hr_bpm)

        q_pred = prediction_stability_score(self.pred_history)
        q_bright = brightness_score(frames)
        q_motion = motion_score(frames)
        q_sharp = sharpness_score(frames)

        quality = (
            0.40 * q_pred +
            0.25 * q_bright +
            0.20 * q_motion +
            0.15 * q_sharp
        )
        quality = clamp01(quality)

        if quality >= 0.70:
            label = "GOOD"
        elif quality >= 0.45:
            label = "MID"
        else:
            label = "BAD"

        result = {
            "timestamp": time.time(),
            "rgb_hr_bpm": hr_bpm,
            "rgb_quality": quality,
            "quality_label": label,
            "components": {
                "prediction_stability": q_pred,
                "brightness": q_bright,
                "motion": q_motion,
                "sharpness": q_sharp,
            },
            "pred_history": list(self.pred_history),
        }
        self.last_result = result
        return result
