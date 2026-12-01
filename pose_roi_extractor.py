import numpy as np
import cv2
from ultralytics import YOLO

class PoseROIExtractor:
    def __init__(self, weights="yolov8n-pose.pt", conf=0.25):
        self.model = YOLO(weights)
        self.conf = conf

    def get_keypoints(self, img):
        results = self.model(img, conf=self.conf, verbose=False)
        if not results or results[0].keypoints is None:
            return None
        
        kpts = results[0].keypoints.xy.cpu().numpy()  # (N,17,2)
        if len(kpts) == 0:
            return None
        
        return kpts[0]  # assume 1 person

    def face_bbox(self, kpts, w, h):
        # keypoints:
        # 0 nose, 1 left_eye, 2 right_eye
        pts = [kpts[i] for i in [0,1,2] if not np.isnan(kpts[i]).any()]
        if len(pts) < 2:
            return None
        
        pts = np.array(pts)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)

        pad_x = (x_max - x_min) * 0.6
        pad_y = (y_max - y_min) * 1.2

        return self._clamp(
            x_min - pad_x,
            y_min - pad_y,
            x_max + pad_x,
            y_max + pad_y,
            w, h
        )

    def chest_bbox(self, kpts, w, h):
        # shoulders: 5 left, 6 right
        if np.isnan(kpts[5]).any() or np.isnan(kpts[6]).any():
            return None
        
        x1, y1 = kpts[5]
        x2, y2 = kpts[6]

        cx = (x1 + x2) / 2
        width = abs(x2 - x1)

        # chest box κάτω από shoulders
        box_w = width * 1.2
        box_h = width * 1.0

        return self._clamp(
            cx - box_w/2,
            y1,
            cx + box_w/2,
            y1 + box_h,
            w, h
        )

    def _clamp(self, x1, y1, x2, y2, w, h):
        x1 = int(max(0, min(x1, w-1)))
        y1 = int(max(0, min(y1, h-1)))
        x2 = int(max(0, min(x2, w)))
        y2 = int(max(0, min(y2, h)))
        return x1, y1, x2, y2

    def extract(self, img):
        H, W = img.shape[:2]
        kpts = self.get_keypoints(img)

        if kpts is None:
            return None, None

        face = self.face_bbox(kpts, W, H)
        chest = self.chest_bbox(kpts, W, H)

        return face, chest