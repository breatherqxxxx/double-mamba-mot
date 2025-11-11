# -*- coding: utf-8 -*-
import numpy as np
from typing import Optional, Union

from .mamba_predictor import MambaPredictor
from .kalman_filter import KalmanFilter  # 你的 KF 实现

# -------------------------
# 坐标格式互转
# -------------------------
def xyxy_to_tlwh(bbox_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    w = x2 - x1
    h = y2 - y1
    return np.array([x1, y1, w, h], dtype=np.float32)

def tlwh_to_xyxy(bbox_tlwh: np.ndarray) -> np.ndarray:
    x, y, w, h = bbox_tlwh.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)

def xyxy_to_cah(bbox_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    a = w / (h if h > 1e-6 else 1.0)
    return np.array([cx, cy, a, h], dtype=np.float32)

def cah_to_xyxy(bbox_cah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = bbox_cah.astype(np.float32)
    w = a * h
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.array([x1, y1, x2, y2], dtype=np.float32)

# -------------------------
# Track
# -------------------------
class Track:
    _next_id = 1

    def __init__(self,
                 init_bbox_xyxy: np.ndarray,
                 score: float,
                 class_id: int,
                 frame_w: int,
                 frame_h: int,
                 mamba_weight_path: Optional[str] = None,
                 seq_len: int = 10):
        self.track_id = Track._next_id
        Track._next_id += 1

        self.bbox = init_bbox_xyxy.astype(np.float32)
        self.score = float(score)
        self.class_id = int(class_id)

        self.time_since_update = 0
        self.hits = 1
        self.age = 1
        self.state = "Tentative"
        self.predicted_bbox = self.bbox.copy()

        # 运动模型：优先 Mamba，失败回落 KF
        self.use_mamba_motion = False
        try:
            if mamba_weight_path and mamba_weight_path.strip() != "":
                self.motion_model: Union[KalmanFilter, MambaPredictor] = MambaPredictor(
                    img_width=frame_w, img_height=frame_h,
                    model_path=mamba_weight_path, seq_len=seq_len)
                self.use_mamba_motion = True
                self.motion_model.update(xyxy_to_tlwh(self.bbox))
            else:
                raise RuntimeError("no mamba path")
        except Exception as e:
            # 回落 KF
            self.motion_model = KalmanFilter()
            self.motion_model.initiate(xyxy_to_cah(self.bbox))
            self.use_mamba_motion = False

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        if self.use_mamba_motion:
            tlwh_pred = self.motion_model.predict()
            self.predicted_bbox = tlwh_to_xyxy(tlwh_pred if tlwh_pred is not None else xyxy_to_tlwh(self.bbox))
        else:
            self.motion_model.predict()
            cah_pred = self.motion_model.x[:4].flatten()
            self.predicted_bbox = cah_to_xyxy(cah_pred)
        return self.predicted_bbox

    def update(self, new_bbox_xyxy: np.ndarray, new_score: float, new_class_id: int):
        self.bbox = new_bbox_xyxy.astype(np.float32)
        self.score = float(new_score)
        self.class_id = int(new_class_id)   # 修复：不能写成 int(class_id)

        self.time_since_update = 0
        self.hits += 1

        if self.use_mamba_motion:
            self.motion_model.update(xyxy_to_tlwh(self.bbox))
        else:
            self.motion_model.update(xyxy_to_cah(self.bbox))

        if self.hits >= 3:
            self.state = "Confirmed"

    @property
    def is_confirmed(self) -> bool:
        return self.state == "Confirmed"

    @property
    def is_lost(self) -> bool:
        return self.state == "Lost"

    def mark_lost(self):
        self.state = "Lost"
