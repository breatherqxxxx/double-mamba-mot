# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from collections import deque
import numpy as np
from typing import Optional, Dict, Tuple

from .motion_mamba import MambaMotionModel

# 全局缓存：{(model_path, d_model, device): loaded_model}
_MODEL_CACHE: Dict[Tuple[str, int, str], nn.Module] = {}


def _get_shared_model(model_path: Optional[str], device: str, d_model: int) -> nn.Module:
    key = (str(model_path), int(d_model), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model = MambaMotionModel(
        input_dim=4,
        d_model=d_model,
        d_state=16,
        d_conv=4,
        expand=2,
    ).to(device)
    model.eval()
    if model_path:
        try:
            state = torch.load(model_path, map_location=device)
            model.load_state_dict(state, strict=True)
            print(f"[MambaPredictor] Loaded motion model weights from {model_path}")
        except Exception as e:
            print(f"[MambaPredictor] WARNING: Failed to load weights {model_path}: {e}")
    _MODEL_CACHE[key] = model
    return model


class MambaPredictor:
    """
    在线运动预测器：
    - 维护最近 seq_len 帧的 [cx,cy,w,h]（归一化）
    - 用共享的 MambaMotionModel 预测下一帧 tlwh（像素）
    - 提供 predict()/update() 接口
    """
    def __init__(self,
                 img_width: int,
                 img_height: int,
                 model_path: Optional[str] = None,
                 seq_len: int = 10,
                 device: Optional[str] = None,
                 d_model: int = 64):
        self.img_w = float(img_width)
        self.img_h = float(img_height)
        self.seq_len = int(seq_len)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = _get_shared_model(model_path, self.device, d_model)
        self.history = deque(maxlen=self.seq_len)
        self.last_bbox_tlwh = None  # 最近一次观测

    def _tlwh_to_cxcywh_norm(self, tlwh):
        x, y, w, h = tlwh
        cx = x + w / 2.0
        cy = y + h / 2.0
        return np.array([cx / self.img_w, cy / self.img_h, w / self.img_w, h / self.img_h],
                        dtype=np.float32)

    def _cxcywh_norm_to_tlwh(self, cxcywh_norm):
        cx_n, cy_n, w_n, h_n = cxcywh_norm
        w = w_n * self.img_w
        h = h_n * self.img_h
        cx = cx_n * self.img_w
        cy = cy_n * self.img_h
        x = cx - w / 2.0
        y = cy - h / 2.0
        return np.array([x, y, w, h], dtype=np.float32)

    def update(self, measured_tlwh):
        self.last_bbox_tlwh = np.array(measured_tlwh, dtype=np.float32)
        self.history.append(self._tlwh_to_cxcywh_norm(self.last_bbox_tlwh))

    @torch.no_grad()
    def predict(self):
        if self.last_bbox_tlwh is None:
            return None
        if len(self.history) < max(2, self.seq_len // 2):
            return self.last_bbox_tlwh.copy()
        hist = np.stack(self.history, axis=0)  # (T,4)
        hist_t = torch.from_numpy(hist).unsqueeze(0).to(self.device)  # (1,T,4)
        pred_next = self.model(hist_t).squeeze(0).cpu().numpy()  # (4,)
        return self._cxcywh_norm_to_tlwh(pred_next)
