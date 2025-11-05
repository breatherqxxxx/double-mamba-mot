import numpy as np
from .mamba_predictor import MambaPredictor
from .kalman_filter import KalmanFilter # 你的 KF 文件
from typing import Optional, Union

# =========================
# 数据格式转换
# =========================

def xyxy_to_tlwh(bbox_xyxy: np.ndarray) -> np.ndarray:
    """ [x1,y1,x2,y2] -> [t,l,w,h] (Mamba 格式) """
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    w = x2 - x1
    h = y2 - y1
    return np.array([x1, y1, w, h], dtype=np.float32)

def tlwh_to_xyxy(bbox_tlwh: np.ndarray) -> np.ndarray:
    """ [t,l,w,h] -> [x1,y1,x2,y2] (Mamba 格式) """
    x, y, w, h = bbox_tlwh.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)

def xyxy_to_cah(bbox_xyxy: np.ndarray) -> np.ndarray:
    """ [x1,y1,x2,y2] -> [cx, cy, a, h] (KF 格式) """
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    a = w / h if h > 0 else 0.0 # 宽高比
    return np.array([cx, cy, a, h], dtype=np.float32)

def cah_to_xyxy(bbox_cah: np.ndarray) -> np.ndarray:
    """ [cx, cy, a, h] -> [x1,y1,x2,y2] (KF 格式) """
    cx, cy, a, h = bbox_cah.astype(np.float32)
    w = a * h
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.array([x1, y1, x2, y2], dtype=np.float32)

# =========================
# Track 类
# =========================

class Track:
    _next_id = 1

    def __init__(
        self,
        init_bbox_xyxy: np.ndarray,
        score: float,
        class_id: int,
        frame_w: int,
        frame_h: int,
        mamba_weight_path: Optional[str] = None,
        seq_len: int = 10,
    ):
        self.track_id = Track._next_id
        Track._next_id += 1

        self.bbox = init_bbox_xyxy.astype(np.float32)
        self.score = float(score)
        self.class_id = int(class_id) # <--- 构造函数中 'class_id' 是正确的

        self.time_since_update = 0
        self.hits = 1
        self.age = 1
        self.state = "Tentative"
        self.predicted_bbox = self.bbox.copy()

        # 运动模型二选一
        self.motion_model: Union[KalmanFilter, MambaPredictor]
        self.use_mamba_motion = False

        if mamba_weight_path and mamba_weight_path.strip() != "":
            # 选项 A: 使用 Mamba
            try:
                self.motion_model = MambaPredictor(
                    img_width=frame_w,
                    img_height=frame_h,
                    model_path=mamba_weight_path,
                    seq_len=seq_len,
                )
                self.use_mamba_motion = True
                # 使用 Mamba 的 tlwh 格式初始化
                self.motion_model.update(xyxy_to_tlwh(self.bbox))
            except Exception as e:
                print(f"[WARN] Track {self.track_id}: MambaPredictor 加载失败. 回退到 KalmanFilter. Error: {e}")
                self.motion_model = KalmanFilter()
                # 使用 KF 的 cah 格式初始化
                self.motion_model.initiate(xyxy_to_cah(self.bbox))
        else:
            # 选项 B: 使用默认卡尔曼滤波
            self.motion_model = KalmanFilter()
            # 使用 KF 的 cah 格式初始化
            self.motion_model.initiate(xyxy_to_cah(self.bbox))

    def predict(self):
        """
        预测下一帧位置。
        会自动处理 Mamba (tlwh) 和 KF (cah) 的格式。
        """
        self.age += 1
        self.time_since_update += 1

        if self.use_mamba_motion:
            # Mamba 分支
            tlwh_pred = self.motion_model.predict() # 返回 tlwh
            if tlwh_pred is None:
                self.predicted_bbox = self.bbox.copy()
            else:
                self.predicted_bbox = tlwh_to_xyxy(tlwh_pred)
        else:
            # KF 分支
            self.motion_model.predict() # 不返回, 更新内部状态
            cah_pred = self.motion_model.x[:4].flatten() # 从内部状态获取 cah
            self.predicted_bbox = cah_to_xyxy(cah_pred)

        return self.predicted_bbox

    def update(self, new_bbox_xyxy: np.ndarray, new_score: float, new_class_id: int):
        """
        使用新的检测框更新轨迹。
        会自动处理 Mamba (tlwh) 和 KF (cah) 的格式。
        """
        self.bbox = new_bbox_xyxy.astype(np.float32)
        self.score = float(new_score)
        
        # --- 这是你的 BUG 修复 ---
        self.class_id = int(new_class_id) # NOT int(class_id)
        # -------------------------

        self.time_since_update = 0
        self.hits += 1

        if self.use_mamba_motion:
            # Mamba 分支
            self.motion_model.update(xyxy_to_tlwh(self.bbox))
        else:
            # KF 分支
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