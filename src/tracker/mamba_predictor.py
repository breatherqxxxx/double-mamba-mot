import torch
import torch.nn as nn
from collections import deque
import numpy as np

from .motion_mamba import MambaMotionModel

class MambaPredictor:
    """
    在线跟踪时使用的运动预测器:
    - 维护最近 seq_len 帧的目标框 (cx,cy,w,h) 归一化到 [0,1]
    - 用训练好的 MambaMotionModel 预测下一帧位置
    - 接口风格类似于传统的KalmanFilter: 有 predict(), update()
    """

    def __init__(self,
                 img_width: int,
                 img_height: int,
                 model_path: str = None,
                 seq_len: int = 10,
                 device: str = None,
                 d_model: int = 64):
        """
        img_width, img_height: 当前视频/摄像头分辨率，用来做坐标归一化和反归一化
        model_path: 训练好的 motion_mamba_pretrained.pth
        seq_len: 我们在训练中用的历史长度（要和训练脚本一致）
        """

        self.img_w = float(img_width)
        self.img_h = float(img_height)
        self.seq_len = seq_len

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # 创建模型并加载权重
        self.model = MambaMotionModel(
            input_dim=4,
            d_model=d_model,
            d_state=16,
            d_conv=4,
            expand=2,
        ).to(self.device)
        self.model.eval()

        if model_path is not None:
            try:
                state = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state)
                print(f"[MambaPredictor] Loaded motion model weights from {model_path}")
            except Exception as e:
                print(f"[MambaPredictor] WARNING: Failed to load weights {model_path}: {e}")
                # 继续用随机初始化也行，但效果会差

        # 维护最近的历史轨迹序列: deque of np.array([cx,cy,w,h], normalized)
        self.history = deque(maxlen=self.seq_len)

        # 记住上一帧 bbox（像 xyxy 也好，tlwh 也好，外部Track自己存，你可以按需求存）
        self.last_bbox_tlwh = None  # 我们用 tlwh 存储在像素坐标里

    def _tlwh_to_cxcywh_norm(self, tlwh):
        # tlwh: [x, y, w, h] 像素
        x, y, w, h = tlwh
        cx = x + w / 2.0
        cy = y + h / 2.0
        return np.array([
            cx / self.img_w,
            cy / self.img_h,
            w  / self.img_w,
            h  / self.img_h,
        ], dtype=np.float32)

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
        """
        用当前检测到的bbox来更新历史。
        measured_tlwh: [x, y, w, h] in pixels
        """
        self.last_bbox_tlwh = np.array(measured_tlwh, dtype=np.float32)
        norm_vec = self._tlwh_to_cxcywh_norm(self.last_bbox_tlwh)
        self.history.append(norm_vec)

    def predict(self):
        """
        给出下一帧的bbox预测 (tlwh in pixel)。
        如果历史长度不够，就直接返回最后观测的bbox（类似于“匀速/保持”兜底）
        """
        # 没历史 or 只有一两个点，直接fallback成“别动”
        if self.last_bbox_tlwh is None:
            return None  # 还没初始化
        if len(self.history) < max(2, self.seq_len // 2):
            return self.last_bbox_tlwh.copy()

        # 把history的若干步拼成 [1, T, 4] 的tensor
        hist_arr = np.stack(self.history, axis=0)  # (T,4)
        hist_tensor = torch.from_numpy(hist_arr).unsqueeze(0).to(self.device)  # (1,T,4)

        with torch.no_grad():
            pred_next_norm = self.model(hist_tensor)  # (1,4)
        pred_next_norm = pred_next_norm.squeeze(0).cpu().numpy()  # (4,)

        pred_tlwh = self._cxcywh_norm_to_tlwh(pred_next_norm)
        return pred_tlwh
