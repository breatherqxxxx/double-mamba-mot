# src/matching/gray_mamba_cost.py
import os, math
import numpy as np
from dataclasses import dataclass

def _iou_xywh_xywh(box_a, box_b):
    # box: [x, y, w, h]
    ax1, ay1 = box_a[..., 0], box_a[..., 1]
    ax2, ay2 = ax1 + box_a[..., 2], ay1 + box_a[..., 3]
    bx1, by1 = box_b[..., 0], box_b[..., 1]
    bx2, by2 = bx1 + box_b[..., 2], by1 + box_b[..., 3]
    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h
    area_a = box_a[..., 2] * box_a[..., 3]
    area_b = box_b[..., 2] * box_b[..., 3]
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union

def _cosine_sim_matrix(A, B):
    # A: T x D  (tracks), B: Dets x D
    if A is None or B is None:
        return None
    if len(A) == 0 or len(B) == 0:
        return None
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return np.clip(A @ B.T, -1.0, 1.0)  # T x D

@dataclass
class GrayMambaCostOptions:
    tau_low: float = 0.20
    tau_high: float = 0.50
    # 温度/标定
    temp_mot: float = 0.50
    temp_app: float = 0.25
    # 灰区内的基准权重(会再乘以动态置信度)
    beta_gray_iou: float = 0.20
    beta_gray_mot: float = 0.40
    beta_gray_app: float = 0.40
    # 非灰区（一般用不上，保持一致性）
    beta_hi_iou: float = 1.00
    beta_lo_iou: float = 0.00
    # 外观新鲜度时间常数（帧）
    app_fresh_tau: float = 5.0
    # 可选：将“本帧进入灰区”写日志，便于灰区切片评测
    gray_log_path: str | None = None
    # 低 IoU 的大惩罚
    large_cost: float = 1e6

class GrayMambaCostBuilder:
    def __init__(self, opts: GrayMambaCostOptions):
        self.o = opts
        if self.o.gray_log_path:
            os.makedirs(os.path.dirname(self.o.gray_log_path), exist_ok=True)

    def _conf_iou(self, iou):
        # 把灰区 [tau_low, tau_high] 线性映射到 [0,1]
        tl, th = self.o.tau_low, self.o.tau_high
        return np.clip((iou - tl) / max(1e-6, (th - tl)), 0.0, 1.0)

    def _conf_mot(self, d_mot):
        # d_mot ∈ [0,1]（越小越好），用 exp(-d/temp) 得到置信
        return np.exp(-np.maximum(0.0, d_mot) / max(1e-6, self.o.temp_mot))

    def _conf_app(self, sim, track_age):
        # sim ∈ [-1,1]，越大越好。将距离=(1-sim)/2，经 exp(-dist/temp)；
        # 再乘以“新鲜度” exp(-age/tau)（age=距上次外观更新的帧数）
        dist = (1.0 - np.clip(sim, -1.0, 1.0)) * 0.5
        base = np.exp(-dist / max(1e-6, self.o.temp_app))
        if track_age is not None:
            # track_age: T 向量，广播到 T×D
            age = np.asarray(track_age, dtype=np.float32).reshape(-1, 1)
            fresh = np.exp(-np.maximum(0.0, age) / max(1e-6, self.o.app_fresh_tau))
            base = base * fresh
        return base

    def build(self,
              iou_mat: np.ndarray,            # T x D
              track_boxes: np.ndarray,        # T x 4  (x,y,w,h)
              det_boxes: np.ndarray,          # D x 4
              mot_pred_boxes: np.ndarray|None,# T x 4  Motion-Mamba预测框(可为None)
              track_feats: np.ndarray|None,   # T x F  外观/Appearance-Mamba或ReID特征(均可)
              det_feats: np.ndarray|None,     # D x F
              track_app_age: np.ndarray|None, # T  上次特征更新时间距今的帧数
              frame_id: int|None = None):
        """
        返回：
          cost_mat: T x D 的代价矩阵
          debug: dict（平均权重、是否用了灰区、灰区对数等）
        """
        T, D = iou_mat.shape
        d_iou = 1.0 - np.asarray(iou_mat, dtype=np.float32)
        tl, th = self.o.tau_low, self.o.tau_high

        # 区域掩码
        high_mask = (iou_mat >= th)
        low_mask  = (iou_mat < tl)
        gray_mask = ~(high_mask | low_mask)

        cost = np.full_like(d_iou, self.o.large_cost)
        # 高区：直接用 IoU 距离
        cost[high_mask] = d_iou[high_mask]

        # 计算灰区的三项
        if np.any(gray_mask):
            # 运动距离：优先用“预测框 vs det”的 1-IoU
            if mot_pred_boxes is not None:
                # pred(Tx1x4) 与 det(1xDx4) 计算 IoU => T x D
                pred = mot_pred_boxes.reshape(T, 1, 4)
                det  = det_boxes.reshape(1, D, 4)
                iou_mot = _iou_xywh_xywh(pred, det)
                d_mot = 1.0 - iou_mot
            else:
                d_mot = np.ones((T, D), dtype=np.float32)  # 没有运动信息时给中性距离

            # 外观相似（cosine）
            sim = _cosine_sim_matrix(track_feats, det_feats)
            if sim is None:
                d_app = np.ones((T, D), dtype=np.float32)  # 无外观信息时中性
                conf_app = np.ones((T, D), dtype=np.float32)
            else:
                d_app = (1.0 - sim) * 0.5
                conf_app = self._conf_app(sim, track_app_age)

            # 置信度
            conf_iou = self._conf_iou(iou_mat)
            conf_mot = self._conf_mot(d_mot)

            # 灰区内的基准权重 × 动态置信度
            wi = self.o.beta_gray_iou * conf_iou
            wm = self.o.beta_gray_mot * conf_mot
            wa = self.o.beta_gray_app * conf_app

            wsum = wi + wm + wa + 1e-8
            wi, wm, wa = wi / wsum, wm / wsum, wa / wsum

            fused = wi * d_iou + wm * d_mot + wa * d_app
            cost[gray_mask] = fused[gray_mask]

            used_gray = True
            avg_w = dict(w_iou=float(wi[gray_mask].mean()),
                         w_mot=float(wm[gray_mask].mean()),
                         w_app=float(wa[gray_mask].mean()))
        else:
            used_gray = False
            avg_w = dict(w_iou=1.0, w_mot=0.0, w_app=0.0)

        # 低区：保持 large_cost（不可配）
        debug = dict(used_gray=used_gray,
                     gray_pairs=int(gray_mask.sum()),
                     avg_w=avg_w)

        # 可选写日志（用于后续灰区切片）
        if self.o.gray_log_path and frame_id is not None and used_gray:
            with open(self.o.gray_log_path, "a") as f:
                f.write(f"GRAY_FRAME {frame_id} pairs={debug['gray_pairs']} "
                        f"w={avg_w['w_iou']:.3f},{avg_w['w_mot']:.3f},{avg_w['w_app']:.3f}\n")

        return cost, debug
