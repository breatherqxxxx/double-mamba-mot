# -*- coding: utf-8 -*-
"""
ByteTracker with Baseline / Motion / Gray-Zone Soft Fusion (drop-in)

要点：
- 两阶段关联：Stage-1 用高分检测匹配 Confirmed + Tentative（Tentative 命中才累计 hits、允许转正）
              Stage-2 用低分检测仅给 Confirmed 做补救（不触发转正）
- 模式：
    baseline：纯 IoU（参照历史框）
    motion  ：IoU 参照【预测+历史混合】 + 轻量速度一致性排序扣分 + 动态门限
    fusion  ：IoU 门控 +【灰区】自适应融合代价（IoU/Motion/App 按动态置信加权）。
              其中 IoU 也参照【预测框】以增强遮挡/快移场景的鲁棒性
- 输出：返回“当前帧更新过的 Confirmed 轨道”用于写 MOT 文本
- 统计：last_stats 对齐 run_tracker_eval.py，并新增灰区与 iou_ref 观测

接口：
    tracker = ByteTracker(..., mode="baseline"|"motion"|"fusion")
    tracks = tracker.update(bboxes_xyxy, scores, class_ids=None, det_features=None,
                            frame_shape=..., frame=..., gmc_matrix=None)
"""

import math
import logging
from typing import List, Tuple, Optional

import numpy as np

LOGGER = logging.getLogger("tracker")

# =========================================================
# 工具函数
# =========================================================
def iou_matrix(a_xyxy: np.ndarray, b_xyxy: np.ndarray) -> np.ndarray:
    """计算两组 boxes 的 IoU 矩阵，均为 xyxy 格式。"""
    if a_xyxy.size == 0 or b_xyxy.size == 0:
        H = a_xyxy.shape[0] if a_xyxy.ndim > 1 else 0
        W = b_xyxy.shape[0] if b_xyxy.ndim > 1 else 0
        return np.zeros((H, W), dtype=np.float32)

    a = a_xyxy.astype(np.float32)
    b = b_xyxy.astype(np.float32)

    a_area = (a[:, 2] - a[:, 0]).clip(min=0) * (a[:, 3] - a[:, 1]).clip(min=0)
    b_area = (b[:, 2] - b[:, 0]).clip(min=0) * (b[:, 3] - b[:, 1]).clip(min=0)

    ious = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    for i in range(a.shape[0]):
        xx1 = np.maximum(a[i, 0], b[:, 0])
        yy1 = np.maximum(a[i, 1], b[:, 1])
        xx2 = np.minimum(a[i, 2], b[:, 2])
        yy2 = np.minimum(a[i, 3], b[:, 3])

        w = (xx2 - xx1).clip(min=0)
        h = (yy2 - yy1).clip(min=0)
        inter = w * h
        union = a_area[i] + b_area - inter + 1e-6
        ious[i, :] = inter / union
    return ious


def greedy_match_by_score(scores: np.ndarray,
                          thr_mask: Optional[np.ndarray] = None
                          ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    按“分值 scores”做贪心一对一匹配（scores 越大越好）。
    可选 thr_mask（同 shape），False 的 pair 直接忽略。
    """
    if scores.size == 0:
        H = scores.shape[0] if scores.ndim > 0 else 0
        W = scores.shape[1] if scores.ndim > 1 else 0
        return [], list(range(H)), list(range(W))

    H, W = scores.shape
    used_a, used_b, matches = set(), set(), []
    flat = []
    for i in range(H):
        for j in range(W):
            if thr_mask is not None and not thr_mask[i, j]:
                continue
            flat.append((scores[i, j], i, j))
    flat.sort(key=lambda x: x[0], reverse=True)  # 大分在前

    for sc, i, j in flat:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        matches.append((i, j))

    unmatched_a = [i for i in range(H) if i not in used_a]
    unmatched_b = [j for j in range(W) if j not in used_b]
    return matches, unmatched_a, unmatched_b


def cosine_similarity_matrix(A: Optional[np.ndarray], B: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    计算 A(N,D) 与 B(M,D) 的余弦相似度矩阵（[-1,1]）。若某侧无特征，返回 None。
    """
    if A is None or B is None:
        return None
    if A.size == 0 or B.size == 0:
        return None
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-6)
    return np.clip(An @ Bn.T, -1.0, 1.0).astype(np.float32)


# =========================================================
# 灰区代价构建器（XYXY 版本，内嵌）
# =========================================================
class _GrayOptions:
    def __init__(self,
                 tau_low: float = 0.20,
                 tau_high: float = 0.50,
                 temp_mot: float = 0.50,
                 temp_app: float = 0.25,
                 beta_iou: float = 0.20,
                 beta_mot: float = 0.40,
                 beta_app: float = 0.40,
                 app_fresh_tau: float = 5.0,
                 large_cost: float = 1e6):
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        self.temp_mot = float(temp_mot)
        self.temp_app = float(temp_app)
        self.beta_iou = float(beta_iou)
        self.beta_mot = float(beta_mot)
        self.beta_app = float(beta_app)
        self.app_fresh_tau = float(app_fresh_tau)
        self.large_cost = float(large_cost)


def _iou_xyxy_single(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = w * h
    ua = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    ub = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = max(1e-6, ua + ub - inter)
    return inter / union


def _iou_xyxy_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if A.size == 0 or B.size == 0:
        return np.zeros((len(A), len(B)), dtype=np.float32)
    out = np.zeros((A.shape[0], B.shape[0]), dtype=np.float32)
    for i in range(A.shape[0]):
        for j in range(B.shape[0]):
            out[i, j] = _iou_xyxy_single(A[i], B[j])
    return out


class GrayMambaCostBuilderXYXY:
    """
    在灰区内，用 IoU/Motion/App 的“距离”按动态置信+基准权重融合为代价；高区用 1-IoU，低区=大代价。
    - IoU 距离：d_iou = 1 - iou
    - Motion 距离：d_mot = 1 - IoU(pred_bbox, det_bbox)
    - App 距离：d_app = (1 - cosine_sim) / 2  ∈ [0,1]
    动态置信：
      conf_iou = lin_map(iou, [tau_low, tau_high] -> [0,1])
      conf_mot = exp(-d_mot / temp_mot)
      conf_app = exp(-(1-sim)/2 / temp_app) * exp(-stale / app_fresh_tau)
    """
    def __init__(self, opts: _GrayOptions):
        self.o = opts

    @staticmethod
    def _lin01(x, lo, hi):
        d = max(1e-6, hi - lo)
        return np.clip((x - lo) / d, 0.0, 1.0)

    def build(self,
              iou_mat: np.ndarray,             # T x D, 这里我们传“预测框 IoU”
              trk_boxes: np.ndarray,           # T x 4, xyxy（未必使用）
              det_boxes: np.ndarray,           # D x 4, xyxy
              mot_pred_boxes: Optional[np.ndarray],   # T x 4, xyxy（允许 None）
              trk_feats: Optional[np.ndarray],        # T x F (可为 None)
              det_feats: Optional[np.ndarray],        # D x F (可为 None)
              trk_app_age: Optional[np.ndarray],      # T, stale(帧数) (可为 None)
              ) -> Tuple[np.ndarray, dict]:
        T, D = iou_mat.shape
        o = self.o

        d_iou = 1.0 - np.asarray(iou_mat, dtype=np.float32)
        high_mask = (iou_mat >= o.tau_high)
        low_mask  = (iou_mat <  o.tau_low)
        gray_mask = ~(high_mask | low_mask)

        cost = np.full((T, D), o.large_cost, dtype=np.float32)

        # 高区：直接 IoU 距离
        cost[high_mask] = d_iou[high_mask]

        used_gray = False
        avg_w = dict(w_iou=1.0, w_mot=0.0, w_app=0.0)
        gray_pairs = int(gray_mask.sum())

        if gray_pairs > 0:
            used_gray = True

            # Motion 距离（若未提供，则退化为全 1）
            if mot_pred_boxes is not None:
                iou_m = _iou_xyxy_matrix(mot_pred_boxes, det_boxes)
                d_mot = 1.0 - iou_m
            else:
                d_mot = np.ones((T, D), dtype=np.float32)

            # App 距离与置信
            sim = cosine_similarity_matrix(trk_feats, det_feats)
            if sim is None:
                d_app = np.ones((T, D), dtype=np.float32)
                conf_app = np.ones((T, D), dtype=np.float32)
            else:
                d_app = (1.0 - sim) * 0.5
                conf_app = np.exp(-d_app / max(1e-6, o.temp_app))
                if trk_app_age is not None:
                    age = trk_app_age.reshape(-1, 1).astype(np.float32)
                    fresh = np.exp(-np.maximum(0.0, age) / max(1e-6, o.app_fresh_tau))
                    conf_app = conf_app * fresh

            # 置信
            conf_iou = self._lin01(iou_mat, o.tau_low, o.tau_high)
            conf_mot = np.exp(-np.maximum(0.0, d_mot) / max(1e-6, o.temp_mot))

            # 权重（基准 × 动态置信，逐对归一化）
            wi = o.beta_iou * conf_iou
            wm = o.beta_mot * conf_mot
            wa = o.beta_app * conf_app
            wsum = wi + wm + wa + 1e-8
            wi, wm, wa = wi / wsum, wm / wsum, wa / wsum

            fused = wi * d_iou + wm * d_mot + wa * d_app
            cost[gray_mask] = fused[gray_mask]

            avg_w = dict(
                w_iou=float(wi[gray_mask].mean()),
                w_mot=float(wm[gray_mask].mean()),
                w_app=float(wa[gray_mask].mean())
            )

        debug = dict(used_gray=used_gray, gray_pairs=gray_pairs, avg_w=avg_w)
        return cost, debug


# =========================================================
# 轨道定义
# =========================================================
_TENTATIVE = 0
_CONFIRMED = 1
_DELETED = 2


class Track:
    __slots__ = ("track_id", "bbox", "state", "age", "time_since_update",
                 "hits", "feat", "stale", "last_center", "velocity")

    def __init__(self, track_id: int, bbox_xyxy: np.ndarray, feat: Optional[np.ndarray] = None):
        self.track_id = int(track_id)
        self.bbox = bbox_xyxy.astype(np.float32).copy()
        self.state = _TENTATIVE
        self.age = 0
        self.time_since_update = 0
        self.hits = 1  # 初始化即命中 1 次

        # Appearance template (EMA)
        self.feat = None
        if feat is not None:
            self.feat = feat.astype(np.float32).copy()
        self.stale = 0  # 连续未用新特征更新的帧数

        # 简单速度估计（上一 bbox 中心 → 当前）
        cx = 0.5 * (self.bbox[0] + self.bbox[2])
        cy = 0.5 * (self.bbox[1] + self.bbox[3])
        self.last_center = np.array([cx, cy], dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)

    def update(self, bbox_xyxy: np.ndarray, is_high_conf_match: bool, min_hits: int,
               new_feat: Optional[np.ndarray], ema_momentum: float):
        """用本帧匹配到的检测更新 box；高分命中才累计 hits 与转正；EMA 更新外观模板。"""
        # 速度更新（用于 Motion 一致性/预测）
        cx_new = 0.5 * (bbox_xyxy[0] + bbox_xyxy[2])
        cy_new = 0.5 * (bbox_xyxy[1] + bbox_xyxy[3])
        cur_center = np.array([cx_new, cy_new], dtype=np.float32)
        self.velocity = cur_center - self.last_center
        self.last_center = cur_center

        self.bbox = bbox_xyxy.astype(np.float32).copy()
        self.time_since_update = 0
        self.age += 1
        if is_high_conf_match:
            self.hits += 1
            if self.state == _TENTATIVE and self.hits >= min_hits:
                self.state = _CONFIRMED

        # 外观 EMA
        if new_feat is not None:
            if self.feat is None:
                self.feat = new_feat.astype(np.float32).copy()
            else:
                m = float(ema_momentum)
                self.feat = (m * self.feat + (1.0 - m) * new_feat).astype(np.float32)
            self.stale = 0
        else:
            self.stale += 1

    def mark_missed(self):
        """本帧未匹配。"""
        self.time_since_update += 1
        self.age += 1
        self.stale += 1  # 没更新视作模板陈旧度+1

    @property
    def is_confirmed(self) -> bool:
        return self.state == _CONFIRMED

    @property
    def is_tentative(self) -> bool:
        return self.state == _TENTATIVE

    @property
    def is_deleted(self) -> bool:
        return self.state == _DELETED


# =========================================================
# 主跟踪器
# =========================================================
class ByteTracker:
    def __init__(
        self,
        mode: str = "baseline",   # baseline | motion | fusion
        high_conf_thresh: float = 0.5,
        low_conf_thresh: float = 0.1,
        iou_high_thresh: float = 0.3,
        iou_low_thresh: float = 0.2,
        max_age: int = 30,
        min_hits: int = 3,

        # ReID / App-Mamba / Motion-Mamba（路径仅用于日志；真正提特征由 run 侧完成并传入 det_features）
        reid_weights: str = "",
        app_mamba_weights: str = "",
        app_window: int = 16,
        app_cos_gate: float = 0.6,
        mamba_weights: str = "",

        # 自适应融合超参（fusion 专用）
        det_conf_gate: float = 0.60,
        app_fresh_tau: float = 5.0,
        alpha_gamma: float = 1.5,
        alpha_cap: float = 0.30,
        appearance_weight: float = 0.0,  # 预留：全局起点权重（统计/后续可用）

        # EMA
        update_iou_min: float = 0.30,
        embed_update_cos_min: float = 0.50,
        ema_momentum: float = 0.90,

        # 预测框增益（motion/fusion 用预测 IoU）
        motion_predict_gain: float = 1.0,

        # 灰区代价构建器（fusion）
        gray_temp_mot: float = 0.50,
        gray_temp_app: float = 0.25,
        gray_beta_iou: float = 0.20,
        gray_beta_mot: float = 0.40,
        gray_beta_app: float = 0.40,
    ):
        self.mode = str(mode).lower()
        self.high_thr = float(high_conf_thresh)
        self.low_thr = float(low_conf_thresh)
        self.iou_high = float(iou_high_thresh)
        self.iou_low = float(iou_low_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)

        self.appearance_weight = float(appearance_weight)
        self.alpha_cap = float(alpha_cap)
        self.det_conf_gate = float(det_conf_gate)
        self.app_fresh_tau = float(app_fresh_tau)
        self.alpha_gamma = float(alpha_gamma)
        self.app_window = int(app_window)
        self.app_cos_gate = float(app_cos_gate)
        self.ema_momentum = float(ema_momentum)

        # 预测外推增益（统一只保留一个）
        self.motion_predict_gain = float(motion_predict_gain)

        # 仅用于日志
        self.reid_loaded = bool(reid_weights)
        self.app_mamba_loaded = bool(app_mamba_weights)
        self.mamba_loaded = bool(mamba_weights)
        if self.reid_loaded:
            LOGGER.info(f"[ReID] loaded: {reid_weights}")
        if self.app_mamba_loaded:
            in_dim = 2048 if "2048" in app_mamba_weights or "w12" in app_mamba_weights else 128
            LOGGER.info(f"[AppMamba] Loaded: {app_mamba_weights} | in_dim={in_dim}")
        if self.mamba_loaded:
            print(f"[MambaPredictor] Loaded motion model weights from {mamba_weights}")

        # 轨道池
        self._next_id = 1
        self.tracks: List[Track] = []

        # 帧计数
        self._frame_idx = 0

        # 灰区代价构建器（fusion 使用；阈值用 iou_low/iou_high 做灰区边界）
        self.gray_builder = None
        if self.mode == "fusion":
            gopt = _GrayOptions(
                tau_low=self.iou_low,
                tau_high=self.iou_high,
                temp_mot=float(gray_temp_mot),
                temp_app=float(gray_temp_app),
                beta_iou=float(gray_beta_iou),
                beta_mot=float(gray_beta_mot),
                beta_app=float(gray_beta_app),
                app_fresh_tau=float(self.app_fresh_tau),
                large_cost=1e6,
            )
            self.gray_builder = GrayMambaCostBuilderXYXY(gopt)

        # 最近一帧统计
        self.last_stats = {}

    # ---------- 内部工具 ----------
    def _start_track(self, bbox_xyxy: np.ndarray, feat: Optional[np.ndarray]) -> Track:
        t = Track(self._next_id, bbox_xyxy, feat=feat)
        self._next_id += 1
        self.tracks.append(t)
        return t

    def _purge_deleted(self):
        self.tracks = [t for t in self.tracks if not t.is_deleted and t.time_since_update <= self.max_age]

    def _centers(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        if boxes_xyxy.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
        return np.stack([cx, cy], axis=1).astype(np.float32)

    def _clip_box(self, box: np.ndarray, frame_shape):
        if frame_shape is None:
            return box.astype(np.float32)
        H = frame_shape[0] if len(frame_shape) >= 2 else None
        W = frame_shape[1] if len(frame_shape) >= 2 else None
        x1, y1, x2, y2 = [float(v) for v in box]
        if W is not None:
            x1 = float(np.clip(x1, 0, W - 1)); x2 = float(np.clip(x2, 0, W - 1))
        if H is not None:
            y1 = float(np.clip(y1, 0, H - 1)); y2 = float(np.clip(y2, 0, H - 1))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def _motion_pred_bbox(self, t: Track, frame_shape=None) -> np.ndarray:
        """
        恒速外推的预测框：中心平移（dt = time_since_update），尺度不变。
        可用 self.motion_predict_gain 放大/缩小预测位移。
        """
        dt = max(1, int(t.time_since_update))
        g = self.motion_predict_gain
        dx = float(t.velocity[0]) * dt * g
        dy = float(t.velocity[1]) * dt * g
        x1, y1, x2, y2 = t.bbox
        pred = np.array([x1 + dx, y1 + dy, x2 + dx, y2 + dy], dtype=np.float32)
        return self._clip_box(pred, frame_shape)

    # ---------- 动态 α 计算（保留，供统计/兼容） ----------
    def _compute_alpha_per_track(self, tracks: List[Track], s_high_mean: float) -> np.ndarray:
        if len(tracks) == 0:
            return np.zeros((0,), dtype=np.float32)
        global_alpha = self.appearance_weight if s_high_mean >= self.det_conf_gate else 0.0
        global_alpha = float(min(self.alpha_cap, max(0.0, global_alpha)))
        alphas = []
        for t in tracks:
            fresh = math.exp(-float(t.stale) / max(self.app_fresh_tau, 1e-6))
            fresh_adj = fresh ** self.alpha_gamma
            if t.feat is None:
                a = 0.0
            else:
                a = global_alpha * fresh_adj
            a = float(min(self.alpha_cap, max(0.0, a)))
            alphas.append(a)
        return np.array(alphas, dtype=np.float32)

    # ---------- 主入口 ----------
    def update(
        self,
        det_bboxes_xyxy: np.ndarray,
        det_scores: np.ndarray,
        det_cls: Optional[np.ndarray] = None,
        det_features: Optional[np.ndarray] = None,
        frame_shape: Optional[Tuple[int, int, int]] = None,
        frame: Optional[np.ndarray] = None,
        gmc_matrix: Optional[np.ndarray] = None,
    ) -> List["Track"]:
        """
        返回“本帧需要输出”的 Confirmed 轨道列表（用于写 MOT 文本）
        """
        self._frame_idx += 1

        # 统一格式
        det_bboxes_xyxy = np.asarray(det_bboxes_xyxy, dtype=np.float32)
        det_scores = np.asarray(det_scores, dtype=np.float32)
        if det_bboxes_xyxy.ndim == 1 and det_bboxes_xyxy.size == 4:
            det_bboxes_xyxy = det_bboxes_xyxy[None, :]
        if det_scores.ndim == 0:
            det_scores = np.full((len(det_bboxes_xyxy),), float(det_scores), dtype=np.float32)
        if det_features is not None:
            det_features = np.asarray(det_features, dtype=np.float32)

        n_det = len(det_bboxes_xyxy)
        if n_det != len(det_scores):
            n = min(n_det, len(det_scores))
            det_bboxes_xyxy = det_bboxes_xyxy[:n]
            det_scores = det_scores[:n]
            if det_features is not None:
                det_features = det_features[:n]
            n_det = n

        # 分高/低分检测
        high_mask = det_scores >= self.high_thr
        low_mask = (det_scores >= self.low_thr) & (~high_mask)

        b_high = det_bboxes_xyxy[high_mask]
        s_high = det_scores[high_mask]
        f_high = det_features[high_mask] if (det_features is not None) else None

        b_low = det_bboxes_xyxy[low_mask]
        s_low = det_scores[low_mask]
        f_low = det_features[low_mask] if (det_features is not None) else None

        # 每帧开始，先标记所有 track 未匹配
        for t in self.tracks:
            t.mark_missed()

        matched_high = 0
        matched_low = 0
        new_tracks = 0

        # ---- Stage-1：高分检测，先配 Confirmed，再配 Tentative ----
        confirmed_idx = [i for i, t in enumerate(self.tracks) if t.is_confirmed]
        tentative_idx = [i for i, t in enumerate(self.tracks) if t.is_tentative and t.time_since_update <= self.max_age]

        unmatched_high_idx = list(range(len(b_high)))
        unmatched_confirmed = confirmed_idx.copy()

        # 统计所需 α
        s_high_mean = float(s_high.mean()) if len(s_high) > 0 else 0.0
        _ = self._compute_alpha_per_track([self.tracks[i] for i in confirmed_idx], s_high_mean)

        # 1a) Confirmed ↔ High
        gray_used = False
        gray_pairs = 0
        gray_avg_w = dict(w_iou=1.0, w_mot=0.0, w_app=0.0)

        if confirmed_idx and len(b_high) > 0:

            if self.mode == "fusion" and self.gray_builder is not None:
                # === Fusion：预测框 IoU 进入灰区融合 ===
                pred_boxes = np.stack(
                    [self._motion_pred_bbox(self.tracks[i], frame_shape) for i in confirmed_idx], axis=0
                )  # [Nc,4]
                ious_pred = iou_matrix(pred_boxes, b_high)  # [Nc,Nh]

                # 外观特征
                trk_feats = None
                det_feats = None
                if f_high is not None and f_high.size > 0:
                    F = f_high.shape[1]
                    tmat = []
                    ok = True
                    for idx in confirmed_idx:
                        ft = self.tracks[idx].feat
                        if ft is None or ft.size == 0:
                            tmat.append(np.zeros((F,), dtype=np.float32))
                        else:
                            if ft.shape[0] != F:
                                ok = False
                                break
                            tmat.append(ft.astype(np.float32))
                    if ok:
                        trk_feats = np.stack(tmat, 0)            # [Nc,F]
                        det_feats = f_high.astype(np.float32)    # [Nh,F]

                trk_age = np.array([self.tracks[i].stale for i in confirmed_idx], dtype=np.float32)

                # 这里把 IoU 定义为“预测框 IoU”，motion 距离设 None（避免重复计分）
                cost, dbg = self.gray_builder.build(
                    iou_mat=ious_pred,
                    trk_boxes=pred_boxes,
                    det_boxes=b_high,
                    mot_pred_boxes=None,
                    trk_feats=trk_feats,
                    det_feats=det_feats,
                    trk_app_age=trk_age,
                )
                gray_used = bool(dbg["used_gray"])
                gray_pairs = int(dbg["gray_pairs"])
                gray_avg_w = dbg["avg_w"]

                LARGE = 1e6
                thr_mask = (cost < LARGE)
                scores = -cost
                matches, um_c, um_h = greedy_match_by_score(scores, thr_mask=thr_mask)

            else:
                # === Baseline/Motion：同时算历史 & 预测 IoU ===
                hist_boxes = np.stack([self.tracks[i].bbox for i in confirmed_idx], axis=0)
                pred_boxes = np.stack(
                    [self._motion_pred_bbox(self.tracks[i], frame_shape) for i in confirmed_idx], axis=0
                )

                ious_hist = iou_matrix(hist_boxes, b_high)
                ious_pred = iou_matrix(pred_boxes, b_high)

                # 速度相对尺度 → 混合系数 lam（仅 motion 有意义；baseline 设 0）
                if self.mode == "motion":
                    v_rel_list, lam_list = [], []
                    for idx in confirmed_idx:
                        t = self.tracks[idx]
                        v = float(np.linalg.norm(t.velocity))
                        x1, y1, x2, y2 = t.bbox
                        diag = max(1e-6, math.hypot(x2 - x1, y2 - y1))
                        v_rel = v / diag
                        v_rel_list.append(v_rel)
                        lam_list.append(min(1.0, max(0.0, self.motion_predict_gain * v_rel)))
                    lam_vec = np.array(lam_list, dtype=np.float32).reshape(-1, 1)  # [Nc,1]
                    v_rel_mean = float(np.mean(v_rel_list)) if len(v_rel_list) else 0.0
                    thr_dyn = np.clip(self.iou_high - 0.06 * lam_vec, self.iou_low, self.iou_high)  # [Nc,1]
                else:
                    lam_vec = np.zeros((len(confirmed_idx), 1), dtype=np.float32)
                    v_rel_mean = 0.0
                    thr_dyn = np.full((len(confirmed_idx), 1), self.iou_high, dtype=np.float32)

                # 过门：max(hist, pred) 与动态阈；排名：混合 IoU
                thr_mask = (np.maximum(ious_hist, ious_pred) >= thr_dyn)
                fused = (1.0 - lam_vec) * ious_hist + lam_vec * ious_pred  # [Nc,Nh]

                if self.mode == "motion":
                    # 方向一致性小惩罚
                    det_centers = self._centers(b_high)
                    for ridx, ti in enumerate(confirmed_idx):
                        v = self.tracks[ti].velocity
                        if np.linalg.norm(v) < 1e-3:
                            continue
                        t_center = self.tracks[ti].last_center
                        delta = det_centers - t_center  # Nh x 2
                        vn = v / (np.linalg.norm(v) + 1e-6)
                        dn = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-6)
                        dir_sim = np.clip((dn @ vn.reshape(2, 1)).reshape(-1), -1, 1)  # [-1,1]
                        penalty = 0.05 * (0.5 * (1.0 - dir_sim))  # [0,0.05]
                        fused[ridx, :] = fused[ridx, :] - penalty

                matches, um_c, um_h = greedy_match_by_score(fused, thr_mask=thr_mask)

                # 记录 motion 观测
                try:
                    self.last_stats["v_rel_mean"] = float(v_rel_mean)
                    self.last_stats["gate_dyn"] = float(thr_dyn.mean())
                    ref = "pred" if float(ious_pred.mean()) >= float(ious_hist.mean()) else "hist"
                    self.last_stats["iou_ref"] = ref
                except Exception:
                    pass

            # 应用匹配结果
            for (ci, hj) in matches:
                t = self.tracks[confirmed_idx[ci]]
                feat = f_high[hj] if (f_high is not None) else None
                t.update(b_high[hj], is_high_conf_match=True, min_hits=self.min_hits,
                         new_feat=feat, ema_momentum=self.ema_momentum)
                matched_high += 1
            unmatched_confirmed = [confirmed_idx[i] for i in um_c]
            unmatched_high_idx = um_h

            if self.mode == "fusion":
                if (self._frame_idx % 100) == 0:
                    print(f"[gray] f{self._frame_idx} used={gray_used} "
                          f"pairs={gray_pairs} "
                          f"w={gray_avg_w['w_iou']:.2f}/{gray_avg_w['w_mot']:.2f}/{gray_avg_w['w_app']:.2f}")

        # 1b) Tentative ↔ 剩余 High（Tentative 阶段保持保守：用历史框 IoU）
        if tentative_idx and len(unmatched_high_idx) > 0:
            rem_high = b_high[unmatched_high_idx]
            rem_feat = f_high[unmatched_high_idx] if (f_high is not None) else None
            ious = iou_matrix(np.stack([self.tracks[i].bbox for i in tentative_idx], axis=0), rem_high)
            thr_mask = (ious >= self.iou_high)

            fused = ious.copy()
            matches, um_t, um_h2 = greedy_match_by_score(fused, thr_mask=thr_mask)

            for (ti, hj) in matches:
                t = self.tracks[tentative_idx[ti]]
                feat = rem_feat[hj] if (rem_feat is not None) else None
                t.update(rem_high[hj], is_high_conf_match=True, min_hits=self.min_hits,
                         new_feat=feat, ema_momentum=self.ema_momentum)
                matched_high += 1

            # 仍未被匹配的 high → 新轨（可带初始外观模板）
            still_high = [unmatched_high_idx[j] for j in um_h2]
            for hj in still_high:
                init_feat = f_high[hj] if (f_high is not None) else None
                self._start_track(b_high[hj], feat=init_feat)
                new_tracks += 1
        else:
            # 没有 Tentative，或没有剩余 High：所有 unmatched_high_idx → 新轨
            for hj in unmatched_high_idx:
                init_feat = f_high[hj] if (f_high is not None) else None
                self._start_track(b_high[hj], feat=init_feat)
                new_tracks += 1

        # ---- Stage-2：低分检测，只给“仍未匹配的 Confirmed”做补救（不触发 hits 累计，不更新外观模板）----
        if unmatched_confirmed and len(b_low) > 0:
            if self.mode in ("motion", "fusion"):
                conf_boxes2 = np.stack(
                    [self._motion_pred_bbox(self.tracks[i], frame_shape) for i in unmatched_confirmed], axis=0
                )
            else:
                conf_boxes2 = np.stack([self.tracks[i].bbox for i in unmatched_confirmed], axis=0)

            ious = iou_matrix(conf_boxes2, b_low)
            thr_mask = (ious >= self.iou_low)
            fused = ious.copy()
            matches, um_c2, um_l = greedy_match_by_score(fused, thr_mask=thr_mask)
            for (ci, lj) in matches:
                t = self.tracks[unmatched_confirmed[ci]]
                # 低分命中不累计 hits，不更新模板
                t.update(b_low[lj], is_high_conf_match=False, min_hits=self.min_hits,
                         new_feat=None, ema_momentum=self.ema_momentum)
                matched_low += 1
            # 未命中就保持 missed，后面根据 max_age 清理

        # ---- 清理/输出 ----
        out_tracks: List[Track] = []
        alive_tracks: List[Track] = []
        for t in self.tracks:
            if t.time_since_update > self.max_age:
                t.state = _DELETED
                continue
            alive_tracks.append(t)
            if t.time_since_update == 0 and t.is_confirmed:
                out_tracks.append(t)
        self.tracks = alive_tracks

        # ---- 统计（对齐 run 打印/写 JSONL 的字段）----
        have_any_feat = (det_features is not None) or any((t.feat is not None) for t in self.tracks)
        use_app = 1.0 if (self.mode == "fusion" and have_any_feat) else 0.0

        n_conf = sum(1 for t in self.tracks if t.is_confirmed)
        app_pairs = int(n_conf) * int(len(b_high)) if use_app > 0 else 0
        app_pruned = 0
        app_pruned_rate = float(app_pruned) / float(app_pairs + 1e-6) if app_pairs > 0 else 0.0

        if n_conf > 0:
            mean_stale = float(np.mean([t.stale for t in self.tracks if t.is_confirmed]))
        else:
            mean_stale = 0.0
        fresh = math.exp(-mean_stale / max(self.app_fresh_tau, 1e-6)) if use_app > 0 else 0.0

        alpha_logged = float(np.mean(self._compute_alpha_per_track(
            [t for t in self.tracks if t.is_confirmed],
            float(s_high.mean()) if len(s_high) > 0 else 0.0
        ))) if self.mode == "fusion" else 0.0

        # ⬇⬇⬇ 新增：把上面 motion 分支里算过的 v_rel_mean / thr_dyn 保留下来
        v_rel_mean_logged = locals().get("v_rel_mean", None)
        thr_dyn_obj = locals().get("thr_dyn", None)
        gate_dyn_logged = float(thr_dyn_obj.mean()) if thr_dyn_obj is not None else None

        self.last_stats = {
            "alpha": float(alpha_logged),
            "use_app": float(use_app),
            "hard_reject": float(app_pruned_rate),
            "fresh": float(fresh),
            "app_pairs": int(app_pairs),
            "app_pruned": int(app_pruned),
            "app_pruned_rate": float(app_pruned_rate),
            "n_det_high": int(len(b_high)),
            "n_det_low": int(len(b_low)),
            "matched_high": int(matched_high),
            "matched_low": int(matched_low),
            "new_tracks": int(new_tracks),
            "confirmed_out": int(len(out_tracks)),
            "n_active": int(sum(1 for t in self.tracks if t.is_confirmed)),
            # 灰区观测
            "gray_used": bool(self.mode == "fusion" and gray_used),
            "gray_pairs": int(gray_pairs if self.mode == "fusion" else 0),
            "w_iou": float(gray_avg_w["w_iou"] if self.mode == "fusion" else 1.0),
            "w_mot": float(gray_avg_w["w_mot"] if self.mode == "fusion" else 0.0),
            "w_app": float(gray_avg_w["w_app"] if self.mode == "fusion" else 0.0),
            # IoU 参照（hist / pred）
            "iou_ref": "pred" if (self.mode in ("motion", "fusion")) else "hist",
            # ⬇⬇⬇ 新增的两项
            "v_rel_mean": (float(v_rel_mean_logged) if v_rel_mean_logged is not None else None),
            "gate_dyn": (float(gate_dyn_logged) if gate_dyn_logged is not None else None),
        }

        return out_tracks