# src/tracker/byte_tracker.py
import os
import logging
from collections import deque, defaultdict
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .track import Track  # 你项目里的 Track 类


# =========================
# ... (iou_xyxy, iou_matrix, l2_normalize_np, cosine_sim_matrix, crop_bgr_to_tensor 不变) ...
# =========================
def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = max(0.0, (float(a[2]) - float(a[0]))) * max(0.0, (float(a[3]) - float(a[1]))) + \
         max(0.0, (float(b[2]) - float(b[0]))) * max(0.0, (float(b[3]) - float(b[1]))) - inter
    return inter / ua if ua > 0 else 0.0

def iou_matrix(tracks: List[Track], det_boxes_xyxy: np.ndarray) -> np.ndarray:
    T = len(tracks)
    D = int(det_boxes_xyxy.shape[0]) if det_boxes_xyxy is not None else 0
    if T == 0 or D == 0:
        return np.zeros((T, D), dtype=np.float32)
    M = np.zeros((T, D), dtype=np.float32)
    for i, t in enumerate(tracks):
        tb = getattr(t, "predicted_bbox", None);
        if tb is None: tb = t.bbox
        tb = np.asarray(tb, dtype=np.float32)
        for j, db in enumerate(det_boxes_xyxy):
            M[i, j] = iou_xyxy(tb, db)
    return M

def l2_normalize_np(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v) + eps); return (v / n).astype(np.float32)

def cosine_sim_matrix(track_embs: List[Optional[np.ndarray]],
                      det_embs: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if det_embs is None or len(det_embs) == 0 or len(track_embs) == 0: return None
    te = [];
    for e in track_embs: te.append(None if e is None else l2_normalize_np(e))
    de = det_embs.astype(np.float32)
    de = de / (np.linalg.norm(de, axis=1, keepdims=True) + 1e-12)
    sims = np.zeros((len(track_embs), det_embs.shape[0]), dtype=np.float32)
    for i, e in enumerate(te):
        if e is None: continue
        sims[i] = (e[None, :] @ de.T).squeeze(0)
    return sims

def crop_bgr_to_tensor(batch_bgr: List[np.ndarray], img_size: int) -> torch.Tensor:
    out = []
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    for img in batch_bgr:
        if img is None or getattr(img, "size", 0) == 0:
            zeros = np.zeros((img_size, img_size, 3), dtype=np.float32)
            ten = torch.from_numpy(zeros).permute(2, 0, 1); ten = (ten - mean) / std
            out.append(ten); continue
        resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].copy(); rgb = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        ten = torch.from_numpy(rgb).permute(2, 0, 1); ten = (ten - mean) / std
        out.append(ten)
    return torch.stack(out, dim=0)

# =========================
# 外观编码（帧级 CNN）
# =========================
class AppearanceEncoder(nn.Module):
    def __init__(self, out_dim: int = 128): # 保持 128
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        in_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(in_dim, out_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x); emb = self.proj(feat); emb = F.normalize(emb, dim=1)
        return emb

# =========================
# App-Mamba（轨迹级时序外观）
# =========================
class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        try:
            from mamba_ssm.modules.mamba2 import Mamba2
        except ImportError:
            raise ImportError("mamba_ssm not installed. Please run 'pip install mamba-ssm causal-conv1d>=1.2.0'")
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.mamba(self.norm(x)); return x + y

class AppMambaEncoder(nn.Module):
    # <<< [修改5] 关键修改：in_dim 从 512 改为 128
    def __init__(self, in_dim: int = 128, hidden: int = 384, proj: int = 128, depth: int = 2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([MambaBlock(hidden) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=torch.float32)
        x = self.inp(x).contiguous() # [B,T,hidden]
        for blk in self.blocks:
            x = blk(x).contiguous()
        x = x.mean(dim=1); z = self.head(x); z = F.normalize(z, dim=1)
        return z

# =========================
# ByteTracker
# =========================
class ByteTracker:
    def __init__(
        self,
        high_conf_thresh: float = 0.6, low_conf_thresh: float = 0.1,
        iou_high_thresh: float = 0.3, iou_low_thresh: float = 0.2,
        max_age: int = 30,
        appearance_weight: float = 0.4, min_hits: int = 3,
        app_img_size: int = 128, app_cos_gate: float = 0.45,
        det_conf_gate: float = 0.50, update_iou_min: float = 0.30,
        embed_update_cos_min: float = 0.25, ema_momentum: float = 0.9,
        proto_k: int = 1,
        mamba_weights: Optional[str] = None, 
        app_mamba_weights: Optional[str] = None,
        app_window: int = 16,
        app_mamba_cpu: bool = False, # <<< [修改6] 这个参数收到了，但我们会忽略它
        **kwargs,
    ):
        self.logger = logging.getLogger("tracker")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
             self.logger.warning("CUDA not available, running on CPU. AppMamba may be very slow or fail.")

        self.high_conf_thresh = float(high_conf_thresh)
        self.low_conf_thresh  = float(low_conf_thresh)
        self.iou_high_thresh  = float(iou_high_thresh)
        self.iou_low_thresh   = float(iou_low_thresh)
        self.max_age = int(max_age)
        self.tracks: List[Track] = []
        self.frame_id = 0

        self.appearance_weight = float(np.clip(appearance_weight, 0.0, 1.0))
        self.min_hits = int(min_hits)
        self.app_img_size = int(app_img_size)
        self.app_cos_gate = float(app_cos_gate)
        self.det_conf_gate = float(det_conf_gate)
        self.update_iou_min = float(update_iou_min)
        self.embed_update_cos_min = float(embed_update_cos_min)
        self.ema_momentum = float(ema_momentum)
        self.proto_k = int(proto_k)

        self.app_encoder = AppearanceEncoder(out_dim=128).to(self.device).eval()
        self.track_embeds: Dict[int, np.ndarray] = {}

        # App-Mamba
        self.use_app_mamba = False
        self.app_window = int(app_window)
        # <<< [修改7] 移除 app_mamba_cpu 标志的使
        # self.app_mamba_cpu = bool(app_mamba_cpu) 
        if app_mamba_cpu:
            self.logger.warning("Ignoring '--app_mamba_cpu'. Your mamba_ssm build is broken on CPU (requires CUDA). Forcing GPU.")
            
        self.app_hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.app_window))
        self.app_mamba: Optional[AppMambaEncoder] = None

        if app_mamba_weights is not None and str(app_mamba_weights).strip() != "":
            self._init_app_mamba(app_mamba_weights)

        # <<< [修改8] 正确保存 mamba_weights 路径
        self.mamba_weights = mamba_weights 
        self.last_stats: Dict[str, int] = {}

    # -------------------------
    # App-Mamba 初始化 & 编码
    # -------------------------
    def _init_app_mamba(self, ckpt_path: str):
        # <<< [修改9] 强制使用 self.device (GPU)，忽略 app_mamba_cpu
        dev = self.device 
        model = AppMambaEncoder(in_dim=128, hidden=384, proj=128, depth=2).to(dev)
        if os.path.isfile(ckpt_path):
            try:
                sd = torch.load(ckpt_path, map_location=dev)
                missing, unexpected = model.load_state_dict(sd, strict=False)
                if len(missing) > 0 or len(unexpected) > 0:
                    self.logger.warning(f"[AppMamba] load_state_dict(strict=False). missing={len(missing)}, unexpected={len(unexpected)}")
                self.logger.info(f"[AppMamba] Loaded weights: {ckpt_path}")
                self.app_mamba = model.eval()
                self.use_app_mamba = True
                self.logger.info(f"[AppMamba] init ok. device={self.device}")
            except Exception as e:
                self.logger.error(f"[AppMamba] Failed to load weights from {ckpt_path}. Error: {e}. "
                                  f"Did you retrain with in_dim=128?")
                self.app_mamba = None; self.use_app_mamba = False
        else:
            self.logger.warning(f"[WARN] AppMamba weights not found: {ckpt_path}. Disabled.")
            self.app_mamba = None; self.use_app_mamba = False

    @torch.no_grad()
    def _encode_seq(self, frames_128: List[np.ndarray]) -> Optional[np.ndarray]:
        if not self.use_app_mamba or self.app_mamba is None or len(frames_128) == 0:
            return None

        np_seq = np.stack(frames_128, axis=0).astype(np.float32)  # [T, 128]
        
        # <<< [修改10] 强制使用 self.device (GPU)
        dev = self.device 
        x = torch.from_numpy(np_seq).unsqueeze(0).to(dev, dtype=torch.float32, non_blocking=True)  # [1, T, 128]

        try:
            # 在 GPU 上运行
            use_amp = (dev != "cpu")
            with torch.cuda.amp.autocast(enabled=use_amp):
                z = self.app_mamba(x)  # [1, 128]
            z = F.normalize(z, dim=1).detach().cpu().numpy()[0].astype(np.float32)
            return z

        except RuntimeError as e:
            # <<< [修改11] 这个 except 块现在专门用于捕获你提到的 Triton Stride 错误
            msg = str(e).lower()
            trigger = ("stride" in msg or "multiple of 8" in msg or "layout" in msg)
            
            if trigger:
                # 确认是 Stride 错误，执行降级
                self.logger.warning("[AppMamba] Fused-kernel layout/stride issue -> used temporal-pooling fallback for this window.")
                z128 = np_seq.mean(axis=0) # 时序均值
                z128 = z128 / (np.linalg.norm(z128) + 1e-12)
                return z128.astype(np.float32)
            else:
                # 其它未料到的错误，例如 OOM，继续抛出
                self.logger.error(f"[AppMamba] Unhandled RuntimeError: {e}")
                raise e


    # -------------------------
    # ... ( _crop_and_embed 不变 ) ...
    # -------------------------
    @torch.no_grad()
    def _crop_and_embed(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> Optional[np.ndarray]:
        if frame_bgr is None or boxes_xyxy is None or len(boxes_xyxy) == 0: return None
        H, W = frame_bgr.shape[:2]; crops = []
        for (x1, y1, x2, y2) in boxes_xyxy.astype(int):
            x1 = max(0, min(x1, W - 1)); x2 = max(0, min(x2, W - 1))
            y1 = max(0, min(y1, H - 1)); y2 = max(0, min(y2, H - 1))
            if x2 <= x1 or y2 <= y1:
                crops.append(np.zeros((self.app_img_size, self.app_img_size, 3), dtype=np.uint8))
                continue
            crop = frame_bgr[y1:y2, x1:x2].copy(); crops.append(crop)
        batch = crop_bgr_to_tensor(crops, self.app_img_size).to(self.device)
        emb = self.app_encoder(batch).detach().cpu().numpy(); return emb

    # -------------------------
    # 代价构造 & 关联
    # -------------------------
    def _associate(
        self,
        tracks: List[Track],
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        frame_bgr: Optional[np.ndarray],
        iou_thresh: float,
    ) -> Tuple[List[int], List[int], List[int], List[int], Optional[np.ndarray]]:
        if len(tracks) == 0 or det_boxes.shape[0] == 0:
            return [], [], list(range(len(tracks))), list(range(det_boxes.shape[0])), None

        IoU = iou_matrix(tracks, det_boxes)  # [T,D]
        det_emb = self._crop_and_embed(frame_bgr, det_boxes)  # [D,128] or None

        trk_emb_list: List[Optional[np.ndarray]] = []
        if self.use_app_mamba:
            for t in tracks:
                hist_128 = list(self.app_hist.get(t.track_id, []))
                if len(hist_128) >= 4:
                    # <<< [修改12] 移除 512-D hack，直接使用 128D
                    sel128 = np.stack(hist_128, 0) # [L, 128]
                    sel128 = sel128[-self.app_window:] if sel128.shape[0] >= self.app_window else sel128
                    z = self._encode_seq([v for v in sel128])  # 128D
                    trk_emb_list.append(z if z is not None else self.track_embeds.get(t.track_id, None))
                else:
                    trk_emb_list.append(self.track_embeds.get(t.track_id, None))
        else:
            for t in tracks:
                trk_emb_list.append(self.track_embeds.get(t.track_id, None))

        # ... (代价矩阵融合逻辑不变) ...
        cost = 1.0 - IoU  # [T,D]
        if det_emb is not None:
            has_trk = np.array([e is not None for e in trk_emb_list], dtype=bool)
            if has_trk.any():
                CosSim = cosine_sim_matrix(trk_emb_list, det_emb)  # [T,D] or None
                if CosSim is not None:
                    cos_dist = 1.0 - CosSim
                    use_app = (det_scores[None, :] >= self.det_conf_gate).astype(np.float32)  # [1,D]
                    fused = cost.copy(); rows = np.where(has_trk)[0]
                    fused[rows] = (1.0 - self.appearance_weight) * cost[rows] + \
                                  self.appearance_weight * (cos_dist[rows] * use_app + (1.0 - use_app) * 0.0)
                    hard_mask = (cos_dist[rows] > self.app_cos_gate).astype(np.float32)
                    fused[rows] = fused[rows] + hard_mask * 1e6
                    cost = fused

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_tracks, matched_dets = [], []
        for r, c in zip(row_ind, col_ind):
            if IoU[r, c] >= iou_thresh and cost[r, c] < 1e5:
                matched_tracks.append(r); matched_dets.append(c)

        unmatched_tracks = sorted(list(set(range(len(tracks))) - set(matched_tracks)))
        unmatched_dets = sorted(list(set(range(det_boxes.shape[0])) - set(matched_dets)))

        return matched_tracks, matched_dets, unmatched_tracks, unmatched_dets, det_emb

    # -------------------------
    # ... ( _update_track_embed 不变 ) ...
    # -------------------------
    def _update_track_embed(self, t: Track, det_embed_128: Optional[np.ndarray], iou_val: float):
        if det_embed_128 is None: return
        prev = self.track_embeds.get(t.track_id, None)
        if prev is None:
            self.track_embeds[t.track_id] = det_embed_128.astype(np.float32)
            return
        cos_sim = float(np.dot(l2_normalize_np(prev), l2_normalize_np(det_embed_128)))
        cos_dist = 1.0 - cos_sim
        if iou_val >= self.update_iou_min and cos_dist <= self.embed_update_cos_min:
            m = self.ema_momentum; new = m * prev + (1.0 - m) * det_embed_128
            self.track_embeds[t.track_id] = l2_normalize_np(new)

    # -------------------------
    # 创建 / 生命周期
    # -------------------------
    def _create_track(self, bbox, score, class_id, frame_w: int, frame_h: int, det_embed_128: Optional[np.ndarray]):
        # <<< [修改13] 将 self.mamba_weights 传递给 Track 构造函数
        t = Track(
            bbox, score, class_id, frame_w, frame_h,
            mamba_weight_path=self.mamba_weights 
        )
        if det_embed_128 is not None:
            self.track_embeds[t.track_id] = det_embed_128.astype(np.float32)
            self.app_hist[t.track_id].append(det_embed_128.astype(np.float32))
        else:
            self.track_embeds.setdefault(t.track_id, None)
        self.tracks.append(t)

    # -------------------------
    # 主更新（带统计）
    # -------------------------
    def update(
        self,
        bboxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Optional[Tuple[int, int, int]] = None,
        frame: Optional[np.ndarray] = None,
    ) -> List[Track]:
        self.frame_id += 1
        self.last_stats = {}
        H = W = None
        if frame_shape is not None: H, W = int(frame_shape[0]), int(frame_shape[1])
        elif frame is not None: H, W = frame.shape[:2]

        # 预测
        for t in self.tracks:
            t.predict() # 内部会自动调用 KF 或 Mamba

        if bboxes is None or len(bboxes) == 0:
            for t in self.tracks: t.state = 'Lost'
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            confirmed = [t for t in self.tracks if t.state == 'Confirmed' and t.time_since_update == 0]
            self.last_stats = { "frame_id": self.frame_id, "n_tracks_before": 0, "n_active": 0, "n_det_high": 0, "n_det_low": 0, "matched_high": 0, "matched_low": 0, "new_tracks": 0, "confirmed_out": len(confirmed) }
            return confirmed

        bboxes = np.asarray(bboxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        class_ids = np.asarray(class_ids, dtype=np.int32)
        mask_high = scores >= self.high_conf_thresh
        mask_low = (scores < self.high_conf_thresh) & (scores >= self.low_conf_thresh)
        dets_high = {"bboxes": bboxes[mask_high], "scores": scores[mask_high], "class_ids": class_ids[mask_high]}
        dets_low  = {"bboxes": bboxes[mask_low],  "scores": scores[mask_low],  "class_ids": class_ids[mask_low]}
        active_tracks = [t for t in self.tracks if t.state != 'Lost']

        # 阶段1：高置信
        m_trk_idx, m_det_idx, un_trk_idx, un_det_idx, det_emb_high = \
            self._associate(active_tracks, dets_high["bboxes"], dets_high["scores"], frame, self.iou_high_thresh)

        for ti, di in zip(m_trk_idx, m_det_idx):
            t = active_tracks[ti]
            db = dets_high["bboxes"][di]; ds = dets_high["scores"][di]; dc = dets_high["class_ids"][di]
            iou_val = iou_xyxy(getattr(t, "predicted_bbox", t.bbox), db)
            t.update(db, ds, dc)
            if det_emb_high is not None:
                emb128 = det_emb_high[di]
                self._update_track_embed(t, emb128, iou_val)
                self.app_hist[t.track_id].append(emb128.astype(np.float32))

        # 阶段2：低置信
        remaining_tracks = [active_tracks[i] for i in un_trk_idx]
        m2_trk_idx, m2_det_idx, un2_trk_idx, _un2_det_idx, det_emb_low = \
            self._associate(remaining_tracks, dets_low["bboxes"], dets_low["scores"], frame, self.iou_low_thresh)

        # BUG 修复：原始代码 m2_det_idx 迭代器变量名 rdi 写错了，应该是 rdi
        for rti, rdi in zip(m2_trk_idx, m2_det_idx): # <-- 修正：使用 m2_det_idx
            t = remaining_tracks[rti]
            db = dets_low["bboxes"][rdi]; ds = dets_low["scores"][rdi]; dc = dets_low["class_ids"][rdi]
            iou_val = iou_xyxy(getattr(t, "predicted_bbox", t.bbox), db)
            t.update(db, ds, dc)
            if det_emb_low is not None:
                emb128 = det_emb_low[rdi]
                self._update_track_embed(t, emb128, iou_val)
                self.app_hist[t.track_id].append(emb128.astype(np.float32))

        # 标记 Lost
        still_unmatched_tracks = [remaining_tracks[i] for i in un2_trk_idx]
        for t in still_unmatched_tracks:
            t.state = 'Lost'

        # 新建轨迹
        new_cnt = 0
        if H is not None and W is not None:
            for di in un_det_idx:
                db = dets_high["bboxes"][di]; ds = dets_high["scores"][di]; dc = dets_high["class_ids"][di]
                emb128 = det_emb_high[di] if det_emb_high is not None else None
                self._create_track(db, ds, dc, frame_w=W, frame_h=H, det_embed_128=emb128)
                new_cnt += 1

        # 生命周期
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # Tentative -> Confirmed
        for t in self.tracks:
            if getattr(t, "state", None) == "Tentative" and getattr(t, "hits", 0) >= self.min_hits:
                t.state = "Confirmed"

        confirmed = [t for t in self.tracks if t.state == 'Confirmed' and t.time_since_update == 0]

        # 统计
        self.last_stats = { "frame_id": self.frame_id, "n_tracks_before": len(active_tracks), "n_active": len(active_tracks), "n_det_high": int(dets_high["bboxes"].shape[0]), "n_det_low": int(dets_low["bboxes"].shape[0]), "matched_high": len(m_trk_idx), "matched_low": len(m2_trk_idx), "new_tracks": new_cnt, "confirmed_out": len(confirmed) }
        return confirmed