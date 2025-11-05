# utils/debug_checks.py
import numpy as np
import cv2
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, Optional

@dataclass
class DetStats:
    n: int
    fmt: str
    dtype_boxes: str
    dtype_scores: str
    dtype_cls: str
    xy_valid_ratio: float
    nan_inf_count: int
    neg_size_count: int
    out_of_frame_ratio: float
    mean_wh: Tuple[float, float]
    note: str = ""

def _is_xyxy(boxes: np.ndarray) -> bool:
    # 粗判：右下角大于左上角，且大多数为真
    b = boxes.astype(float)
    if b.ndim != 2 or b.shape[1] != 4:
        return False
    ok = np.sum((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]))
    return ok >= max(1, 0.8 * len(b))

def _is_tlwh(boxes: np.ndarray) -> bool:
    b = boxes.astype(float)
    if b.ndim != 2 or b.shape[1] != 4:
        return False
    ok = np.sum((b[:, 2] >= 0) & (b[:, 3] >= 0))
    # tlwh 常见为 w,h 非负，但不保证 x2>x1 这种关系
    return ok >= max(1, 0.95 * len(b))

def xyxy_to_tlwh(boxes_xyxy: np.ndarray) -> np.ndarray:
    # 用 np.array 而不是 asarray；且不传 copy=（兼容老版本 NumPy）
    b = np.array(boxes_xyxy, dtype=np.float32)
    tlwh = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
    return tlwh.astype(np.float32)

def tlwh_to_xyxy(boxes_tlwh: np.ndarray) -> np.ndarray:
    b = np.array(boxes_tlwh, dtype=np.float32)
    xyxy = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])
    return xyxy.astype(np.float32)


def validate_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    frame_shape: Tuple[int, int, int],
    expected_format: str = "xyxy",
    clip_to_frame: bool = False
) -> Tuple[DetStats, np.ndarray]:
    H, W = frame_shape[:2]

    boxes = np.array(boxes)
    scores = np.array(scores)
    class_ids = np.array(class_ids)

    # 形状检查（允许 0×4）
    assert boxes.ndim == 2 and boxes.shape[1] == 4, f"boxes shape invalid: {boxes.shape}"
    assert scores.ndim == 1 and len(scores) == len(boxes), "scores length mismatch"
    assert class_ids.ndim == 1 and len(class_ids) == len(boxes), "class_ids length mismatch"

    # --- 新增：空检测帧直接返回，按 expected_format 原样返回空框 ---
    if len(boxes) == 0:
        stats = DetStats(
            n=0, fmt=expected_format,
            dtype_boxes=str(boxes.dtype),
            dtype_scores=str(scores.dtype),
            dtype_cls=str(class_ids.dtype),
            xy_valid_ratio=1.0,
            nan_inf_count=0,
            neg_size_count=0,
            out_of_frame_ratio=0.0,
            mean_wh=(0.0, 0.0),
            note="empty detections"
        )
        return stats, boxes.astype(np.float32)

    # NaN/Inf
    nan_inf = (np.isnan(boxes).any() or np.isinf(boxes).any() or
               np.isnan(scores).any() or np.isinf(scores).any())
    nan_inf_cnt = int(nan_inf)

    # 自动识别格式
    cur_fmt = "unknown"
    if _is_xyxy(boxes):
        cur_fmt = "xyxy"
    elif _is_tlwh(boxes):
        cur_fmt = "tlwh"
    if cur_fmt == "unknown":
        raise ValueError("Cannot infer boxes format: values look neither xyxy nor tlwh.")

    # 转换到 expected_format
    if expected_format == "xyxy" and cur_fmt == "tlwh":
        out_boxes = tlwh_to_xyxy(boxes)
    elif expected_format == "tlwh" and cur_fmt == "xyxy":
        out_boxes = xyxy_to_tlwh(boxes)
    else:
        out_boxes = boxes.astype(np.float32)

    # 几何合法性、越界与裁剪（保持你原来的逻辑即可）
    if expected_format == "xyxy":
        b = out_boxes
        neg_size_count = int(np.sum((b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])))
        xy_valid_ratio = float(np.mean((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])))
        wh = np.column_stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
        bx = b
    else:
        b = out_boxes
        neg_size_count = int(np.sum((b[:, 2] < 0) | (b[:, 3] < 0)))
        xy_valid_ratio = float(np.mean((b[:, 2] >= 0) & (b[:, 3] >= 0)))
        wh = np.column_stack([b[:, 2], b[:, 3]])
        bx = tlwh_to_xyxy(out_boxes)

    out_of = float(np.mean(
        (bx[:, 0] < -0.5) | (bx[:, 1] < -0.5) | (bx[:, 2] > W + 0.5) | (bx[:, 3] > H + 0.5)
    ))

    if clip_to_frame and len(bx):
        bx[:, 0] = np.clip(bx[:, 0], 0, W - 1)
        bx[:, 1] = np.clip(bx[:, 1], 0, H - 1)
        bx[:, 2] = np.clip(bx[:, 2], 0, W - 1)
        bx[:, 3] = np.clip(bx[:, 3], 0, H - 1)
        out_boxes = bx if expected_format == "xyxy" else xyxy_to_tlwh(bx)

    stats = DetStats(
        n=len(out_boxes),
        fmt=expected_format,
        dtype_boxes=str(boxes.dtype),
        dtype_scores=str(scores.dtype),
        dtype_cls=str(class_ids.dtype),
        xy_valid_ratio=xy_valid_ratio,
        nan_inf_count=nan_inf_cnt,
        neg_size_count=neg_size_count,
        out_of_frame_ratio=out_of,
        mean_wh=(float(np.mean(wh[:, 0])), float(np.mean(wh[:, 1]))),
        note=""
    )
    return stats, out_boxes.astype(np.float32)

def assert_tracker_input(
    boxes_expected_fmt: str,
    tracker_expected_fmt: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    frame_shape: Tuple[int, int, int]
) -> np.ndarray:
    """
    确保传给 tracker 的格式、类型、数值都正确，如果格式不一致则自动转换。
    返回符合 tracker 预期格式的 boxes (float32)。
    """
    stats, norm_boxes = validate_detections(
        boxes, scores, class_ids, frame_shape, expected_format=boxes_expected_fmt
    )
    # 输出一些关键告警
    if stats.nan_inf_count:
        print("[Warn] NaN/Inf detected in detections.")
    if stats.neg_size_count:
        print(f"[Warn] {stats.neg_size_count} boxes with negative size.")
    if stats.out_of_frame_ratio > 0.2:
        print(f"[Warn] {stats.out_of_frame_ratio:.1%} boxes lie outside frame.")
    if stats.xy_valid_ratio < 0.8:
        print(f"[Warn] Only {stats.xy_valid_ratio:.1%} boxes have valid geometry for {boxes_expected_fmt}.")

    # 按 tracker 预期转换
    if boxes_expected_fmt == tracker_expected_fmt:
        out = norm_boxes
    elif tracker_expected_fmt == "tlwh":
        out = xyxy_to_tlwh(norm_boxes)
    elif tracker_expected_fmt == "xyxy":
        out = tlwh_to_xyxy(norm_boxes)
    else:
        raise ValueError(f"Unknown tracker_expected_fmt: {tracker_expected_fmt}")

    assert out.dtype == np.float32

    if out.dtype != np.float32:
        out = out.astype(np.float32)
    return out


def id_switch_rate(track_id_history: Dict[int, int]) -> float:
    """
    统计从上一帧到这一帧，已有目标是否更换了 ID 的比例（粗略指标）。
    track_id_history: {det_index: last_seen_track_id}
    返回 [0,1]，越低越稳定。
    """
    if not track_id_history:
        return 0.0
    changes = sum(1 for _, v in track_id_history.items() if v == -1)
    return changes / max(1, len(track_id_history))

# ---------- 合成序列压测：判断“工程/技术错误” or “算法本身不带 ReID” ----------
def synthetic_mot_test(tracker_update_fn, noise=0.0, drop_prob=0.0, T=60):
    """
    生成两条线性运动的目标，做 T 帧；可加噪声/漏检，检查 ID 是否稳定。
    tracker_update_fn: 一个函数，签名为
        (tlwh: [N,4], scores: [N], cls: [N]) -> tracks(list/dicts/objs)
      它应当调用你的 ByteTracker.update(...) 并返回当前帧的轨迹。
    返回: (ok, msg)
    ok=True 表示工程链路没问题（能稳定维持 ID）；False 表示存在工程/参数问题。
    """
    rng = np.random.default_rng(0)
    # 两个人起点与速度
    xy = np.array([[100, 100], [300, 120]], dtype=float)
    v  = np.array([[  2,   1], [ -2,   1]], dtype=float)
    wh = np.array([[60, 160], [58, 155]], dtype=float)

    last_ids = None
    id_switches = 0
    total_tracked = 0

    for t in range(T):
        centers = xy + v * t
        tlwh = np.column_stack([centers[:,0] - wh[:,0]/2,
                                centers[:,1] - wh[:,1]/2,
                                wh[:,0], wh[:,1]]).astype(np.float32)
        # 漏检
        keep = rng.random(2) > drop_prob
        tlwh = tlwh[keep]
        if tlwh.size == 0:
            # 空帧
            tracks = tracker_update_fn(np.zeros((0,4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32))
            last_ids = None
            continue
        # 噪声
        tlwh[:, :2] += rng.normal(0, noise, size=tlwh[:, :2].shape)

        scores = np.full((len(tlwh),), 0.9, dtype=np.float32)
        cls    = np.zeros((len(tlwh),), dtype=np.int32)

        tracks = tracker_update_fn(tlwh, scores, cls)

        # 取回 track ids 与最近的匹配数
        ids = []
        for trk in tracks or []:
            if isinstance(trk, dict):
                tid = trk.get("track_id", trk.get("id", -1))
            elif hasattr(trk, "track_id"):
                tid = getattr(trk, "track_id")
            elif hasattr(trk, "id"):
                tid = getattr(trk, "id")
            else:
                tid = -1
            ids.append(int(tid))
        ids = np.array(ids, dtype=int)

        if last_ids is not None and len(ids) and len(last_ids):
            # 简单对齐：比较集合交集是否保留
            inter = len(set(ids).intersection(set(last_ids)))
            total = max(1, min(len(ids), len(last_ids)))
            if inter < total:  # 有 ID 变更
                id_switches += (total - inter)
            total_tracked += total

        last_ids = ids.copy()

    if total_tracked == 0:
        return False, "Tracker 未能输出任何轨迹（可能输入格式/阈值/初始化错误）"
    rate = id_switches / total_tracked
    if rate > 0.3:
        return False, f"ID 切换率偏高({rate:.2f})，更像工程/参数问题（坐标制/阈值/时间关联失败）"
    return True, f"合成测试通过，ID 切换率={rate:.2f}（算法链路基本正常，无明显工程错误）"
