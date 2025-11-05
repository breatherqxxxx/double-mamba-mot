# utils/visuals.py
import cv2
import numpy as np
from typing import Any, Tuple
import torch

def _to_xyxy(track: Any) -> Tuple[bool, Tuple[float, float, float, float], int, int]:
    """
    尝试从各种常见结构里抽取 bbox 和 id/cls。
    返回: (ok, (x1,y1,x2,y2), track_id, class_id)
    """
    track_id = -1
    class_id = -1
    box = None

    # dict 场景
    if isinstance(track, dict):
        # id / cls
        for k in ("track_id", "id", "trackId"):
            if k in track:
                track_id = int(track[k])
                break
        for k in ("class_id", "cls", "classId"):
            if k in track:
                class_id = int(track[k])
                break
        # bbox
        for k in ("bbox", "xyxy", "tlbr", "box", "rect"):
            if k in track:
                box = track[k]
                break
        if box is None and "tlwh" in track:
            tlwh = np.array(track["tlwh"]).astype(float).reshape(-1)
            if tlwh.size >= 4:
                x, y, w, h = tlwh[:4]
                box = [x, y, x + w, y + h]

    # 对象属性场景
    elif hasattr(track, "__dict__") or hasattr(track, "__slots__"):
        # id / cls
        for k in ("track_id", "id", "trackId"):
            if hasattr(track, k):
                try:
                    track_id = int(getattr(track, k))
                    break
                except Exception:
                    pass
        for k in ("class_id", "cls", "classId"):
            if hasattr(track, k):
                try:
                    class_id = int(getattr(track, k))
                    break
                except Exception:
                    pass
        # bbox
        for k in ("xyxy", "tlbr", "bbox", "box", "rect"):
            if hasattr(track, k):
                box = getattr(track, k)
                break
        if box is None and hasattr(track, "tlwh"):
            tlwh = np.array(getattr(track, "tlwh")).astype(float).reshape(-1)
            if tlwh.size >= 4:
                x, y, w, h = tlwh[:4]
                box = [x, y, x + w, y + h]

    # 纯序列/ndarray 场景
    else:
        try:
            arr = np.array(track, dtype=float).reshape(-1)
            if arr.size >= 4:
                box = arr[:4]
        except Exception:
            pass

    if box is None:
        return False, (0, 0, 0, 0), track_id, class_id

    arr = np.array(box, dtype=float).reshape(-1)
    if arr.size < 4:
        return False, (0, 0, 0, 0), track_id, class_id

    x1, y1, x2, y2 = arr[:4]
    # 过滤 NaN/Inf
    vals = np.array([x1, y1, x2, y2], dtype=float)
    if not np.isfinite(vals).all():
        return False, (0, 0, 0, 0), track_id, class_id

    return True, (float(x1), float(y1), float(x2), float(y2)), track_id, class_id


def _to_xyxy_box(track_obj):
    """
    尝试从一个 track 对象里拿到 [x1,y1,x2,y2]（float）列表。
    会自动处理各种字段类型：bbox / predicted_bbox / tlwh 等。
    返回 None 表示拿不到合法框。
    """
    box = None

    # 最优先用 bbox
    if hasattr(track_obj, "bbox"):
        box = getattr(track_obj, "bbox")
    # 其次用 predicted_bbox
    elif hasattr(track_obj, "predicted_bbox"):
        box = getattr(track_obj, "predicted_bbox")
    # 再不行就看 tlwh
    elif hasattr(track_obj, "tlwh"):
        tlwh = getattr(track_obj, "tlwh")
        # tlwh 可能是 tensor / numpy / list
        if isinstance(tlwh, torch.Tensor):
            tlwh = tlwh.detach().cpu().flatten().tolist()
        else:
            tlwh = np.array(tlwh, dtype=float).reshape(-1).tolist()
        if len(tlwh) >= 4:
            x, y, w, h = tlwh[:4]
            box = [x, y, x + w, y + h]

    # 如果 box 还是 None，直接放弃
    if box is None:
        return None

    # 把 box 统一成简单的 Python float list 长度4
    if isinstance(box, torch.Tensor):
        # 可能是 GPU Tensor，要先 .cpu()
        box = box.detach().cpu().flatten().tolist()
    else:
        box = np.array(box, dtype=float).reshape(-1).tolist()

    if len(box) < 4:
        return None

    x1, y1, x2, y2 = box[:4]

    # 检查一下是不是有效
    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def draw_tracks(frame, tracks):
    """
    最终可视化函数：
    - 画出边界框 (绿色)
    - 写上 ID 文本
    兼容你的 tracker.track.Track 这种自定义类
    """
    out = frame.copy()

    if tracks is None:
        return out

    for t in tracks:
        # 1. 取 ID
        if hasattr(t, "track_id"):
            tid = getattr(t, "track_id")
        elif hasattr(t, "id"):
            tid = getattr(t, "id")
        else:
            tid = -1

        try:
            tid = int(tid)
        except Exception:
            tid = -1

        # 2. 取 bbox (xyxy)
        box_xyxy = _to_xyxy_box(t)
        if box_xyxy is None:
            continue

        x1, y1, x2, y2 = box_xyxy
        # 转成 Python int，防止 cv2 报类型错
        x1 = int(round(float(x1)))
        y1 = int(round(float(y1)))
        x2 = int(round(float(x2)))
        y2 = int(round(float(y2)))

        # 3. 画框 + 文本
        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"ID {tid}"
        cv2.putText(
            out,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

    return out