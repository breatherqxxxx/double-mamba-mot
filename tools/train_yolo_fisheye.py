# tools/train_yolo_fisheye.py
import os
import argparse
from pathlib import Path

# 让 Ultralytics 安静点
os.environ.setdefault("ULTRALYTICS_DISABLE_UPDATE", "1")

# ---- 双补丁：1) 跳过 AMP 自检；2) 修复 imread ----
import cv2
try:
    # 1) 跳过 AMP 自检（避免下载 yolo11n.pt 并做自测）
    from ultralytics.utils import checks as _yolo_checks
    def _no_amp(*args, **kwargs):
        return False
    _yolo_checks.check_amp = _no_amp
except Exception:
    pass

try:
    # 2) 把 ultralytics 的 imread 改成 cv2.imread 路径读取
    from ultralytics.utils import patches as _yolo_patches
    def _cv2_imread_local(p, flags=cv2.IMREAD_COLOR):
        # 统一转字符串路径，直接用 cv2.imread
        img = cv2.imread(str(p), flags)
        if img is None:
            # 兜底：如果某些奇怪路径失败，再尝试手工 bytes->np->imdecode
            try:
                import numpy as np
                with open(p, "rb") as f:
                    data = f.read()
                img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
            except Exception:
                pass
        return img
    _yolo_patches.imread = _cv2_imread_local
except Exception:
    pass
# ---- 补丁结束 ----

from ultralytics import YOLO
import argparse

def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/fisheye.yaml")
    parser.add_argument("--weights", type=str, default="models/yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--devices", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--name", type=str, default="yolov8m_fisheye_mgpu")
    # 正确的 AMP 开关：--amp / --no-amp
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    # 可选：如果你担心 RAM，不想把图片缓存到内存，把 cache 从 "ram" 改成 "disk"/False
    parser.add_argument("--cache", type=str, default="ram", choices=["ram","disk","False","false"])
    return parser

if __name__ == "__main__":
    args = make_parser().parse_args()
    print(f"[Cfg] amp={args.amp}, devices={args.devices}, batch={args.batch}, imgsz={args.imgsz}, cache={args.cache}")

    data_yaml = Path(args.data); assert data_yaml.exists(), f"data yaml not found: {data_yaml}"
    assert Path(args.weights).exists(), f"weights not found: {args.weights}"

    model = YOLO(args.weights)

    # cache 参数规范化
    cache_arg = False if str(args.cache).lower()=="false" else args.cache

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.devices,           # 多卡 DDP
        workers=args.workers,
        project="runs_fisheye",
        name=args.name,
        exist_ok=True,
        deterministic=True,
        amp=args.amp,                  # 强制按你的选择
        # 训练策略（与你之前一致）
        cos_lr=True,
        patience=50,
        lr0=0.003, lrf=0.12, weight_decay=0.0005,
        mosaic=0.7, mixup=0.1,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.75, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.5,
        close_mosaic=15,
        simplify=True,
        cache=cache_arg,               # ← 这里可选改成 "disk"/False
        val=True,
    )
