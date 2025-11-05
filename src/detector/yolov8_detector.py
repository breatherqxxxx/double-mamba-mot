# src/detector/yolov8_detector.py
import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def _safe_imread_local(path, flags=cv2.IMREAD_COLOR):
    """
    我们自己的安全读图逻辑，接管 Ultralytics 默认的 imread：
    - 已是 ndarray：直接返回
    - 否则按本地路径用 cv2.imread
    """
    if isinstance(path, np.ndarray):
        return path
    img = cv2.imread(str(path), flags)
    return img


def _patch_ultralytics_imread():
    """
    同时 patch 两个入口：
      - ultralytics.utils.patches.imread
      - ultralytics.data.loaders.imread
    """
    try:
        import ultralytics.utils.patches as yolo_patches
        yolo_patches.imread = _safe_imread_local
    except Exception as e:
        print("[WARN] patch ultralytics.utils.patches.imread failed:", e)

    try:
        import ultralytics.data.loaders as yolo_loaders
        yolo_loaders.imread = _safe_imread_local
    except Exception as e:
        print("[WARN] patch ultralytics.data.loaders.imread failed:", e)


class YOLOv8Detector:
    """
    YOLOv8 封装（本地权重，不联网）：
    - detect_imgfile(): 输入图片路径 → 返回 bboxes/scores/class_ids
    - 运行前动态 patch Ultralytics 的 imread，避免 cv2.imdecode 崩溃
    """

    def __init__(self, model_path="models/yolov8m.pt", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = YOLO(model_path)
        self.model.to(self.device)

    def detect_imgfile(
        self,
        img_path,
        conf_threshold=0.5,
        classes_to_detect=None,
        nms_iou=0.50,
        max_det=300,
    ):
        """
        对单帧图像做检测，返回：
          bboxes_xyxy: (N,4) float32 [x1,y1,x2,y2]
          scores     : (N,)  float32
          class_ids  : (N,)  int32
        """
        abs_path = os.path.abspath(img_path)
        _patch_ultralytics_imread()

        results_list = self.model.predict(
            source=abs_path,
            conf=conf_threshold,
            classes=classes_to_detect,
            iou=nms_iou,       # 新增：NMS IoU
            max_det=max_det,   # 新增：每帧最多检测数
            verbose=False,
            stream=False,       # 单帧
        )

        if len(results_list) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )

        r0 = results_list[0]
        if r0.boxes is None or r0.boxes.xyxy is None:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )

        bboxes_xyxy = r0.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        scores      = r0.boxes.conf.detach().cpu().numpy().astype(np.float32)
        class_ids   = r0.boxes.cls.detach().cpu().numpy().astype(np.int32)
        return bboxes_xyxy, scores, class_ids
