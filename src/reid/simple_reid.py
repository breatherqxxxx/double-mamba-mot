# src/reid/simple_reid.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

try:
    from torchvision.models import resnet18, ResNet18_Weights
    _HAS_TORCHVISION = True
except Exception:
    _HAS_TORCHVISION = False


class SimpleReID(nn.Module):
    """
    一个“便携式”的外观特征提取器，默认用 torchvision 的 resnet18 (ImageNet 预训练)。
    - 输入：BGR 图像和一组 xyxy 框
    - 输出：每个框一个 L2-normalized 512D 向量（np.float32）
    """

    def __init__(self, device="cuda", input_size=224):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_size = int(input_size)

        if not _HAS_TORCHVISION:
            raise ImportError("torchvision 不可用，无法加载 resnet18。请先安装 torchvision。")

        # 加载 ImageNet 预训练 resnet18，截去分类层
        weights = ResNet18_Weights.IMAGENET1K_V1
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone.to(self.device).eval()

        # ImageNet 标准化
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.register_buffer("mean", torch.from_numpy(mean)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.from_numpy(std)[None, :, None, None], persistent=False)

    @torch.no_grad()
    def forward(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """
        frame_bgr: HxWx3 uint8 (BGR)
        boxes_xyxy: Nx4 float/ints [x1,y1,x2,y2]，坐标会被裁剪到图像范围
        return: Nx512 float32 (L2-normalized)
        """
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return np.zeros((0, 512), dtype=np.float32)

        H, W = frame_bgr.shape[:2]
        boxes = boxes_xyxy.astype(np.int32).copy()
        boxes[:, 0] = np.clip(boxes[:, 0], 0, W - 1)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, H - 1)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, W - 1)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, H - 1)

        crops = []
        for (x1, y1, x2, y2) in boxes:
            if x2 <= x1 or y2 <= y1:
                # 空框给一个零向量
                crop = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            else:
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    crop = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
                crop = cv2.resize(crop, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            # BGR -> RGB, 0-1
            crop = crop[:, :, ::-1].astype(np.float32) / 255.0
            crops.append(crop)

        tensor = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.device)  # B,C,H,W
        tensor = (tensor - self.mean) / self.std
        feats = self.backbone(tensor)  # (N, 512)
        feats = F.normalize(feats, p=2, dim=1)
        return feats.detach().cpu().numpy().astype(np.float32)


def cosine_distance_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    A: NxD, B: MxD -> NxM 的 (1 - cos_sim) 距离矩阵
    若任一为空，返回空矩阵
    """
    if A.size == 0 or B.size == 0:
        return np.zeros((A.shape[0], B.shape[0]), dtype=np.float32)
    # 防 NaN
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    cos = A_norm @ B_norm.T  # NxM
    return (1.0 - cos).astype(np.float32)
