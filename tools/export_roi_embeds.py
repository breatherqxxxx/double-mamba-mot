# tools/export_roi_embeds.py
import os
import sys
import argparse
import csv
from collections import defaultdict
from typing import List, Tuple, Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ====== 模型：ResNet18 → 512D，ImageNet 归一化 ======
class AppearanceEncoder(nn.Module):
    def __init__(self, out_dim: int = 512):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        in_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()  # 输出 512D
        self.backbone = backbone
        self.proj = nn.Identity() if out_dim == in_dim else nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N,3,H,W], 已经是 float32、ImageNetNormalize
        feat = self.backbone(x)     # [N,512]
        emb = self.proj(feat)       # [N,512]（或 out_dim）
        emb = F.normalize(emb, dim=1)
        return emb

# ====== 工具函数 ======
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def bgr_crop_to_tensor(batch_bgr: List[np.ndarray], img_size: int, device: torch.device) -> torch.Tensor:
    """OpenCV BGR 裁剪 → RGB → contiguous float32 → [N,3,H,W] → Normalize"""
    out = []
    for img in batch_bgr:
        if img is None or img.size == 0:
            img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        # BGR->RGB，并强制“正步长+连续内存+float32”
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0  # [H,W,3], positive stride
        chw = torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0)    # [1,3,H,W]
        out.append(chw)
    x = torch.cat(out, dim=0)           # [N,3,H,W]
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.to(device)

def list_sequences(root: str) -> List[str]:
    """支持两种形态：
    1) root 下有 img1/ 和 gt/gt.txt → 视为单序列；
    2) root 下有多个子目录，每个子目录各自包含 img1/ 和 gt/gt.txt。
    """
    img1 = os.path.join(root, "img1")
    gt = os.path.join(root, "gt", "gt.txt")
    if os.path.isdir(img1) and os.path.isfile(gt):
        return [root]
    subs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if os.path.isdir(os.path.join(d, "img1")) and os.path.isfile(os.path.join(d, "gt", "gt.txt")):
            subs.append(d)
    if len(subs) == 0:
        raise FileNotFoundError(f"[export_roi_embeds] 找不到序列：{root} 既不是单序列，也没有子序列")
    return subs

def read_gt_tlwh(gt_path: str) -> Dict[int, List[Tuple[int,float,float,float,float]]]:
    """读取 gt.txt（MOT1.1/15/16/17通用前6列），返回 {tid: [(frame,x,y,w,h), ...]}，按帧排序。
       若存在第7列 'conf/vis' 则只取 >0 的行。
    """
    tracks = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(";", ",").replace("\t", ",").split(",")
            if len(parts) < 6:
                continue
            try:
                frame = int(float(parts[0]))
                tid   = int(float(parts[1]))
                x     = float(parts[2]); y = float(parts[3])
                w     = float(parts[4]); h = float(parts[5])
                if len(parts) >= 7:
                    conf = float(parts[6])
                    if conf <= 0:
                        continue
                tracks[tid].append((frame, x, y, w, h))
            except Exception:
                continue
    for tid in tracks:
        tracks[tid].sort(key=lambda z: z[0])
    return tracks

def build_frame_index(img_dir: str) -> Dict[int, str]:
    """将 frame_id → 图像路径。优先按 MOT 命名 000001.jpg 推断，否则按排序从 1 递增匹配。"""
    files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".jpeg",".png"))]
    if len(files) == 0:
        raise FileNotFoundError(f"[export_roi_embeds] {img_dir} 没有图像")
    files_sorted = sorted(files)
    # 尝试 6 位 / 7 位命名
    cand_6 = os.path.join(img_dir, "{:06d}.jpg")
    cand_6p= os.path.join(img_dir, "{:06d}.png")
    if os.path.isfile(cand_6.format(1)) or os.path.isfile(cand_6p.format(1)):
        idx = {}
        n = len(files_sorted)
        for i in range(1, n+1):
            p1 = cand_6.format(i); p2 = cand_6p.format(i)
            idx[i] = p1 if os.path.isfile(p1) else p2
        return idx
    cand_7 = os.path.join(img_dir, "{:07d}.jpg")
    cand_7p= os.path.join(img_dir, "{:07d}.png")
    if os.path.isfile(cand_7.format(1)) or os.path.isfile(cand_7p.format(1)):
        idx = {}
        n = len(files_sorted)
        for i in range(1, n+1):
            p1 = cand_7.format(i); p2 = cand_7p.format(i)
            idx[i] = p1 if os.path.isfile(p1) else p2
        return idx
    # 兜底：按排序从 1 开始编号
    return {i+1: os.path.join(img_dir, files_sorted[i]) for i in range(len(files_sorted))}

def safe_crop(img: np.ndarray, tlwh: Tuple[float,float,float,float]) -> np.ndarray:
    H, W = img.shape[:2]
    x, y, w, h = tlwh
    x1 = max(0, min(int(np.floor(x)), W-1))
    y1 = max(0, min(int(np.floor(y)), H-1))
    x2 = max(0, min(int(np.ceil(x + w)), W-1))
    y2 = max(0, min(int(np.ceil(y + h)), H-1))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((10,10,3), dtype=np.uint8)
    crop = img[y1:y2, x1:x2].copy()   # <- 关键：copy() 保证正步长
    return crop

# ====== 主流程 ======
def export_one_sequence(seq_dir: str, out_dir: str, img_size: int, batch_size: int, device: torch.device):
    seq_name = os.path.basename(os.path.abspath(seq_dir))
    img_dir = os.path.join(seq_dir, "img1")
    gt_path = os.path.join(seq_dir, "gt", "gt.txt")

    os.makedirs(out_dir, exist_ok=True)
    seq_out_dir = os.path.join(out_dir, seq_name)
    os.makedirs(seq_out_dir, exist_ok=True)

    # 模型
    encoder = AppearanceEncoder(out_dim=512).to(device).eval()

    # 数据
    frame_idx = build_frame_index(img_dir)
    tracks = read_gt_tlwh(gt_path)

    # 统计
    meta_rows = []  # 写 all_tracks.csv：seq,tid,count

    # 为了加速，按每条轨迹逐帧导出，但编码时用 batch
    for tid, items in tracks.items():
        crops, frames = [], []
        for (fid, x, y, w, h) in items:
            img_path = frame_idx.get(fid, None)
            if img_path is None or not os.path.isfile(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            crop = safe_crop(img, (x,y,w,h))
            crops.append(crop)
            frames.append(fid)

        if len(crops) == 0:
            continue

        # 批量编码
        embeds = []
        with torch.no_grad():
            for i in range(0, len(crops), batch_size):
                batch = crops[i:i+batch_size]
                x = bgr_crop_to_tensor(batch, img_size=img_size, device=device)  # [B,3,H,W]
                e = encoder(x).detach().cpu().numpy()  # [B,512]
                embeds.append(e)
        embeds = np.concatenate(embeds, axis=0).astype(np.float32)

        # 保存 per-track
        out_npz = os.path.join(seq_out_dir, f"tid_{tid}.npz")
        np.savez_compressed(out_npz, embeds=embeds, frames=np.array(frames, dtype=np.int32))
        meta_rows.append((seq_name, int(tid), int(len(frames))))

    # 写个总览 CSV
    meta_csv = os.path.join(seq_out_dir, "all_tracks.csv")
    with open(meta_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq","tid","len"])
        w.writerows(meta_rows)

    print(f"[OK] {seq_name}: tracks={len(meta_rows)}, saved to {seq_out_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_root", type=str, required=True, help="单序列目录或包含多序列的根目录")
    ap.add_argument("--out_dir", type=str, required=True, help="输出目录，内含 <seq_name>/tid_xxx.npz")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = list_sequences(args.seq_root)
    total_tracks = 0
    for sd in seqs:
        export_one_sequence(sd, args.out_dir, args.img_size, args.batch_size, device)
    print("[DONE] export roi embeds finished.")

if __name__ == "__main__":
    main()
