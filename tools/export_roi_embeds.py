# tools/export_roi_embeds.py
import os, argparse, csv
from collections import defaultdict
from typing import List, Tuple, Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------- ReID Backbone (ResNet50 + BNNeck) ---------------------
class BNNeck(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, affine=True)  # 与转换后的 head.* 对齐
    def forward(self, x):
        return self.bn(x)

class ReIDBackbone(nn.Module):
    """
    与 eval_reid_market.py 一致的结构命名：self.base / self.head
    - base: torchvision resnet50，保留 avgpool，fc=Identity => 输出 [N,2048]
    - head: BNNeck，输出 [N,2048]，再做 L2 norm
    """
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        m = resnet50(weights=None)  # 不要自动加载 ImageNet权重；我们要加载你训练好的 ckpt
        m.fc = nn.Identity()
        self.base = m
        self.head = BNNeck(2048)

    def forward(self, x):
        f = self.base(x)           # [N,2048]
        f = self.head(f)           # BNNeck
        f = F.normalize(f, dim=1)  # L2
        return f                   # [N,2048]

def smart_load(model: nn.Module, ckpt_path: str):
    sd = torch.load(ckpt_path, map_location="cpu")
    # 期望是 unpack+convert 后的键：base.* / head.*
    base_sd = {k.split("base.",1)[1]: v for k,v in sd.items() if k.startswith("base.")}
    head_sd = {k.split("head.",1)[1]: v for k,v in sd.items() if k.startswith("head.")}
    miss = []
    miss += list(model.base.load_state_dict(base_sd, strict=True).missing_keys)
    miss += list(model.head.load_state_dict(head_sd, strict=True).missing_keys)
    print(f"[load] base: {len(base_sd)} params, head: {len(head_sd)} params, missing={len(miss)}")

# --------------------------- IO & Utils --------------------------------------
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def bgr_crops_to_tensor(batch_bgr: List[np.ndarray], img_h: int, img_w: int, device: torch.device) -> torch.Tensor:
    out = []
    for img in batch_bgr:
        if img is None or img.size == 0:
            img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).unsqueeze(0)  # [1,3,H,W]
        out.append(chw)
    x = torch.cat(out, dim=0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.to(device, non_blocking=True)

def list_sequences(root: str) -> List[str]:
    """root:
       - 单序列: root/img1 + root/gt/gt.txt
       - 多序列: root/<seq>/img1 + root/<seq>/gt/gt.txt
    """
    img1 = os.path.join(root, "img1")
    gt = os.path.join(root, "gt", "gt.txt")
    if os.path.isdir(img1) and os.path.isfile(gt):
        return [root]
    subs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d): continue
        if os.path.isdir(os.path.join(d, "img1")) and os.path.isfile(os.path.join(d, "gt", "gt.txt")):
            subs.append(d)
    if len(subs) == 0:
        raise FileNotFoundError(f"[export_roi_embeds] 未找到有效序列: {root}")
    return subs

def read_gt_tlwh(gt_path: str) -> Dict[int, List[Tuple[int,float,float,float,float]]]:
    tracks = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"): continue
            parts = s.replace(";", ",").replace("\t", ",").split(",")
            if len(parts) < 6: continue
            try:
                fid = int(float(parts[0])); tid = int(float(parts[1]))
                x = float(parts[2]); y = float(parts[3]); w = float(parts[4]); h = float(parts[5])
                # 可选置信度过滤
                if len(parts) >= 7:
                    conf = float(parts[6])
                    if conf <= 0: continue
                tracks[tid].append((fid, x, y, w, h))
            except Exception:
                continue
    for tid in tracks:
        tracks[tid].sort(key=lambda z: z[0])
    return tracks

def build_frame_index(img_dir: str) -> Dict[int, str]:
    files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".jpeg",".png"))]
    if len(files) == 0:
        raise FileNotFoundError(f"{img_dir} 没有图像")
    files_sorted = sorted(files)
    cand = [
        os.path.join(img_dir, "{:06d}.jpg"),
        os.path.join(img_dir, "{:06d}.png"),
        os.path.join(img_dir, "{:07d}.jpg"),
        os.path.join(img_dir, "{:07d}.png"),
    ]
    for tmpl in cand:
        if os.path.isfile(tmpl.format(1)):
            n = len(files_sorted)
            return {i+1: (tmpl.format(i+1)) for i in range(n)}
    # fallback: 按排序编号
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
    return img[y1:y2, x1:x2].copy()

# --------------------------- Export per sequence ------------------------------
@torch.inference_mode()
def export_one_sequence(seq_dir: str, out_dir: str, model: nn.Module, device: torch.device,
                        img_h: int, img_w: int, batch_size: int, min_len: int, every_k: int):
    seq_name = os.path.basename(os.path.abspath(seq_dir))
    img_dir = os.path.join(seq_dir, "img1")
    gt_path = os.path.join(seq_dir, "gt", "gt.txt")

    seq_out = os.path.join(out_dir, seq_name)
    os.makedirs(seq_out, exist_ok=True)

    frame_idx = build_frame_index(img_dir)
    tracks = read_gt_tlwh(gt_path)

    meta_rows = []
    for tid, items in tracks.items():
        # 采样 + 最小长度控制
        items = items[::max(1, every_k)]
        crops, frames = [], []
        for (fid, x, y, w, h) in items:
            p = frame_idx.get(fid, None)
            if p is None or not os.path.isfile(p): continue
            img = cv2.imread(p)
            if img is None: continue
            crop = safe_crop(img, (x,y,w,h))
            crops.append(crop); frames.append(fid)

        if len(crops) < min_len:
            continue

        feats = []
        for i in range(0, len(crops), batch_size):
            batch = crops[i:i+batch_size]
            x = bgr_crops_to_tensor(batch, img_h=img_h, img_w=img_w, device=device)
            f = model(x)                      # [B,2048], 已 L2 norm
            feats.append(f.detach().cpu().numpy().astype(np.float32))
        feats = np.concatenate(feats, axis=0)  # [T,2048]

        np.savez_compressed(
            os.path.join(seq_out, f"tid_{int(tid)}.npz"),
            feats=feats, frames=np.asarray(frames, dtype=np.int32)
        )
        meta_rows.append((seq_name, int(tid), int(len(frames))))

    # 写 meta
    with open(os.path.join(seq_out, "all_tracks.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seq","tid","len"]); w.writerows(meta_rows)
    print(f"[OK] {seq_name}: tracks={len(meta_rows)}, saved={seq_out}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_root", type=str, required=True, help="单序列或多序列根目录 (img1/ & gt/gt.txt)")
    ap.add_argument("--out_dir",  type=str, required=True, help="导出目录，内含 <seq>/tid_*.npz")
    ap.add_argument("--weights",  type=str, required=True, help="ReID eval 权重 (base./head. 命名)，例如 *.eval.pth")
    ap.add_argument("--img_h", type=int, default=256)
    ap.add_argument("--img_w", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--min_len", type=int, default=4, help="过滤过短轨迹")
    ap.add_argument("--every_k", type=int, default=1, help="抽帧步长（>=1）")
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReIDBackbone().to(device).eval()
    smart_load(model, args.weights)

    seqs = list_sequences(args.seq_root)
    os.makedirs(args.out_dir, exist_ok=True)
    for sd in seqs:
        export_one_sequence(
            sd, args.out_dir, model, device,
            img_h=args.img_h, img_w=args.img_w,
            batch_size=args.batch_size, min_len=args.min_len, every_k=args.every_k
        )
    print("[DONE] export roi embeds finished.")

if __name__ == "__main__":
    main()
