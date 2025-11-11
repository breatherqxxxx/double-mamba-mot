# tools/export_market1501_npz.py
import os, argparse, glob, re, math
from collections import defaultdict
from typing import Dict, List
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==== 与线上一致的 128D 编码器（ResNet18+Linear→128，L2） ====
class AppearanceEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        m = resnet18(weights=ResNet18_Weights.DEFAULT)
        in_dim = m.fc.in_features
        m.fc = nn.Identity()
        self.backbone = m
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        emb = self.proj(feat)
        emb = F.normalize(emb, dim=1)
        return emb

IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)

def load_batch(img_paths: List[str], img_size: int, device: torch.device) -> torch.Tensor:
    xs = []
    for p in img_paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).unsqueeze(0) # [1,3,H,W]
        xs.append(x)
    x = torch.cat(xs, dim=0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.to(device)

_pid_re = re.compile(r'^([-\d]{1,4})_c\d+s\d+_.+\.(jpg|png|jpeg|bmp)$', re.IGNORECASE)

def list_market_split(root: str, split: str) -> Dict[str, List[str]]:
    """
    返回: {pid_str: [image_path,...]}
    split ∈ {"train","val"}:
      - train -> bounding_box_train
      - val   -> bounding_box_test  （也可用 query 做验证，先用 test 简单起见）
    跳过 pid == -1 (junk)
    """
    if split == "train":
        img_dir = os.path.join(root, "bounding_box_train")
    elif split == "val":
        img_dir = os.path.join(root, "bounding_box_test")
    else:
        raise ValueError("split must be train or val")

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Not found: {img_dir}")

    by_id: Dict[str, List[str]] = defaultdict(list)
    for p in glob.glob(os.path.join(img_dir, "*.*")):
        name = os.path.basename(p)
        m = _pid_re.match(name)
        if not m: 
            continue
        pid = int(m.group(1))
        if pid < 0:
            continue
        by_id[f"{pid:04d}"].append(p)
    # 简单过滤：至少 4 张图的 ID，更利于采样 window
    by_id = {k:v for k,v in by_id.items() if len(v) >= 4}
    if len(by_id) == 0:
        raise RuntimeError(f"No valid IDs parsed under {img_dir}")
    return by_id

@torch.no_grad()
def export_id_npz(by_id: Dict[str, List[str]], out_dir: str, img_size: int, batch_size: int, device: torch.device):
    os.makedirs(out_dir, exist_ok=True)
    enc = AppearanceEncoder(128).to(device).eval()

    for pid, paths in sorted(by_id.items()):
        feats = []
        # 分批推理
        for i in range(0, len(paths), batch_size):
            sub = paths[i:i+batch_size]
            x = load_batch(sub, img_size, device)
            z = enc(x).detach().cpu().numpy()  # [B,128], L2 normalized
            feats.append(z)
        feats = np.concatenate(feats, axis=0).astype(np.float32)
        # 保存为每个 identity 一个 .npz
        np.savez_compressed(os.path.join(out_dir, f"{pid}.npz"), feats=feats)
    print(f"[DONE] saved {len(by_id)} identities to {out_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market_root", type=str, required=True, help="Market-1501 root dir")
    ap.add_argument("--split", type=str, default="train", choices=["train","val"])
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=512)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_id = list_market_split(args.market_root, args.split)
    export_id_npz(by_id, args.out_dir, args.img_size, args.batch_size, device)

if __name__ == "__main__":
    main()
