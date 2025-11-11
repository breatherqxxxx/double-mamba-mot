# tools/train_reid_backbone.py
import os, re, argparse
from collections import defaultdict
import math, random
from typing import Dict, List, Tuple, Iterator

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

# =========================================
#  RandomIdentitySampler (内置 P×K 采样器)
# =========================================
class RandomIdentitySampler(Sampler[int]):
    """
    每个 batch 采样 P 个身份，每个身份 K 张图，使 P*K = batch_size。
    若身份样本不足 K 张，允许有放回采样。
    """
    def __init__(self, pid2idxs: Dict[int, List[int]], batch_size: int, num_instances: int):
        self.pid2idxs = {pid: list(lst) for pid, lst in pid2idxs.items()}
        self.batch_size = int(batch_size)
        self.K = int(num_instances)
        assert self.batch_size % self.K == 0, "batch_size 必须能被 K 整除"
        self.P = self.batch_size // self.K
        self.pids = list(self.pid2idxs.keys())

        # 预计算 epoch 长度：尽量覆盖所有样本
        # 简单策略：每个 pid 至少参与一次；估算组数
        n_identities = len(self.pids)
        self.num_batches = max(1, math.floor((n_identities * self.K) / self.batch_size))

    def __len__(self) -> int:
        return self.num_batches * self.batch_size

    def __iter__(self) -> Iterator[int]:
        indices: List[int] = []
        pids = self.pids[:]
        random.shuffle(pids)

        # 若身份数太少，循环使用
        needed_batches = self.num_batches
        pid_ptr = 0

        for _ in range(needed_batches):
            # 选 P 个身份
            chosen_pids = []
            for _ in range(self.P):
                if pid_ptr >= len(pids):
                    random.shuffle(pids)
                    pid_ptr = 0
                chosen_pids.append(pids[pid_ptr])
                pid_ptr += 1

            # 为每个身份选 K 张图（不足则放回采样）
            for pid in chosen_pids:
                pool = self.pid2idxs[pid]
                if len(pool) >= self.K:
                    chosen = random.sample(pool, self.K)
                else:
                    chosen = [random.choice(pool) for _ in range(self.K)]
                indices.extend(chosen)

        # 打乱组内顺序更鲁棒
        # （保持批粒度的 P×K 构成即可，顺序对 DataLoader 无影响）
        return iter(indices[: self.__len__()])

# ========================
#  数据集（Market-1501）
# ========================
PID_RE = re.compile(r"^(-?\d+)_c\d+s\d+_.+\.(jpg|jpeg|png)$", re.IGNORECASE)

class MarketImageDataset(Dataset):
    """
    读取 Market-1501 某个 split 目录（bounding_box_train / bounding_box_test）
    过滤 pid <= 0（-1/0 → junk），构造 pid -> 连续 label（train 内部自洽即可）。
    """
    def __init__(self, root: str):
        self.root = root
        self.items: List[Tuple[str, int]] = []
        for f in os.listdir(root):
            m = PID_RE.match(f)
            if not m:
                continue
            pid = int(m.group(1))
            if pid <= 0:  # -1, 0 为 junk / distractor
                continue
            self.items.append((os.path.join(root, f), pid))

        # 连续化标签（仅在本 split 内部使用）
        pids = sorted(set(pid for _, pid in self.items))
        self.pid2label: Dict[int, int] = {pid: i for i, pid in enumerate(pids)}

        # 构造 pid->样本索引，供 RandomIdentitySampler 使用
        self.pid2idxs: Dict[int, List[int]] = defaultdict(list)
        for i, (_, pid) in enumerate(self.items):
            self.pid2idxs[self.pid2label[pid]].append(i)

        # 标准 ReID 增强
        self.tf = transforms.Compose([
            transforms.Resize((256, 128), interpolation=InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, pid = self.items[i]
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            img_bgr = np.zeros((256, 128, 3), dtype=np.uint8)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)          # ✅ 交给 torchvision.transforms
        img = self.tf(pil)
        label = self.pid2label[pid]
        return img, label

# ===============
#  模型与头部
# ===============
class BNNeckHead(nn.Module):
    def __init__(self, in_dim=2048, feat_dim=128):
        super().__init__()
        self.bnneck = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, feat_dim, bias=False)
        nn.init.kaiming_normal_(self.fc.weight, nonlinearity='linear')

    def forward(self, x):
        x = self.bnneck(x)
        feat = F.normalize(self.fc(x), dim=1)   # [B,128] L2
        return feat

class CosFace(nn.Module):
    """
    简化 CosFace（Additive Margin Softmax）。训练态：labels!=None 时加 margin；
    验证/推理：labels=None，不加 margin，输出 scale*cosθ。
    """
    def __init__(self, feat_dim, num_classes, s=30.0, m=0.35):
        super().__init__()
        self.s = float(s); self.m = float(m)
        self.W = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_normal_(self.W)

    def forward(self, x, labels=None):
        x = F.normalize(x, dim=1)
        W = F.normalize(self.W, dim=1)
        logits = x @ W.t()  # cosθ
        if labels is not None:
            onehot = torch.zeros_like(logits)
            onehot.scatter_(1, labels.view(-1, 1), 1.0)
            logits = logits - onehot * self.m
        return self.s * logits

# ==========================
#  Triplet（修复 AMP 溢出）
# ==========================
def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3):
    """
    Batch-hard Triplet with cosine distance.
    emb: [B,128] (L2 normalized), labels: [B]
    """
    # 先算余弦相似，并 clamp 防止数值漂移
    sim = (emb @ emb.t()).clamp(-1.0, 1.0)
    dist = 1.0 - sim  # 越小越相似

    same = labels[:, None].eq(labels[None, :])  # [B,B]

    # 根据 dtype 选择可表示的哨兵值（FP16 用 ±1e4）
    if dist.dtype == torch.float16:
        BIG = dist.new_tensor(1e4)
        SMALL = dist.new_tensor(-1e4)
    else:
        BIG = dist.new_tensor(1e9)
        SMALL = dist.new_tensor(-1e9)

    # hardest positive: 同类里距离最大
    dist_pos = dist.clone().masked_fill(~same, SMALL)
    hardest_pos = dist_pos.max(dim=1)[0]

    # hardest negative: 异类里距离最小
    dist_neg = dist.clone().masked_fill(same, BIG)
    hardest_neg = dist_neg.min(dim=1)[0]

    loss = F.relu(hardest_pos - hardest_neg + margin).mean()
    return loss

# ==========================
#  验证：批内 Rank-1 检索
# ==========================
@torch.no_grad()
def eval_inbatch_rank1(backbone: nn.Module, head: nn.Module, loader: DataLoader, device: str) -> float:
    """
    在每个 batch 内做最近邻检索（排除自身），统计 Rank-1 正确率并在所有 batch 上平均。
    这是一个轻量/自洽的 Proxy 指标，不依赖分类器在 val 上的类空间一致性。
    """
    backbone.eval(); head.eval()
    correct = 0; total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        feats = head(backbone(imgs))        # [B,128] L2
        sim = (feats @ feats.t()).clamp(-1, 1)
        B = feats.size(0)
        sim.fill_diagonal_(-1e9)            # 排除自身
        nn_idx = sim.argmax(dim=1)          # 最近邻索引
        pred_same = labels.eq(labels[nn_idx])
        correct += pred_same.sum().item()
        total   += B
    return correct / max(1, total)

# ===============
#  训练脚本
# ===============
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--val_dir",   required=True)
    ap.add_argument("--out", default="models/reid_backbone_market.pth")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch",  type=int, default=128)
    ap.add_argument("--p",      type=int, default=32)
    ap.add_argument("--k",      type=int, default=4)
    ap.add_argument("--lr",     type=float, default=3e-4)
    ap.add_argument("--wd",     type=float, default=1e-4)
    ap.add_argument("--ce_w",   type=float, default=1.0)
    ap.add_argument("--tri_w",  type=float, default=1.0)
    ap.add_argument("--cos_s",  type=float, default=30.0)
    ap.add_argument("--cos_m",  type=float, default=0.35)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--save_best", action="store_true", help="仅在指标提升时保存（默认提升时保存）")
    return ap.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据集
    train_set = MarketImageDataset(args.train_dir)
    val_set   = MarketImageDataset(args.val_dir)
    print(f"[DATA] train IDs={len(train_set.pid2label)}, val IDs={len(val_set.pid2label)}")

    # 采样器 & DataLoader
    assert args.batch % args.k == 0, "batch 必须是 K 的整数倍（P×K）"
    sampler = RandomIdentitySampler(train_set.pid2idxs, batch_size=args.batch, num_instances=args.k)
    train_loader = DataLoader(
        train_set, batch_size=args.batch, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_set, batch_size=256, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # 模型
    base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_dim = base.fc.in_features
    base.fc = nn.Identity()
    head = BNNeckHead(in_dim=in_dim, feat_dim=128)
    clf  = CosFace(feat_dim=128, num_classes=len(train_set.pid2label), s=args.cos_s, m=args.cos_m)

    base = base.to(device); head = head.to(device); clf = clf.to(device)

    opt = torch.optim.AdamW(
        list(base.parameters()) + list(head.parameters()) + list(clf.parameters()),
        lr=args.lr, weight_decay=args.wd
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_metric = 0.0
    for ep in range(1, args.epochs + 1):
        base.train(); head.train(); clf.train()
        pbar = tqdm(train_loader, desc=f"[Ep {ep:03d} train]", dynamic_ncols=True)
        run_ce = run_tri = 0.0; seen = 0

        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            # CE 分支（AMP 内），Triplet 用 FP32（避免 FP16 溢出）
            with torch.cuda.amp.autocast(enabled=args.amp):
                feat2048 = base(imgs)
                feats = head(feat2048)          # [B,128] L2
                logits = clf(feats, labels)     # 训练态加 margin
                ce = F.cross_entropy(logits, labels)

            tri = batch_hard_triplet(feats.float(), labels, margin=0.3)  # ✅ FP32 更稳

            loss = args.ce_w * ce + args.tri_w * tri
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            bs = imgs.size(0); seen += bs
            run_ce  += ce.item()  * bs
            run_tri += tri.item() * bs
            pbar.set_postfix(ce=f"{run_ce/seen:.3f}", tri=f"{run_tri/seen:.3f}")

        # 轻量验证：批内 Rank-1（不依赖分类器类空间一致性）
        val_r1 = eval_inbatch_rank1(base, head, val_loader, device)
        print(f"[Ep {ep:03d}] val_inbatch_R1={val_r1*100:.2f}%")

        # 保存最好
        if val_r1 > best_metric:
            best_metric = val_r1
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({
                "base": base.state_dict(),
                "head": head.state_dict(),
                "clf":  clf.state_dict(),
                "train_pid_map": train_set.pid2label
            }, args.out)
            print(f"[BEST] inbatch_R1={best_metric*100:.2f}% -> {args.out}")

    print(f"[DONE] best_inbatch_R1={best_metric*100:.2f}%  saved={args.out}")

if __name__ == "__main__":
    main()
