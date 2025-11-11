# tools/train_app_mamba.py
# -*- coding: utf-8 -*-
import os, glob, argparse, random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(sd: int = 2025):
    random.seed(sd); np.random.seed(sd)
    torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

# -----------------------------
# Try Mamba v1, fallback to GRU
# -----------------------------
USE_MAMBA = True
try:
    from mamba_ssm import Mamba  # v1
except Exception:
    USE_MAMBA = False
    print("[WARN] mamba_ssm not found. Falling back to GRU.")

# -----------------------------
# SeqEncoder (Mamba v1 or GRU)
# 输出维度 proj_dim=128（与跟踪器侧一致）
# -----------------------------
class SeqEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, proj_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.proj_dim = proj_dim
        self.num_layers = num_layers

        if USE_MAMBA:
            self.in_proj = nn.Linear(in_dim, hidden)
            self.blocks = nn.ModuleList([Mamba(d_model=hidden) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden)
            self.pool = nn.AdaptiveAvgPool1d(1)  # 时间维池化
            self.proj = nn.Linear(hidden, proj_dim)
            print("[SeqEncoder] Using Mamba v1.")
        else:
            self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden, num_layers=num_layers,
                              batch_first=True, bidirectional=False)
            self.proj = nn.Linear(hidden, proj_dim)
            print("[SeqEncoder] Using GRU fallback.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim]
        if USE_MAMBA:
            h = self.in_proj(x)  # [B,T,H]
            for blk in self.blocks:
                h = blk(h)       # [B,T,H]
            h = self.norm(h)     # [B,T,H]
            h = h.transpose(1, 2)         # [B,H,T]
            h = self.pool(h).squeeze(-1)  # [B,H]
            z = self.proj(h)              # [B,proj_dim]
        else:
            out, _ = self.gru(x)          # [B,T,H]
            h = out[:, -1, :]             # 末帧
            z = self.proj(h)              # [B,proj_dim]
        z = nn.functional.normalize(z, dim=1)
        return z

# -----------------------------
# Symmetric InfoNCE (SimCLR-style)
# -----------------------------
def info_nce_symmetric(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    # z1, z2: [B, C], 已 L2
    B = z1.size(0)
    logits12 = (z1 @ z2.T) / temp              # [B,B]
    logits21 = (z2 @ z1.T) / temp              # [B,B]
    labels = torch.arange(B, device=z1.device)
    loss = nn.CrossEntropyLoss()(logits12, labels) + nn.CrossEntropyLoss()(logits21, labels)
    return 0.5 * loss

# -----------------------------
# 小工具：从 npz 中取特征
# 兼容多种键名（feats / embeds / features / feat / x）
# -----------------------------
def _pick_feats_key(z: np.lib.npyio.NpzFile) -> np.ndarray:
    cand = ["feats", "embeds", "features", "feat", "x"]
    for k in cand:
        if k in z.files:
            arr = z[k].astype(np.float32)
            if arr.ndim != 2:
                raise ValueError(f"feature array must be [N,128], got {arr.shape}")
            return arr
    raise KeyError(f"no feature key among {cand}; actual keys={list(z.files)}")

# -----------------------------
# Dataset 1: 按 identity 采样的“伪序列” (推荐)
# 目录 root 下应是很多 *.npz（每个文件一个 ID，键 'feats':[N,128]）
# -----------------------------
class MarketIDSeqDataset(Dataset):
    def __init__(self, root: str, window: int = 12, drop_prob: float = 0.15, noise_std: float = 0.20):
        super().__init__()
        self.root = root
        self.window = int(window)
        self.drop_prob = float(drop_prob)
        self.noise_std = float(noise_std)

        if not os.path.isdir(root):
            raise FileNotFoundError(f"ID-npz root not found: {root}")
        self.files = sorted([os.path.join(root, f) for f in os.listdir(root) if f.endswith(".npz")])
        if len(self.files) == 0:
            raise RuntimeError(f"No *.npz under: {root}")

        # 预缓存每个 ID 的样本数
        self.sizes: List[int] = []
        for p in self.files:
            with np.load(p) as z:
                feats = _pick_feats_key(z)  # [N,128]
                self.sizes.append(feats.shape[0])
        print(f"[MarketIDSeqDataset] {len(self.files)} IDs from {root}")

    def __len__(self) -> int:
        # 用“虚拟长度”，保证每个 epoch 有足够 iterations
        return max(10000, len(self.files) * 20)

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        # 时序 dropout（随机丢弃后用重复补齐）+ 高斯噪声 + 逐帧 L2
        T = seq.shape[0]
        keep = np.ones(T, dtype=bool)
        if self.drop_prob > 0:
            mask = (np.random.rand(T) < self.drop_prob)
            keep = ~mask
            if keep.sum() < max(2, int(0.6 * T)):  # 防止删太狠
                keep[:] = True
        xx = seq[keep]
        if xx.shape[0] < T:
            rep = np.random.choice(xx.shape[0], size=T - xx.shape[0], replace=True)
            xx = np.concatenate([xx, xx[rep]], axis=0)
        if self.noise_std > 0:
            xx = xx + np.random.randn(*xx.shape).astype(np.float32) * self.noise_std
        xx = xx / (np.linalg.norm(xx, axis=1, keepdims=True) + 1e-12)
        return xx.astype(np.float32)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # 随机挑一个 ID
        i = np.random.randint(0, len(self.files))
        with np.load(self.files[i]) as z:
            feats = _pick_feats_key(z)  # [N,128], 已 L2
        N = feats.shape[0]
        # 有放回采样 K 帧
        sel = np.random.choice(N, size=self.window, replace=(N < self.window))
        seq = feats[sel]  # [K,128]
        v1 = self._augment(seq)
        v2 = self._augment(seq)
        return torch.from_numpy(v1), torch.from_numpy(v2)

# -----------------------------
# Dataset 2: 旧的“滑窗”数据集（留作可选微调）
# 目录 root 下是很多轨迹窗口 *.npz，每个 npz: feats:[T,128], 可含 valid/mask
# -----------------------------
class WindowSeqDataset(Dataset):
    def __init__(self, root: str, window: int = 12, stride: int = 2, jitter: int = 2, min_len: int = 8):
        super().__init__()
        self.window = int(window); self.stride = int(stride)
        self.jitter = int(jitter); self.min_len = int(min_len)
        files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        if len(files) == 0:
            raise FileNotFoundError(f"No *.npz under: {root}")
        self.samples: List[Tuple[str,int]] = []
        usable = 0
        for p in files:
            try:
                with np.load(p) as z:
                    feats = _pick_feats_key(z)           # [T,128]
                    mask  = z["valid"] if "valid" in z.files else np.ones((feats.shape[0],), np.uint8)
                    mask = np.asarray(mask).reshape(-1).astype(np.uint8)
            except Exception:
                continue
            T = feats.shape[0]
            if T < self.window: continue
            for s in range(0, T - self.window + 1, self.stride):
                seg_mask = mask[s:s+self.window]
                if seg_mask.sum() >= self.min_len:
                    self.samples.append((p, s)); usable += 1
        if usable == 0:
            raise RuntimeError(f"No trainable windows under: {root}")
        print(f"[WindowSeqDataset] {usable} windows from {len(files)} files")

    def __len__(self) -> int:
        return len(self.samples)

    def _time_jitter(self, idx: np.ndarray, T: int) -> np.ndarray:
        if self.jitter <= 0: return idx
        noise = np.random.randint(-self.jitter, self.jitter+1, size=idx.shape[0])
        jj = np.clip(idx + noise, 0, T-1)
        return jj

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        p, s = self.samples[i]
        with np.load(p) as z:
            feats = _pick_feats_key(z)  # [T,128]
        seg = feats[s:s+self.window]    # [W,128]
        W = seg.shape[0]
        idx = np.arange(W)
        j1 = self._time_jitter(idx, W); v1 = seg[j1].copy()
        j2 = self._time_jitter(idx, W); v2 = seg[j2].copy()
        # 轻噪声 + L2
        v1 = v1 + np.random.randn(*v1.shape).astype(np.float32) * 0.10
        v2 = v2 + np.random.randn(*v2.shape).astype(np.float32) * 0.10
        v1 = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-12)
        v2 = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + 1e-12)
        return torch.from_numpy(v1), torch.from_numpy(v2)

# -----------------------------
# Train loop
# -----------------------------
@dataclass
class TrainCfg:
    window: int; batch: int; epochs: int
    hidden: int; proj: int; lr: float; temp: float
    amp: bool; num_workers: int; log_interval: int
    mode: str  # "id" or "window"
    stride: int; jitter: int   # only for window-mode
    drop_prob: float; noise_std: float  # only for id-mode

def build_loaders(args) -> Tuple[Dataset, Dataset, DataLoader, DataLoader]:
    if args.mode == "id":
        train_ds = MarketIDSeqDataset(args.train_npz_root, window=args.window,
                                      drop_prob=args.drop_prob, noise_std=args.noise_std)
        val_ds   = MarketIDSeqDataset(args.val_npz_root,   window=args.window,
                                      drop_prob=args.drop_prob, noise_std=args.noise_std)
    else:
        train_ds = WindowSeqDataset(args.train_npz_root, window=args.window,
                                    stride=args.stride, jitter=args.jitter)
        val_ds   = WindowSeqDataset(args.val_npz_root,   window=args.window,
                                    stride=args.stride, jitter=0)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0), drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=False, drop_last=False
    )
    return train_ds, val_ds, train_loader, val_loader

def train(args):
    set_seed(2025)

    # Datasets & loaders
    train_ds, val_ds, train_loader, val_loader = build_loaders(args)
    # Auto-detect input dim
    sample = next(iter(train_loader))[0]  # v1: [B,W,D]
    in_dim = int(sample.shape[-1])
    print(f"[Train] mode={args.mode}  window={args.window}  in_dim={in_dim}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeqEncoder(in_dim=in_dim, hidden=args.hidden, proj_dim=args.proj, num_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9,0.999), weight_decay=1e-2)
    scaler = GradScaler(enabled=args.amp)

    best_val = float("inf")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for ep in range(1, args.epochs + 1):
        # ----------------- Train -----------------
        model.train()
        running = 0.0; nseen = 0
        pbar = tqdm(train_loader, desc=f"[Epoch {ep:03d}] train", dynamic_ncols=True)
        for v1, v2 in pbar:
            v1 = v1.to(device, dtype=torch.float32, non_blocking=True)
            v2 = v2.to(device, dtype=torch.float32, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp):
                z1 = model(v1)  # [B,128]
                z2 = model(v2)  # [B,128]
                loss = info_nce_symmetric(z1, z2, temp=args.temp)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            bs = v1.size(0); running += loss.item() * bs; nseen += bs
            if nseen and (nseen // args.batch) % max(1, args.log_interval) == 0:
                pbar.set_postfix(loss=f"{running / nseen:.4f}")
        train_loss = running / max(1, nseen)

        # ----------------- Val -----------------
        model.eval()
        v_running = 0.0; v_seen = 0
        with torch.no_grad():
            vp = tqdm(val_loader, desc=f"[Epoch {ep:03d}]  val ", dynamic_ncols=True)
            for v1, v2 in vp:
                v1 = v1.to(device, dtype=torch.float32, non_blocking=True)
                v2 = v2.to(device, dtype=torch.float32, non_blocking=True)
                with autocast(enabled=args.amp):
                    z1 = model(v1); z2 = model(v2)
                    vloss = info_nce_symmetric(z1, z2, temp=args.temp)
                bs = v1.size(0); v_running += vloss.item() * bs; v_seen += bs
                vp.set_postfix(val_loss=f"{v_running / max(1,v_seen):.4f}")
        val_loss = v_running / max(1, v_seen)
        print(f"[Epoch {ep:03d}] train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        # Save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.out)
            print(f"[BEST] val_loss={best_val:.5f} -> saved to {args.out}")

    print(f"[DONE] best_val={best_val:.5f}  best_path={args.out}")

# -----------------------------
# CLI
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser("Train App-Mamba (ID pseudo-seq pretrain + window optional)")
    ap.add_argument("--train_npz_root", type=str, required=True, help="dir of per-ID .npz (id-mode) or window .npz (window-mode)")
    ap.add_argument("--val_npz_root",   type=str, required=True)
    ap.add_argument("--out",            type=str, default="models/app_mamba_market_pretrain.pth")

    # model & loss
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--proj",   type=int, default=128)
    ap.add_argument("--temp",   type=float, default=0.2)

    # schedule
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr",     type=float, default=1e-3)
    ap.add_argument("--batch",  type=int, default=256)
    ap.add_argument("--amp",    action="store_true")

    # dataloader
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--log_interval", type=int, default=200)

    # sequence window
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--mode",   type=str, default="id", choices=["id", "window"])
    ap.add_argument("--stride", type=int, default=2, help="only for window-mode")
    ap.add_argument("--jitter", type=int, default=2, help="only for window-mode")

    # id-mode augmentation
    ap.add_argument("--drop_prob", type=float, default=0.15, help="temporal dropout prob (id-mode)")
    ap.add_argument("--noise_std", type=float, default=0.20, help="gaussian noise std (id-mode)")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
