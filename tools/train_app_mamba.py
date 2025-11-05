# tools/train_app_mamba.py
import os, glob, math, argparse, random
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# ---------- 可选：Mamba；不可用则回退 GRU ----------
USE_MAMBA = True
try:
    from mamba_ssm import Mamba
except Exception:
    USE_MAMBA = False

# -------------------- 数据集 --------------------
def _pick_feats_and_mask(z: np.lib.npyio.NpzFile):
    """
    自适应读取 .npz 的特征与有效掩码：
      支持键名: feats/embeds/features/feat
      mask 也支持: valid/valid_mask/mask
      若无 mask → 全 1
    返回 float32:
      feats: [T, D]
      mask:  [T] (0/1)
    """
    # 1) 特征
    cand_feat = ["feats", "embeds", "features", "feat", "x"]
    feats = None
    for k in cand_feat:
        if k in z:
            feats = z[k]
            break
    if feats is None:
        raise KeyError(f"No feature key found (tried {cand_feat}); keys={list(z.keys())}")
    feats = np.asarray(feats)
    if feats.ndim != 2:
        raise ValueError(f"feats must be 2-D [T,D], got {feats.shape}")
    feats = feats.astype(np.float32, copy=False)

    # 2) 掩码
    cand_mask = ["valid", "valid_mask", "mask"]
    mask = None
    for k in cand_mask:
        if k in z:
            mask = z[k]
            break
    if mask is None:
        mask = np.ones((feats.shape[0],), dtype=np.uint8)
    else:
        mask = np.asarray(mask).astype(np.uint8, copy=False)
        if mask.ndim != 1:
            mask = mask.reshape(-1).astype(np.uint8, copy=False)
        if mask.shape[0] != feats.shape[0]:
            # 长度不匹配时，简单截断/填充
            L = min(mask.shape[0], feats.shape[0])
            tmp = np.zeros((feats.shape[0],), dtype=np.uint8)
            tmp[:L] = mask[:L]
            mask = tmp
    return feats, mask


class AppEmbedWindowDataset(Dataset):
    """
    从若干 npz（每个轨迹一包特征）滑窗出训练样本：
      - feats: [T, D]
      - 按 window/stride 取片段
      - jitter>0 时做时间抖动
      - 训练时使用 InfoNCE：同一窗口的两次随机增强视作正样本
    """
    def __init__(self, root: str, window: int = 12, stride: int = 2, jitter: int = 0, min_len: int = 4):
        super().__init__()
        self.window = int(window)
        self.stride = int(stride)
        self.jitter = int(jitter)
        self.min_len = int(min_len)

        # 递归扫描，支持子目录
        files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        if len(files) == 0:
            raise FileNotFoundError(f"No .npz found under: {root}")
        print(f"[Dataset] Scanned {len(files)} files.")

        self.samples: List[Tuple[str, int]] = []  # (path, start_index)

        usable_windows = 0
        for p in files:
            try:
                with np.load(p) as z:
                    feats, mask = _pick_feats_and_mask(z)
            except Exception as e:
                print(f"[WARN] skip {p}: {e.__class__.__name__}: {e}")
                continue

            T = feats.shape[0]
            if T < self.window:
                continue
            # 统计有效窗口
            for s in range(0, T - self.window + 1, self.stride):
                seg_mask = mask[s:s + self.window]
                if seg_mask.sum() >= self.min_len:
                    self.samples.append((p, s))
                    usable_windows += 1

        if usable_windows == 0:
            raise RuntimeError(f"No trainable windows generated from: {root}")

        print(f"[Dataset] Found {len(files)} npz under: {root}")
        print(f"[Dataset] {usable_windows} windows, window={self.window}, stride={self.stride}, jitter={self.jitter}, min_len={self.min_len}")

        # 预存一个小的高斯噪声强度
        self.noise_std = 0.02

    def __len__(self):
        return len(self.samples)

    def _time_jitter(self, idxs: np.ndarray, T: int):
        if self.jitter <= 0:
            return idxs
        # 允许每个位置±jitter 的小扰动，并 clamp 到 [0, T-1]
        noise = np.random.randint(-self.jitter, self.jitter + 1, size=idxs.shape[0])
        jj = idxs + noise
        jj = np.clip(jj, 0, T - 1)
        return jj

    def _augment(self, seg: np.ndarray):
        # 简单两路增强：时间抖动索引 + 加性高斯噪声
        # seg: [W, D]
        W, D = seg.shape
        # 视图1
        idxs = np.arange(W)
        jj1 = self._time_jitter(idxs, W)
        v1 = seg[jj1].copy()
        v1 = v1 + np.random.randn(*v1.shape).astype(np.float32) * self.noise_std

        # 视图2
        jj2 = self._time_jitter(idxs, W)
        v2 = seg[jj2].copy()
        v2 = v2 + np.random.randn(*v2.shape).astype(np.float32) * self.noise_std
        return v1, v2

    def __getitem__(self, i):
        p, s = self.samples[i]
        with np.load(p) as z:
            feats, mask = _pick_feats_and_mask(z)  # feats:[T,D]
        seg = feats[s:s + self.window]            # [W,D]
        v1, v2 = self._augment(seg)               # 两个视图
        return torch.from_numpy(v1), torch.from_numpy(v2)


# -------------------- 序列编码器 --------------------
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
            self.pool = nn.AdaptiveAvgPool1d(1)  # 时间池化
            self.proj = nn.Linear(hidden, proj_dim)
            print("[SeqEncoder] Using Mamba blocks.")
        else:
            self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden, num_layers=num_layers, batch_first=True, bidirectional=False)
            self.proj = nn.Linear(hidden, proj_dim)
            print("[SeqEncoder] Using GRU fallback.")

    def forward(self, x: torch.Tensor):
        """
        x: [B, W, D]
        return: [B, proj_dim] (归一化向量)
        """
        if USE_MAMBA:
            # [B,W,D] -> [B,W,H]
            h = self.in_proj(x)
            # mamba 块逐层处理（按 [B,W,H]）
            for blk in self.blocks:
                h = blk(h)
            # 归一化 + 池化到 [B,H]
            h = self.norm(h)
            # 交换到 [B,H,W] 以便 1D pool
            h = h.transpose(1, 2)              # [B,H,W]
            h = self.pool(h).squeeze(-1)       # [B,H]
            z = self.proj(h)                   # [B,proj]
        else:
            out, _ = self.gru(x)               # [B,W,H]
            h = out[:, -1, :]                  # 取最后步
            z = self.proj(h)                   # [B,proj]

        z = nn.functional.normalize(z, dim=1)
        return z


# -------------------- InfoNCE (dtype 安全) --------------------
def info_nce(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2):
    """
    z1/z2: [B, C] 已归一化
    """
    B, C = z1.shape
    sim = (z1 @ z2.t()) / temp  # [B,B]

    # 构造掩码，避免自匹配
    device = sim.device
    dtype = sim.dtype
    mask = torch.eye(B, device=device, dtype=torch.bool)

    # 选一个“不会溢出 AMP half”的大负数
    neg_inf = torch.finfo(sim.dtype).min if dtype.is_floating_point else -1e4
    if dtype == torch.float16:
        # torch.float16 最小大概 -65504
        neg_inf = -1e4
    sim = sim.masked_fill(mask, neg_inf)

    # InfoNCE：每行的 logsumexp 减去正样本得分（这里把正样本定义为对角线偏移后的位置—我们让 batch 内 1:1 对齐）
    # 用 z1 与 z2 的同序索引为正对
    pos = torch.diag(sim, diagonal=0)  # 这行被 mask 成了负无穷，不可用，换个写法
    # 我们单独计算正对得分（不 mask）
    sim_pos = (z1 * z2).sum(dim=1) / temp  # [B]

    # logsumexp over row
    lse = torch.logsumexp(sim, dim=1)      # [B]
    loss = (lse - sim_pos).mean()
    return loss


# -------------------- 训练循环 --------------------
@dataclass
class TrainConfig:
    window: int
    stride: int
    jitter: int
    batch: int
    epochs: int
    hidden: int
    proj: int
    lr: float
    amp: bool
    num_workers: int
    log_interval: int
    temp: float


def train(args):
    cfg = TrainConfig(
        window=args.window,
        stride=args.stride,
        jitter=args.jitter,
        batch=args.batch,
        epochs=args.epochs,
        hidden=args.hidden,
        proj=args.proj,
        lr=args.lr,
        amp=args.amp,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        temp=args.temp,
    )

    # 数据
    train_set = AppEmbedWindowDataset(args.train_npz_root, window=cfg.window, stride=cfg.stride, jitter=cfg.jitter)
    val_set   = AppEmbedWindowDataset(args.val_npz_root,   window=cfg.window, stride=cfg.stride, jitter=0)

    in_dim = train_set[0][0].shape[1]
    print(f"[Train] In-dim = {in_dim}, window = {cfg.window}")

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, persistent_workers=(cfg.num_workers > 0),
        drop_last=True
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True, persistent_workers=False,
        drop_last=False
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SeqEncoder(in_dim=in_dim, hidden=cfg.hidden, proj_dim=cfg.proj).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scaler = GradScaler(enabled=cfg.amp)

    best_val = float("inf")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for ep in range(1, cfg.epochs + 1):
        # ---- train ----
        model.train()
        pbar = tqdm(train_loader, desc=f"[Epoch {ep:03d}] train", dynamic_ncols=True)
        running = 0.0
        nseen = 0
        for it, (v1, v2) in enumerate(pbar, 1):
            v1 = v1.to(device, non_blocking=True).float()
            v2 = v2.to(device, non_blocking=True).float()

            opt.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.amp):
                z1 = model(v1)
                z2 = model(v2)
                loss = info_nce(z1, z2, temp=cfg.temp)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            bs = v1.size(0)
            running += loss.item() * bs
            nseen += bs
            if it % cfg.log_interval == 0:
                pbar.set_postfix(loss=f"{running / nseen:.4f}")

        train_loss = running / max(1, nseen)

        # ---- val ----
        model.eval()
        v_running = 0.0
        v_seen = 0
        with torch.no_grad():
            vpbar = tqdm(val_loader, desc=f"[Epoch {ep:03d}]  val ", dynamic_ncols=True)
            for v1, v2 in vpbar:
                v1 = v1.to(device, non_blocking=True).float()
                v2 = v2.to(device, non_blocking=True).float()
                with autocast(enabled=cfg.amp):
                    z1 = model(v1)
                    z2 = model(v2)
                    vloss = info_nce(z1, z2, temp=cfg.temp)
                bs = v1.size(0)
                v_running += vloss.item() * bs
                v_seen += bs
                vpbar.set_postfix(val_loss=f"{v_running / v_seen:.4f}")

        val_loss = v_running / max(1, v_seen)
        print(f"[Epoch {ep:03d}] train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.out)
            print(f"[BEST] val_loss={best_val:.5f}  -> saved to {args.out}")

    print(f"[DONE] best_val={best_val:.5f}  best_path={args.out}")


# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_npz_root", type=str, required=True)
    ap.add_argument("--val_npz_root",   type=str, required=True)
    ap.add_argument("--out",            type=str, default="models/app_mamba_encoder.pth")

    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--jitter", type=int, default=2)

    ap.add_argument("--batch",  type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--proj",   type=int, default=128)
    ap.add_argument("--lr",     type=float, default=1e-3)
    ap.add_argument("--temp",   type=float, default=0.2)

    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--log-interval", type=int, default=200)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
