import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import configparser
import numpy as np
from collections import defaultdict
from tqdm import tqdm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# 现在可以 import src.XXX 了

# 假设你的 MambaMotionModel 在这个路径下
# 根据你的项目实际文件名适当修改
from src.tracker.motion_mamba import MambaMotionModel


# ------------------
# 1. 数据加载工具
# ------------------

def load_seqinfo(seqinfo_path):
    cfg = configparser.ConfigParser()
    cfg.read(seqinfo_path)
    W = cfg.getint("Sequence", "imWidth", fallback=1536)
    H = cfg.getint("Sequence", "imHeight", fallback=1536)
    return W, H

def load_gt_records(gt_path):
    """
    读取 gt.txt，返回:
    tracks[track_id] = list of (frame, x, y, w, h)
    （frame是int，其余是float）
    """
    tracks = defaultdict(list)
    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            tid   = int(parts[1])
            x     = float(parts[2])
            y     = float(parts[3])
            w     = float(parts[4])
            h     = float(parts[5])
            tracks[tid].append((frame, x, y, w, h))
    # 按frame排序
    for tid in tracks:
        tracks[tid].sort(key=lambda z: z[0])
    return tracks

def tlwh_to_cxcywh(x, y, w, h):
    cx = x + w/2.0
    cy = y + h/2.0
    return cx, cy, w, h


class MotionSeqDataset(Dataset):
    """
    从训练集(单序列)构造样本：
    输入: 过去 seq_len 帧的归一化(cx,cy,w,h)
    目标: 下一帧的归一化(cx,cy,w,h)
    """
    def __init__(self, train_dir, seq_len=10):
        super().__init__()
        self.samples = []  # list of (input_seq [seq_len,4], target_box [4])

        gt_path = os.path.join(train_dir, "gt", "gt.txt")
        seqinfo_path = os.path.join(train_dir, "seqinfo.ini")
        W, H = load_seqinfo(seqinfo_path)

        tracks = load_gt_records(gt_path)

        for tid, obs_list in tracks.items():
            # obs_list : [(frame, x,y,w,h), ...] 按时间排好
            if len(obs_list) <= seq_len:
                continue
            # 生成滑窗
            for i in range(len(obs_list) - seq_len):
                hist = obs_list[i : i + seq_len]      # seq_len个观测
                fut  = obs_list[i + seq_len]          # 下一个观测 (预测目标)

                # 把tlwh -> cxcywh 并归一化
                hist_boxes = []
                for (_, x, y, w, h) in hist:
                    cx, cy, ww, hh = tlwh_to_cxcywh(x, y, w, h)
                    hist_boxes.append([
                        cx / W,
                        cy / H,
                        ww / W,
                        hh / H
                    ])

                # target box
                (_, x2, y2, w2, h2) = fut
                cx2, cy2, ww2, hh2 = tlwh_to_cxcywh(x2, y2, w2, h2)
                target_box = [
                    cx2 / W,
                    cy2 / H,
                    ww2 / W,
                    hh2 / H
                ]

                hist_boxes = np.array(hist_boxes, dtype=np.float32)  # [seq_len,4]
                target_box = np.array(target_box, dtype=np.float32)  # [4]

                self.samples.append((hist_boxes, target_box))

        print(f"[Dataset] Built {len(self.samples)} samples from {train_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist, target = self.samples[idx]
        # 返回tensor: (seq_len,4) -> (1,seq_len,4) later in model
        return torch.from_numpy(hist), torch.from_numpy(target)


# ------------------
# 2. 训练逻辑
# ------------------

def train_motion_mamba(
    train_dir,
    out_path,
    seq_len=10,
    batch_size=64,
    num_epochs=20,
    lr=1e-3,
    device="cuda"
):
    device = device if torch.cuda.is_available() else "cpu"

    dataset = MotionSeqDataset(train_dir=train_dir, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # 初始化Mamba模型
    model = MambaMotionModel(
        input_dim=4,
        d_model=64,
        d_state=16,
        d_conv=4,
        expand=2,
    ).to(device)

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()  # 比MSE更鲁一点

    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for hist_batch, target_batch in tqdm(loader, desc=f"epoch {epoch+1}/{num_epochs}"):
            # hist_batch: [B, seq_len, 4]
            # target_batch: [B, 4]
            hist_batch = hist_batch.to(device)            # float32
            target_batch = target_batch.to(device)        # float32

            # MambaMotionModel 的前向我们设计成:
            #   input: (B, seq_len, 4)
            #   output: (B, 4)  预测下一帧 cxcywh(normalized)
            pred = model(hist_batch)

            loss = loss_fn(pred, target_batch)
            optim.zero_grad()
            loss.backward()
            optim.step()

            running_loss += float(loss.item()) * hist_batch.shape[0]

        epoch_loss = running_loss / len(dataset)
        print(f"[Train] epoch {epoch+1} loss={epoch_loss:.6f}")

    # 训练完保存权重
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"[DONE] motion mamba weights saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_dir",
        type=str,
        default="data/splits/fisheye_train",
        help="训练子集目录 (包含img1/, gt/, seqinfo.ini)"
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="models/motion_mamba_pretrained.pth",
        help="训练后权重保存路径"
    )
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    train_motion_mamba(
        train_dir=args.train_dir,
        out_path=args.out_path,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        device=args.device
    )
