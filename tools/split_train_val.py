#!/usr/bin/env python3
import argparse
import os
import shutil
from pathlib import Path
from tqdm import tqdm
import csv
import random

def read_frames(src_img_dir: Path):
    frames = sorted([p for p in src_img_dir.iterdir()
                     if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    return frames

def read_gt(src_gt_file: Path):
    rows = []
    if not src_gt_file.exists():
        return rows, 0
    with src_gt_file.open("r", newline="") as f:
        rd = csv.reader(f)
        for r in rd:
            if not r:
                continue
            rows.append(r)
    # 统计列数，兼容 9/10 列
    ncols = max(len(r) for r in rows) if rows else 0
    return rows, ncols

def write_gt(dst_gt_file: Path, rows, frame_map):
    """
    rows: 原始 gt 行（list[list[str]]）
    frame_map: old_fid -> new_fid（仅包含被选中子集的帧）
    """
    if not rows:
        return
    dst_gt_file.parent.mkdir(parents=True, exist_ok=True)
    with dst_gt_file.open("w", newline="") as f:
        wr = csv.writer(f)
        for r in rows:
            # MOT: frame,id,x,y,w,h,1,1,1.0(…)
            try:
                old_fid = int(float(r[0]))
            except Exception:
                continue
            if old_fid not in frame_map:
                continue
            r_new = list(r)
            r_new[0] = str(frame_map[old_fid])  # 替换为子集中新的 frame id（1..N）
            wr.writerow(r_new)

def copy_subset(src_seq: Path, dst_seq: Path, picked_frames, rename=True):
    """
    将选中的帧拷贝到 dst_seq/img1 下；如果 rename=True，则按 000001.jpg… 重命名。
    同时根据 picked_frames 的映射重写 gt.txt 的帧号。
    picked_frames: list[Path]（来自 src_seq/img1）
    """
    src_img_dir = src_seq / "img1"
    src_gt_file = src_seq / "gt" / "gt.txt"
    dst_img_dir = dst_seq / "img1"
    dst_gt_file = dst_seq / "gt" / "gt.txt"

    # 创建目标目录
    if dst_seq.exists():
        # 避免和源目录相同导致 SameFileError
        if dst_seq.resolve() == src_seq.resolve():
            raise RuntimeError(f"dst_seq == src_seq! 请选择不同的输出目录: {dst_seq}")
        # 如果目录已存在，清空
        shutil.rmtree(dst_seq)
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    # old_fid -> new_fid 映射（按排序后的 picked_frames 顺序从 1..N 编号）
    # 从文件名中解析旧的帧号（假设 000001.jpg 这种命名，或用字典序也行）
    sorted_picks = sorted(picked_frames)
    frame_map = {}
    for i, p in enumerate(sorted_picks, start=1):
        # 尝试从文件名中解析旧帧号（去掉前导零）
        stem = p.stem
        try:
            old_id = int(stem)
        except Exception:
            # 如果不是纯数字文件名，退化为“按顺序赋值”
            old_id = i
        frame_map[old_id] = i

        # 拷贝图片
        if rename:
            dst_name = f"{i:06d}{p.suffix.lower()}"
        else:
            dst_name = p.name
        shutil.copy2(p, dst_img_dir / dst_name)

    # 读取/重写 gt
    rows, _ = read_gt(src_gt_file)
    write_gt(dst_gt_file, rows, frame_map)

    # 如果 labels.txt 存在也拷过去
    lbl_src = src_seq / "gt" / "labels.txt"
    if lbl_src.exists():
        shutil.copy2(lbl_src, dst_seq / "gt" / "labels.txt")

def main():
    ap = argparse.ArgumentParser(
        description="Split one MOT-style sequence into train/val (contiguous or shuffled) safely."
    )
    ap.add_argument("--src_seq", type=str, required=True,
                    help="源序列目录，如 data/splits/fisheye_train（包含 img1/ 与 gt/gt.txt）")
    ap.add_argument("--dst_train", type=str, required=True,
                    help="输出的 train 目录，如 data/splits/fisheye_train90")
    ap.add_argument("--dst_val", type=str, required=True,
                    help="输出的 val 目录，如 data/splits/fisheye_val10")
    ap.add_argument("--frac", type=float, default=0.9,
                    help="train 占比（0~1），默认 0.9")
    ap.add_argument("--shuffle", action="store_true",
                    help="是否打乱后再按比例切分（否则按帧连续切分）")
    ap.add_argument("--seed", type=int, default=42,
                    help="随机种子（shuffle 时有效）")
    args = ap.parse_args()

    src_seq = Path(args.src_seq)
    dst_train = Path(args.dst_train)
    dst_val = Path(args.dst_val)

    # 基本检查
    if not (src_seq / "img1").exists():
        raise FileNotFoundError(f"缺少 {src_seq/'img1'}")
    frames = read_frames(src_seq / "img1")
    if len(frames) == 0:
        raise RuntimeError(f"{src_seq/'img1'} 下没有帧！")

    n_total = len(frames)
    n_train = max(1, int(n_total * args.frac))
    n_val = n_total - n_train
    if n_val <= 0:
        raise RuntimeError(f"frac={args.frac} 过大，导致 val 为 0 帧，请调小 frac。")

    if args.shuffle:
        random.seed(args.seed)
        frames_idx = list(range(n_total))
        random.shuffle(frames_idx)
        train_idx = sorted(frames_idx[:n_train])
        val_idx = sorted(frames_idx[n_train:])
        train_frames = [frames[i] for i in train_idx]
        val_frames = [frames[i] for i in val_idx]
    else:
        train_frames = frames[:n_train]
        val_frames = frames[n_train:]

    print(f"[Split] total={n_total}, train={len(train_frames)}, val={len(val_frames)}")
    print(f"[Write] train -> {dst_train}")
    copy_subset(src_seq, dst_train, train_frames, rename=True)
    print(f"[Write] val   -> {dst_val}")
    copy_subset(src_seq, dst_val, val_frames, rename=True)
    print("[Done] Finished splitting. You can now convert each subset to YOLO format.")

if __name__ == "__main__":
    main()
