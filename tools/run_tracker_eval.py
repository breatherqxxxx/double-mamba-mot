# -*- coding: utf-8 -*-
import os
import sys
import json
import time
import glob
import math
import argparse
import inspect
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from ultralytics import YOLO

# 导入我们刚写的 ByteTracker
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracker.byte_tracker import ByteTracker

# ---------- 简易 ReID 提特征器（ResNet50 GAP + L2Norm） ----------
class SimpleReID(nn.Module):
    def __init__(self, out_dim=2048):
        super().__init__()
        base = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        layers = list(base.children())[:-1]  # 去掉fc，保留到pool
        self.backbone = nn.Sequential(*layers)   # 输出 [B,2048,1,1]
        self.out_dim = 2048
        self.norm = nn.functional.normalize

    def forward(self, x):
        with torch.no_grad():
            y = self.backbone(x)           # [B, 2048, 1, 1]
            y = y.view(y.size(0), -1)      # [B, 2048]
            y = self.norm(y, dim=1)
        return y


def load_reid_model(weights_path: str, device: torch.device):
    model = SimpleReID()
    model.to(device).eval()
    if weights_path and os.path.isfile(weights_path):
        try:
            ckpt = torch.load(weights_path, map_location=device)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                state = ckpt["state_dict"]
            else:
                state = ckpt
            # 非严格加载：维度对不上也尽量跳过
            msg = model.load_state_dict(state, strict=False)
            print(f"[ReID] state_dict loaded (strict=False): {msg}")
        except Exception as e:
            print(f"[ReID] load failed, fallback ImageNet: {e}")
    return model


# ---------- 工具 ----------
def xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    out = xyxy.copy()
    out[:, 2] = out[:, 2] - out[:, 0]
    out[:, 3] = out[:, 3] - out[:, 1]
    return out


def list_sequences(seq_dir: Path):
    """兼容两种结构：
    1) seq_dir 直接是一个序列目录，包含 img1/*.jpg
    2) seq_dir 下有多个子目录，每个子目录是一个序列
    """
    seq_dir = Path(seq_dir)
    candidates = []
    if (seq_dir / "img1").exists():
        candidates.append(seq_dir)
    else:
        for p in sorted(seq_dir.iterdir()):
            if (p / "img1").exists():
                candidates.append(p)
    return candidates


def read_image_paths(seq_path: Path):
    imgs = sorted(glob.glob(str(seq_path / "img1" / "*.jpg")))
    if not imgs:
        imgs = sorted(glob.glob(str(seq_path / "img1" / "*.png")))
    return [Path(p) for p in imgs]


# ---------- 主流程 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--yolo_weights", type=str, required=True)
    parser.add_argument("--person_only", action="store_true", default=False)

    parser.add_argument("--det_conf", type=float, default=0.25)
    parser.add_argument("--high_conf", type=float, default=0.5)
    parser.add_argument("--low_conf", type=float, default=0.1)
    parser.add_argument("--iou_high", type=float, default=0.3)
    parser.add_argument("--iou_low", type=float, default=0.2)
    parser.add_argument("--max_age", type=int, default=30)
    parser.add_argument("--min_hits", type=int, default=3)

    parser.add_argument("--mode", type=str, default="fusion", choices=["baseline", "motion", "fusion"])
    parser.add_argument("--mamba_weights", type=str, default="")
    parser.add_argument("--reid_weights", type=str, default="")
    parser.add_argument("--appearance_weight", type=float, default=0.16)
    parser.add_argument("--app_mamba_weights", type=str, default="")
    parser.add_argument("--app_window", type=int, default=12)
    parser.add_argument("--app_cos_gate", type=float, default=0.62)

    parser.add_argument("--det_conf_gate", type=float, default=0.60)
    parser.add_argument("--app_fresh_tau", type=float, default=5.0)
    parser.add_argument("--alpha_gamma", type=float, default=1.5)
    parser.add_argument("--alpha_cap", type=float, default=0.30)

    parser.add_argument("--occ_boost", type=float, default=0.75)
    parser.add_argument("--edge_boost", type=float, default=0.50)
    parser.add_argument("--edge_margin", type=float, default=0.05)

    parser.add_argument("--update_iou_min", type=float, default=0.30)
    parser.add_argument("--embed_update_cos_min", type=float, default=0.50)
    parser.add_argument("--ema_momentum", type=float, default=0.90)

    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--debug_jsonl", action="store_true", default=False)
    parser.add_argument("--flush_every", type=int, default=0)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 检测器
    model = YOLO(args.yolo_weights)
    print(f"[INFO] YOLO weights = {args.yolo_weights}")

    # ReID/Appearance 提特征器（用于 fusion/或即便 baseline 也可做分析）
    reid_model = load_reid_model(args.reid_weights, device) if args.reid_weights is not None else None
    if args.reid_weights:
        print(f"[INFO] ReID weights try load: {args.reid_weights}")
    if args.app_mamba_weights:
        print(f"[INFO] AppMamba hint: {args.app_mamba_weights} (features still extracted by SimpleReID here)")

    # 预处理
    reid_size = (256, 128)  # H,W
    reid_tf = T.Compose([
        T.Resize(reid_size, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # 输出
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track_txt = out_dir / "track.txt"
    debug_jsonl = out_dir / "debug.jsonl"
    if track_txt.exists():
        track_txt.unlink()
    if debug_jsonl.exists():
        debug_jsonl.unlink()

    # 初始化 Tracker
    # === build tracker kwargs (统一构造，再按签名过滤，防止旧版不认新参数) ===
    bt_kwargs = dict(
        mode=args.mode,
        high_conf_thresh=args.high_conf,
        low_conf_thresh=args.low_conf,
        iou_high_thresh=args.iou_high,
        iou_low_thresh=args.iou_low,
        max_age=args.max_age,
        min_hits=args.min_hits,

        # 外观/运动相关（有些老版不支持，后面会被过滤掉）
        reid_weights=getattr(args, "reid_weights", "") or "",
        app_mamba_weights=getattr(args, "app_mamba_weights", "") or "",
        app_window=getattr(args, "app_window", 16),
        app_cos_gate=getattr(args, "app_cos_gate", 0.6),
        mamba_weights=getattr(args, "mamba_weights", "") or "",

        det_conf_gate=getattr(args, "det_conf_gate", 0.60),
        app_fresh_tau=getattr(args, "app_fresh_tau", 5.0),
        alpha_gamma=getattr(args, "alpha_gamma", 1.5),
        alpha_cap=getattr(args, "alpha_cap", 0.30),
        appearance_weight=getattr(args, "appearance_weight", 0.0),

        # 这些在你某些版本的 ByteTracker 里可能没有 -> 交给签名过滤
        occ_boost=getattr(args, "occ_boost", 0.75),
        edge_boost=getattr(args, "edge_boost", 0.50),
        edge_margin=getattr(args, "edge_margin", 0.05),

        update_iou_min=getattr(args, "update_iou_min", 0.30),
        embed_update_cos_min=getattr(args, "embed_update_cos_min", 0.50),
        ema_momentum=getattr(args, "ema_momentum", 0.90),
    )

    # 仅保留 ByteTracker.__init__ 里存在的参数键
    sig = inspect.signature(ByteTracker.__init__)
    bt_kwargs = {k: v for k, v in bt_kwargs.items() if k in sig.parameters}

    tracker = ByteTracker(**bt_kwargs)


    # 遍历序列
    seqs = list_sequences(Path(args.seq_dir))
    total_frames = 0
    for sp in seqs:
        total_frames += len(read_image_paths(sp))
    print(f"[INFO] seq_dir = {args.seq_dir}, frames = {total_frames}")
    print(f"[INFO] Writing logs to {str(out_dir / 'run.log')}, debug JSONL to {str(debug_jsonl)}")

    # 写 track.txt
    f_txt = open(track_txt, "w")
    f_dbg = open(debug_jsonl, "w") if args.debug_jsonl else None

    frame_count_global = 0
    for seq_path in seqs:
        imgs = read_image_paths(seq_path)
        for i, img_path in enumerate(imgs, start=1):
            frame_count_global += 1
            im = torchvision.io.read_image(str(img_path)).permute(1,2,0).numpy()  # HWC uint8

            # YOLO 推理
            res = model.predict(source=str(img_path), conf=args.det_conf, verbose=False, device=device)
            # 只取第一张图像结果
            r = res[0]
            if r.boxes is None or len(r.boxes) == 0:
                det_xyxy = np.zeros((0,4), dtype=np.float32)
                det_scores = np.zeros((0,), dtype=np.float32)
                det_cls = np.zeros((0,), dtype=np.int32)
            else:
                b = r.boxes
                det_xyxy = b.xyxy.cpu().numpy().astype(np.float32)
                det_scores = b.conf.cpu().numpy().astype(np.float32)
                det_cls = b.cls.cpu().numpy().astype(np.int32)
                if args.person_only:
                    mask = (det_cls == 0)
                    det_xyxy = det_xyxy[mask]
                    det_scores = det_scores[mask]
                    det_cls = det_cls[mask]

            # 提取 Appearance 特征（仅在需要时，且有检测）
            det_features = None
            use_app = (args.mode == "fusion") and (len(det_xyxy) > 0)
            if use_app and reid_model is not None:
                # 对每个检测做裁剪 → ReID 模型
                crops = []
                H, W = im.shape[0], im.shape[1]
                for (x1,y1,x2,y2) in det_xyxy:
                    x1i = int(max(0, math.floor(x1))); y1i = int(max(0, math.floor(y1)))
                    x2i = int(min(W-1, math.ceil(x2)));  y2i = int(min(H-1, math.ceil(y2)))
                    if x2i <= x1i or y2i <= y1i:
                        # 空框保护
                        patch = np.zeros((reid_size[0], reid_size[1], 3), dtype=np.uint8)
                    else:
                        patch = im[y1i:y2i, x1i:x2i, :]
                    pil = torchvision.transforms.functional.to_pil_image(patch)
                    crops.append(reid_tf(pil))
                if len(crops) > 0:
                    batch = torch.stack(crops, 0).to(device)
                    with torch.no_grad():
                        feats = reid_model(batch)  # [N, D]
                    det_features = feats.detach().cpu().numpy().astype(np.float32)

            # 更新 Tracker
            out_tracks = tracker.update(
                det_bboxes_xyxy=det_xyxy,
                det_scores=det_scores,
                det_cls=det_cls,
                det_features=det_features,
                frame_shape=im.shape,
                frame=None,
                gmc_matrix=None,
            )

            # 写 MOT track 行（当前序列 frame 索引用 i）
            if len(out_tracks) > 0:
                xyxy = np.stack([t.bbox for t in out_tracks], 0)
                ids = [t.track_id for t in out_tracks]
                xywh = xyxy_to_xywh(xyxy)
                for k in range(len(ids)):
                    # MOT15-2D: frame,id,x,y,w,h,score,-1,-1,-1
                    f_txt.write(f"{i},{ids[k]},{xywh[k,0]:.2f},{xywh[k,1]:.2f},{xywh[k,2]:.2f},{xywh[k,3]:.2f},1,-1,-1,-1\n")

            # 日志
            if args.log_every > 0 and (frame_count_global % args.log_every == 0 or i == 1):
                st = tracker.last_stats
                # 还原你看到的风格
                print(f"[app] use_app={st.get('use_app',0):.2f}, hard_reject={st.get('hard_reject',0):.2f}, fresh={st.get('fresh',0):.2f}, alpha={st.get('alpha',0):.2f} pairs={st.get('app_pairs',0)} pruned={st.get('app_pruned',0)} prate={st.get('app_pruned_rate',0):.2f}")
                print(f"[f{i}] dets(high/low)={st.get('n_det_high',0)}/{st.get('n_det_low',0)} matched(high/low)={st.get('matched_high',0)}/{st.get('matched_low',0)} new={st.get('new_tracks',0)} conf_out={st.get('confirmed_out',0)} active={st.get('n_active',0)} total_lines={frame_count_global}")

            if f_dbg is not None:
                rec = {"frame": i, "seq": str(seq_path.name), **tracker.last_stats}
                f_dbg.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if args.flush_every > 0 and (frame_count_global % args.flush_every == 0):
                    f_dbg.flush()
                    f_txt.flush()

    f_txt.close()
    if f_dbg is not None:
        f_dbg.close()

    print(f"[DONE] wrote {sum(1 for _ in open(track_txt, 'r'))} lines -> {str(track_txt)}")
    print(f"Next: python tools/compute_mot_metrics.py --gt {args.seq_dir}/gt/gt.txt --res {str(track_txt)} --iou 0.5 --fmt mot1.1")


if __name__ == "__main__":
    main()
