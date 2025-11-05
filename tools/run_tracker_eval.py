import os
import sys
import argparse
import logging
import json
from typing import List

import cv2
from tqdm import tqdm
import numpy as np

# 项目根到 sys.path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.detector.yolov8_detector import YOLOv8Detector
from src.tracker.byte_tracker import ByteTracker


def setup_logger(out_dir: str, level: str = "INFO") -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("tracker")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(out_dir, "run.log"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.addHandler(fh)

    return logger

def mot9_line(frame_id: int, track_id: int, bbox_xyxy: np.ndarray) -> str:
    """MOT15/MOT1.1 9列：frame,id,x,y,w,h,conf,xw,yw（后两列占位-1）"""
    x1, y1, x2, y2 = bbox_xyxy.astype(float)
    w = x2 - x1
    h = y2 - y1
    return f"{frame_id},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,-1,-1\n"


def list_frames(seq_dir: str) -> List[str]:
    img_dir = os.path.join(seq_dir, "img1")
    frames = sorted([f for f in os.listdir(img_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    return [os.path.join(img_dir, f) for f in frames]


def main(args):
    logger = setup_logger(args.out_dir, args.log_level)
    out_txt = os.path.join(args.out_dir, "track.txt")

    # 1) 初始化 YOLO（本地权重）
    detector = YOLOv8Detector(model_path=args.yolo_weights)
    logger.info(f"YOLO weights = {args.yolo_weights}")

    # 2) 根据配置选择模型
    tracker = None

    if args.use_motion_mamba and args.use_app_mamba:
        tracker = ByteTracker(
            high_conf_thresh=args.high_conf,
            low_conf_thresh=args.low_conf,
            iou_high_thresh=args.iou_high,
            iou_low_thresh=args.iou_low,
            max_age=args.max_age,
            appearance_weight=args.appearance_weight,
            min_hits=args.min_hits,
            mamba_weights=args.mamba_weights,
            app_mamba_weights=args.app_mamba_weights,
            app_window=args.app_window,
            app_mamba_cpu=args.app_mamba_cpu,
            app_cos_gate=args.app_cos_gate,
        )
        logger.info("Using MotionMamba + AppMamba")
    
    elif args.use_motion_mamba:
        tracker = ByteTracker(
            high_conf_thresh=args.high_conf,
            low_conf_thresh=args.low_conf,
            iou_high_thresh=args.iou_high,
            iou_low_thresh=args.iou_low,
            max_age=args.max_age,
            appearance_weight=args.appearance_weight,
            min_hits=args.min_hits,
            mamba_weights=args.mamba_weights,
        )
        logger.info("Using MotionMamba only")
    
    elif args.use_app_mamba:
        tracker = ByteTracker(
            high_conf_thresh=args.high_conf,
            low_conf_thresh=args.low_conf,
            iou_high_thresh=args.iou_high,
            iou_low_thresh=args.iou_low,
            max_age=args.max_age,
            appearance_weight=args.appearance_weight,
            min_hits=args.min_hits,
            app_mamba_weights=args.app_mamba_weights,
            app_window=args.app_window,
            app_mamba_cpu=args.app_mamba_cpu,
            app_cos_gate=args.app_cos_gate,
        )
        logger.info("Using AppMamba only")
    
    else:
        tracker = ByteTracker(
            high_conf_thresh=args.high_conf,
            low_conf_thresh=args.low_conf,
            iou_high_thresh=args.iou_high,
            iou_low_thresh=args.iou_low,
            max_age=args.max_age,
            appearance_weight=args.appearance_weight,
            min_hits=args.min_hits,
        )
        logger.info("Using standard ByteTrack")

    frame_paths = list_frames(args.seq_dir)
    results = []
    frame_id = 0

    dbg_path = os.path.join(args.out_dir, "debug.jsonl") if args.debug_jsonl else None
    dbg_f = open(dbg_path, "w", encoding="utf-8") if args.debug_jsonl else None

    logger.info(f"seq_dir = {args.seq_dir}, frames = {len(frame_paths)}")
    logger.info(f"Writing logs to {os.path.join(args.out_dir, 'run.log')}"
                + (f", debug JSONL to {dbg_path}" if dbg_path else ""))

    for img_path in tqdm(frame_paths, desc=f"Eval {os.path.basename(args.seq_dir)}"):
        frame_id += 1
        frame = cv2.imread(img_path)
        if frame is None:
            logging.warning(f"[WARN] read fail: {img_path}")
            continue

        bboxes_xyxy, scores, class_ids = detector.detect_imgfile(
            img_path,
            conf_threshold=args.det_conf,   # ← 用 args.det_conf
            classes_to_detect=None,
        )

        tracks = tracker.update(
            bboxes_xyxy,
            scores,
            class_ids,
            frame_shape=frame.shape,
            frame=frame,
        )

        # 统计与日志
        if frame_id % args.log_every == 0 or frame_id <= 3:
            s = tracker.last_stats or {}
            logging.getLogger("tracker").info(
                f"[f{frame_id}] dets(high/low)={s.get('n_det_high',0)}/{s.get('n_det_low',0)} "
                f"matched(high/low)={s.get('matched_high',0)}/{s.get('matched_low',0)} "
                f"new={s.get('new_tracks',0)} conf_out={s.get('confirmed_out',len(tracks))} "
                f"active={s.get('n_active',0)}"
            )
        if dbg_f:
            dbg = tracker.last_stats or {}
            dbg["frame"] = frame_id
            dbg["n_dets"] = int(0 if scores is None else len(scores))
            dbg_f.write(json.dumps(dbg, ensure_ascii=False) + "\n")

        for t in tracks:
            results.append(mot9_line(frame_id, t.track_id, np.asarray(t.bbox, dtype=np.float32)))

        # 可选：分段写盘，便于“运行中就能看到文件在变大”
        if args.flush_every > 0 and (frame_id % args.flush_every == 0):
            with open(out_txt, "w") as f:
                f.writelines(results)
            logging.getLogger("tracker").info(f"[flush] wrote {len(results)} lines so far -> {out_txt}")

    if dbg_f:
        dbg_f.close()

    with open(out_txt, "w") as f:
        f.writelines(results)

    logging.getLogger("tracker").info(f"[DONE] wrote {len(results)} lines -> {out_txt}")
    print("Next: python tools/compute_mot_metrics.py --gt data/splits/fisheye_test/gt/gt.txt "
          f"--res {out_txt} --iou 0.5 --fmt mot1.1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True, type=str, help="MOT 序列目录（包含 img1/ 和 gt/）")
    ap.add_argument("--out_dir", required=True, type=str, help="输出目录")
    # 检测 & 阈值
    ap.add_argument("--yolo_weights", required=True, type=str, help="YOLOv8 权重（本地 .pt）")
    ap.add_argument("--det_conf", type=float, default=0.35)
    ap.add_argument("--high_conf", type=float, default=0.35)
    ap.add_argument("--low_conf", type=float, default=0.05)
    ap.add_argument("--iou_high", type=float, default=0.30)
    ap.add_argument("--iou_low", type=float, default=0.20)
    ap.add_argument("--max_age", type=int, default=90)
    ap.add_argument("--appearance_weight", type=float, default=0.40)
    ap.add_argument("--min_hits", type=int, default=3)
    # 运动 Mamba（不在此处强制加载，仅透传）
    ap.add_argument("--mamba_weights", type=str, default="", help="可选：运动 Mamba 权重路径")
    # 外观 Mamba（可选）
    ap.add_argument("--app_mamba_weights", type=str, default="", help="可选：App-Mamba 权重路径")
    ap.add_argument("--app_window", type=int, default=16)
    ap.add_argument("--app_cos_gate", type=float, default=0.45)
    ap.add_argument("--app_mamba_cpu", action="store_true", help="仅 App-Mamba 用 CPU（规避某些 triton stride 报错）")
    # 日志参数
    ap.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ap.add_argument("--log_every", type=int, default=100, help="每多少帧打印一条汇总日志")
    ap.add_argument("--debug_jsonl", action="store_true", help="把每帧统计写到 debug.jsonl")
    ap.add_argument("--flush_every", type=int, default=0, help="分段写盘间隔；0 表示只在最后写盘")

    # 是否使用 MotionMamba 和 AppMamba
    ap.add_argument("--use_motion_mamba", action="store_true", help="使用 MotionMamba")
    ap.add_argument("--use_app_mamba", action="store_true", help="使用 AppMamba")

    args = ap.parse_args()
    main(args)
