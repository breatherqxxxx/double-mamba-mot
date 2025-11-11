# tools/peek_yolo_classes.py
import os, sys, argparse, json
import numpy as np
from tqdm import tqdm
import cv2

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)

from src.detector.yolov8_detector import YOLOv8Detector

def list_frames(seq_dir):
    img_dir = os.path.join(seq_dir, "img1")
    fs = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".jpeg",".png"))]
    # 数字优先排序，兜底字典序
    def keyfn(s):
        name = os.path.splitext(s)[0]
        return (len(name), int(name)) if name.isdigit() else (999999, name)
    fs = sorted(fs, key=keyfn)
    return [os.path.join(img_dir, f) for f in fs]

def main(args):
    det = YOLOv8Detector(model_path=args.yolo_weights)
    frames = list_frames(args.seq_dir)
    frames = frames[:args.limit]
    hist = {}
    n_dets = 0
    for p in tqdm(frames, desc="probe"):
        b, s, c = det.detect_imgfile(p, conf_threshold=args.conf, classes_to_detect=None)
        if c is None: continue
        n_dets += len(c)
        for cid in c.tolist():
            hist[cid] = hist.get(cid, 0) + 1
    pairs = sorted(hist.items(), key=lambda x: -x[1])
    print("\n== class histogram (top) ==")
    for k,v in pairs[:20]:
        print(f"class_id={k:>2d} count={v}")
    print(f"\nframes={len(frames)}  total_dets={n_dets}  mean/frm={n_dets/max(1,len(frames)):.2f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--yolo_weights", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()
    main(args)
