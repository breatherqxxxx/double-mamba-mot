# tools/yolo_sanity_check.py
import os, sys, argparse, numpy as np, cv2
from tqdm import tqdm

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from src.detector.yolov8_detector import YOLOv8Detector

def list_frames(seq_dir):
    img_dir = os.path.join(seq_dir, "img1")
    fs = sorted([f for f in os.listdir(img_dir)
                 if f.lower().endswith((".jpg",".jpeg",".png"))])
    return [os.path.join(img_dir, f) for f in fs]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--yolo_weights", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    det = YOLOv8Detector(model_path=args.yolo_weights)
    frames = list_frames(args.seq_dir)[:args.limit]

    n0 = 0
    scores_all = []
    per_frame_counts = []
    for p in tqdm(frames, desc="YOLO probe"):
        b, s, c = det.detect_imgfile(p, conf_threshold=args.conf, classes_to_detect=None)
        k = 0 if b is None else len(b)
        per_frame_counts.append(k)
        if k == 0: n0 += 1
        if k > 0: scores_all.append(s)

    print("\n== YOLO summary ==")
    print(f"frames={len(frames)}  zero_dets_frames={n0} ({n0/len(frames):.1%})")
    if scores_all:
        sc = np.concatenate(scores_all)
        q = np.quantile(sc, [0, .1, .5, .9, 1.0])
        print(f"score quantiles: min={q[0]:.3f}  p10={q[1]:.3f}  p50={q[2]:.3f}  p90={q[3]:.3f}  max={q[4]:.3f}")
        print(f"mean detections / frame = {np.mean(per_frame_counts):.2f}")
    else:
        print("no detections at all (check weights path / --conf too high / wrong classes).")

if __name__ == "__main__":
    main()
