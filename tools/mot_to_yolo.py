# tools/mot_to_yolo.py
import os, sys, cv2, argparse
from pathlib import Path
from collections import defaultdict

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_seq", type=str, required=True,
                    help="MOT风格序列根目录，如 data/splits/fisheye_train 或 fisheye_val")
    ap.add_argument("--dst_root", type=str, default="data/datasets/fisheye_yolo",
                    help="输出YOLO数据集根目录")
    ap.add_argument("--subset", type=str, choices=["train","val"], required=True,
                    help="写到 images/<subset>, labels/<subset>")
    ap.add_argument("--min_wh", type=int, default=4, help="最小宽/高像素，小于则丢弃该标注")
    return ap.parse_args()

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def load_gt(gt_fp):
    ann = defaultdict(list)
    with open(gt_fp, "r") as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith("#"): 
                continue
            # MOT1.1/15: frame,id,x,y,w,h,conf,class,vis
            parts = line.split(",")
            if len(parts) < 6: 
                continue
            fid = int(float(parts[0])); tid = int(float(parts[1]))
            x = float(parts[2]); y = float(parts[3])
            w = float(parts[4]); h = float(parts[5])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else 1
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            # 只要person（MOT通用为1），你也可放宽
            if cls != 1: 
                continue
            ann[fid].append([x,y,w,h,conf,tid,vis])
    return ann

def main():
    args = parse_args()
    seq = Path(args.src_seq)
    img_dir = seq/"img1"
    gt_fp = seq/"gt"/"gt.txt"
    assert img_dir.exists(), f"{img_dir} not found"
    assert gt_fp.exists(), f"{gt_fp} not found"

    # 输出目录
    dst_images = Path(args.dst_root)/"images"/args.subset
    dst_labels = Path(args.dst_root)/"labels"/args.subset
    ensure_dir(dst_images); ensure_dir(dst_labels)

    # 建立 frame_id -> 文件名 的映射（按数字名解析）
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in [".jpg",".jpeg",".png"]])
    def num_from_name(p):
        stem = p.stem
        digits = ''.join([c for c in stem if c.isdigit()])
        return int(digits) if digits else None
    mapping = {}
    for p in img_paths:
        n = num_from_name(p)
        if n is not None:
            mapping[n] = p

    gt = load_gt(str(gt_fp))
    copied = set()
    keep_frames = 0; keep_boxes = 0; drop_boxes = 0

    for fid, boxes in gt.items():
        if fid not in mapping:
            continue
        img_src = mapping[fid]
        img = cv2.imread(str(img_src))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 拷贝图片到YOLO目录（仅拷贝一次）
        dst_img = dst_images / img_src.name
        if img_src.name not in copied:
            cv2.imwrite(str(dst_img), img)
            copied.add(img_src.name)

        # 写 label 文件
        dst_lbl = dst_labels / f"{img_src.stem}.txt"
        lines = []
        for x,y,ww,hh,conf,tid,vis in boxes:
            # 边界修正
            x = max(0.0, min(x, w-1))
            y = max(0.0, min(y, h-1))
            ww = max(0.0, min(ww, w - x))
            hh = max(0.0, min(hh, h - y))
            if ww < args.min_wh or hh < args.min_wh:
                drop_boxes += 1; continue

            # 转 YOLO: (cx,cy,w,h) / (W,H)
            cx = (x + ww/2.0) / w
            cy = (y + hh/2.0) / h
            nw = ww / w
            nh = hh / h
            # YOLO类别：person=0
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if lines:
            with open(dst_lbl,"w") as f:
                f.write("\n".join(lines))
            keep_frames += 1
            keep_boxes += len(lines)

    print(f"[DONE] frames with labels: {keep_frames}, kept boxes: {keep_boxes}, dropped (too small) {drop_boxes}")
    print(f"images -> {dst_images}\nlabels -> {dst_labels}")

if __name__ == "__main__":
    main()
