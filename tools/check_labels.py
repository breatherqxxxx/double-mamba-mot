#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 检测标签体检脚本（适配 Ultralytics 数据结构）
- 自动从 --data <yaml> 解析 train/val/test 的 images 目录，并推断对应 labels 目录
- 校验项：
  1) 丢失/孤儿：image 无 label；label 无 image
  2) 行格式：列数不是 5 的倍数；class 不是整数；坐标不能解析
  3) 取值范围：x,y,w,h 不在 [0,1]；w/h <= 0
  4) 异常尺度：极小框（--tiny-thresh，默认面积占比 < 1e-4）；极端长宽比（--ar-max，默认 20）
  5) 重复框：同类 IoU > --dup-iou（默认 0.95）
- 产物：
  out_dir/
    anomalies.csv         # 所有异常逐行记录
    class_freq.csv        # 类别频次统计
    per_image_stats.csv   # 每图目标数、异常数等
    summary.txt           # 汇总
    vis_samples/          # （可选）抽样画框可视化
用法示例：
  python tools/check_labels.py --data data/fisheye.yaml --out runs_fisheye/labelcheck_20251031 --visualize 200
"""
import argparse, csv, glob, json, math, os, random, sys
from pathlib import Path
from collections import Counter, defaultdict

def load_yaml(p):
    try:
        import yaml
    except Exception as e:
        print("⚠️ 未安装 PyYAML：conda/pip 安装后可自动解析 --data。也可手动传 --images/--labels。", file=sys.stderr)
        raise e
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

IMG_EXTS = (".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp")

def _as_list(x):
    if x is None: return []
    if isinstance(x, (list,tuple)): return list(x)
    return [x]

def expand_images(entry):
    """entry 可是目录/单个文件/包含图片路径的txt清单"""
    entry = Path(entry)
    if entry.is_dir():
        return [str(p) for p in entry.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if entry.is_file():
        if entry.suffix.lower()==".txt":
            lines = [l.strip() for l in open(entry, "r", encoding="utf-8", errors="ignore") if l.strip()]
            return lines
        elif entry.suffix.lower() in IMG_EXTS:
            return [str(entry)]
    return []

def guess_label_path(img_path):
    p = Path(img_path)
    # 规则：images → labels；扩展名 → .txt
    parts = list(p.parts)
    for i, seg in enumerate(parts):
        if seg.lower()=="images":
            parts[i] = "labels"
            break
    else:
        # 未找到 images 目录，默认与图片同级的 labels/ 同名txt
        return str(p.with_suffix(".txt"))
    return str(Path(*parts).with_suffix(".txt"))

def parse_yolo_txt(txt_path):
    """返回：list[(cls, x, y, w, h)]，以及错误计数"""
    records, errors = [], []
    try:
        lines = open(txt_path, "r", encoding="utf-8", errors="ignore").read().strip().splitlines()
    except Exception as e:
        errors.append(("file_read_error", str(e)))
        return records, errors
    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        toks = line.strip().split()
        if len(toks) < 5 or len(toks) % 5 != 0:
            errors.append(("bad_cols", f"line={ln}, cols={len(toks)}"))
            continue
        # 可能一行多框（极少数数据这样写），每5列为一框
        for k in range(0, len(toks), 5):
            chunk = toks[k:k+5]
            try:
                cls = float(chunk[0])
                # class 应为整数（允许 0.0 形式）
                if abs(cls - int(cls)) > 1e-6:
                    errors.append(("cls_not_int", f"line={ln}, val={cls}"))
                    continue
                cls = int(cls)
                x, y, w, h = map(float, chunk[1:5])
            except Exception as e:
                errors.append(("parse_float", f"line={ln}, err={e}"))
                continue
            records.append((cls, x, y, w, h))
    return records, errors

def box_iou_xywh(a, b):
    # a,b: (x,y,w,h) normalized, center-based
    ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2
    ax2, ay2 = a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2
    bx2, by2 = b[0]+b[2]/2, b[1]+b[3]/2
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    ua = a[2]*a[3] + b[2]*b[3] - inter + 1e-12
    return inter / ua

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, help="Ultralytics YAML（含 train/val/test）")
    ap.add_argument("--images", nargs="*", help="手动指定 images 路径（可多项/目录/清单txt/单图）")
    ap.add_argument("--labels", nargs="*", help="手动指定 labels 目录（可多项），若缺省则按 images 路径推断")
    ap.add_argument("--out", type=str, required=True, help="输出目录")
    ap.add_argument("--nc", type=int, default=None, help="类别数（校验 cls 范围用；若未给且 YAML 无 names，则不做范围校验）")
    ap.add_argument("--tiny-thresh", type=float, default=1e-4, help="极小框面积阈值（归一化 w*h）")
    ap.add_argument("--ar-max", type=float, default=20.0, help="最大长宽比（max(w/h, h/w)）")
    ap.add_argument("--dup-iou", type=float, default=0.95, help="同类框重复判断 IoU 阈值")
    ap.add_argument("--visualize", type=int, default=0, help="抽样可视化张数（保存到 out/vis_samples）")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    splits = {}  # name -> list of image paths
    label_roots = _as_list(args.labels)

    names = None
    if args.data:
        y = load_yaml(args.data)
        for k in ("train","val","test"):
            if k in y and y[k] is not None:
                ims = []
                for entry in _as_list(y[k]):
                    ims += expand_images(entry)
                if ims:
                    splits[k] = ims
        # 尝试获得 nc/names
        if names is None and isinstance(y.get("names"), (list, tuple)):
            names = list(y["names"])
            if args.nc is None:
                args.nc = len(names)
        if args.nc is None and isinstance(y.get("nc"), int):
            args.nc = y["nc"]

    if not splits and args.images:
        ims = []
        for entry in _as_list(args.images):
            ims += expand_images(entry)
        if ims: splits["custom"] = ims

    if not splits:
        print("❌ 未找到任何图片。请传 --data 或 --images。", file=sys.stderr)
        sys.exit(2)

    # 输出文件
    f_anom = open(out_dir/"anomalies.csv","w",newline="",encoding="utf-8")
    w_anom = csv.writer(f_anom)
    w_anom.writerow(["split","image","label","issue","detail"])

    f_cls = open(out_dir/"class_freq.csv","w",newline="",encoding="utf-8")
    w_cls = csv.writer(f_cls); w_cls.writerow(["class_id","class_name","count"])

    f_perimg = open(out_dir/"per_image_stats.csv","w",newline="",encoding="utf-8")
    w_perimg = csv.writer(f_perimg)
    w_perimg.writerow(["split","image","label","n_objs","n_errors","n_tiny","n_out_of_range","n_bad_ar","n_dups"])

    total = 0
    glob_classes = Counter()
    summary = defaultdict(int)

    # 可视化
    vis_dir = out_dir/"vis_samples"
    if args.visualize > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)
        try:
            import cv2
        except Exception:
            print("⚠️ 未安装/可用 OpenCV，忽略 --visualize", file=sys.stderr)
            args.visualize = 0

    for split, img_list in splits.items():
        img_set = set(img_list)
        # 反查孤儿 label：以 images 根替换为 labels 根
        # 遍历所有 image
        for img_path in img_list:
            total += 1
            label_path = None
            if label_roots:
                # 若给了 labels 根，则优先尝试这些根：<labels_root>/.../<filename>.txt
                # 通过把 images 根片段替换为 labels 根不够稳，保持通用：默认 guess + 存在性校验
                cand = guess_label_path(img_path)
                if Path(cand).exists():
                    label_path = cand
                else:
                    # 回退：尝试所有 labels 根拼接同名 txt
                    base = Path(img_path).stem + ".txt"
                    for lr in label_roots:
                        cand2 = str(Path(lr)/base)
                        if Path(cand2).exists():
                            label_path = cand2; break
            else:
                label_path = guess_label_path(img_path)

            n_err = n_tiny = n_oor = n_ar = n_dup = 0
            n_objs = 0
            records = []

            if not label_path or not Path(label_path).exists():
                w_anom.writerow([split, img_path, label_path or "", "label_missing", "image has no label txt"])
                summary["label_missing"] += 1
                w_perimg.writerow([split, img_path, label_path or "", 0, 1,0,0,0,0])
                continue

            recs, errs = parse_yolo_txt(label_path)
            n_err += len(errs)
            for t, detail in errs:
                w_anom.writerow([split, img_path, label_path, t, detail])
                summary[t] += 1

            # 值域与几何检查
            valids = []
            for (cls, x, y, w, h) in recs:
                n_objs += 1
                # cls 范围
                if args.nc is not None and not (0 <= cls < args.nc):
                    n_err += 1
                    w_anom.writerow([split, img_path, label_path, "cls_out_of_range", f"cls={cls}, nc={args.nc}"])
                    summary["cls_out_of_range"] += 1
                    continue
                # 范围与正性
                bad = False
                for k, v in zip(("x","y","w","h"), (x,y,w,h)):
                    if not (0.0 <= v <= 1.0):
                        n_oor += 1; bad = True
                if w <= 0 or h <= 0:
                    n_oor += 1; bad = True
                area = w*h
                ar = max(w/h, h/w) if w>0 and h>0 else float("inf")
                if area < args.tiny_thresh:
                    n_tiny += 1
                if ar > args.ar_max:
                    n_ar += 1
                if not bad:
                    valids.append((cls, x, y, w, h))
                    glob_classes[cls] += 1
            # 重复（同类两两 IOU）
            for i in range(len(valids)):
                for j in range(i+1, len(valids)):
                    (c1, x1,y1,w1,h1) = valids[i]
                    (c2, x2,y2,w2,h2) = valids[j]
                    if c1!=c2: continue
                    iou = box_iou_xywh((x1,y1,w1,h1),(x2,y2,w2,h2))
                    if iou >= args.dup_iou:
                        n_dup += 1
                        w_anom.writerow([split, img_path, label_path, "dup_box", f"cls={c1}, iou={iou:.3f}"])
                        summary["dup_box"] += 1

            summary["images_seen"] += 1
            summary["labels_seen"] += 1
            summary["objects_seen"] += n_objs
            summary["errors"] += n_err
            summary["tiny_boxes"] += n_tiny
            summary["out_of_range"] += n_oor
            summary["bad_ar"] += n_ar

            w_perimg.writerow([split, img_path, label_path, n_objs, n_err, n_tiny, n_oor, n_ar, n_dup])

        # 孤儿 label（有 txt 无图）
        # 推断 labels 根：从任一图像猜测一条路径，向上找 "labels"
        label_dirs = set()
        for img_path in img_list:
            cand = Path(guess_label_path(img_path)).parent
            if cand.exists(): label_dirs.add(str(cand))
        for lr in (label_roots or []):
            if Path(lr).exists(): label_dirs.add(str(Path(lr)))

        for lr in label_dirs:
            for txt in Path(lr).rglob("*.txt"):
                # 反推对应 image
                ip = None
                parts = list(txt.parts)
                for i, seg in enumerate(parts):
                    if seg.lower()=="labels":
                        parts[i] = "images"
                        break
                ip = Path(*parts).with_suffix(".jpg")
                if not ip.exists():
                    # 再试其它常见扩展
                    found = False
                    for ext in IMG_EXTS:
                        alt = ip.with_suffix(ext)
                        if alt.exists(): found=True; break
                    if not found:
                        w_anom.writerow([split, "", str(txt), "orphan_label", "label has no matching image"])
                        summary["orphan_label"] += 1

    # 输出类别频次
    if names is None: names = []
    for cid, cnt in sorted(glob_classes.items()):
        cname = names[cid] if 0 <= cid < len(names) else ""
        w_cls.writerow([cid, cname, cnt])

    f_anom.close(); f_cls.close(); f_perimg.close()

    # 汇总
    with open(out_dir/"summary.txt","w",encoding="utf-8") as f:
        f.write("\n".join([
            "==== Label Check Summary ====",
            f"images_seen     : {summary['images_seen']}",
            f"labels_seen     : {summary['labels_seen']}",
            f"objects_seen    : {summary['objects_seen']}",
            f"errors          : {summary['errors']}",
            f"label_missing   : {summary.get('label_missing',0)}",
            f"orphan_label    : {summary.get('orphan_label',0)}",
            f"cls_out_of_range: {summary.get('cls_out_of_range',0)}",
            f"out_of_range    : {summary.get('out_of_range',0)}",
            f"tiny_boxes      : {summary.get('tiny_boxes',0)} (thresh={args.tiny_thresh})",
            f"bad_ar          : {summary.get('bad_ar',0)} (ar_max={args.ar_max})",
            f"dup_box         : {summary.get('dup_box',0)} (dup_iou>={args.dup_iou})",
            ""
        ]))

    # 可视化（抽样）
    if args.visualize > 0:
        try:
            import cv2
            print(f"开始可视化抽样 {args.visualize} 张到 {vis_dir} ...")
            # 简单策略：从 per_image_stats 里按异常优先抽样
            rows = list(csv.reader(open(out_dir/"per_image_stats.csv","r",encoding="utf-8")))
            hdr, rows = rows[0], rows[1:]
            rows.sort(key=lambda r: (int(r[4]) + int(r[5]) + int(r[6]) + int(r[7]) + int(r[8])), reverse=True)
            pick = rows[:args.visualize]
            for r in pick:
                split, img_path, label_path = r[0], r[1], r[2]
                if not (img_path and label_path and Path(img_path).exists() and Path(label_path).exists()):
                    continue
                im = cv2.imread(img_path)
                if im is None: continue
                recs, _ = parse_yolo_txt(label_path)
                H,W = im.shape[:2]
                for (cls,x,y,w,h) in recs:
                    x1 = int((x - w/2)*W); y1 = int((y - h/2)*H)
                    x2 = int((x + w/2)*W); y2 = int((y + h/2)*H)
                    cv2.rectangle(im, (max(0,x1),max(0,y1)), (min(W-1,x2),min(H-1,y2)), (0,255,255), 2)
                    cv2.putText(im, str(cls), (max(0,x1), max(0,y1-3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                outp = vis_dir/(Path(img_path).stem + "_viz.jpg")
                cv2.imwrite(str(outp), im)
            print("可视化完成 ✅")
        except Exception as e:
            print(f"⚠️ 可视化失败：{e}", file=sys.stderr)

    print("完成。结果见：", out_dir)

if __name__ == "__main__":
    main()
