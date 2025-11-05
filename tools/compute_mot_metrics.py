# tools/compute_mot_metrics.py
import os
import re
import argparse
import tempfile
import numpy as np
import pandas as pd
import motmetrics as mm

# -------------------- 格式与别名 --------------------
_FMT2NCOLS_CANON = {
    "mot15-2d": 9,           # MOT1.1/MOT15: frame,id,x,y,w,h,conf,xworld,yworld
    "motchallenge-2d": 10,   # MOT16/17/20: frame,id,x,y,w,h,conf,x,y,z
}
_FMT_ALIASES = {
    "mot1.1": "mot15-2d",
    "mot15": "mot15-2d",
    "mot15-2d": "mot15-2d",
    "mot16": "motchallenge-2d",
    "mot17": "motchallenge-2d",
    "mot20": "motchallenge-2d",
    "motchallenge-2d": "motchallenge-2d",
}

def _canon_fmt(fmt: str):
    key = _FMT_ALIASES.get(fmt.strip().lower(), fmt.strip().lower())
    if key not in _FMT2NCOLS_CANON:
        raise ValueError(
            f"Unknown fmt '{fmt}'. Use one of: mot1.1, mot15, mot15-2D, "
            "mot16, mot17, mot20, motchallenge-2D"
        )
    ncols = _FMT2NCOLS_CANON[key]
    mot_fmt = "mot15-2D" if key == "mot15-2d" else "motchallenge-2D"
    return key, mot_fmt, ncols

# -------------------- 规范化输入文件 --------------------
def normalize_mot_file(src_path: str, expected_ncols: int) -> str:
    """
    将各种分隔符/列数异常的标注或结果文件规范为期望列数（用 -1 填充），统一为逗号分隔。
    """
    out_fd, out_path = tempfile.mkstemp(prefix="mot_norm_", suffix=".txt")
    os.close(out_fd)
    bad, total = 0, 0
    with open(src_path, "r", encoding="utf-8", errors="ignore") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            s = s.replace("，", ",").replace("；", ";")
            if "," in s:
                s = s.replace(";", ",").replace("\t", ",")
                parts = re.split(r"\s*,\s*|\s+", s)
            else:
                s = s.replace(";", " ").replace("\t", " ")
                s = re.sub(r"\s+", " ", s)
                parts = s.split(" ")
            parts = [p for p in parts if p != ""]
            try:
                if len(parts) < expected_ncols:
                    parts += ["-1"] * (expected_ncols - len(parts))
                elif len(parts) > expected_ncols:
                    parts = parts[:expected_ncols]
                # 可解析性检查
                _ = [float(x) for x in parts]
                fout.write(",".join(parts) + "\n")
            except Exception:
                bad += 1
                continue
    if bad > 0:
        print(f"[WARN] {src_path}: 跳过 {bad}/{total} 行（非数值或列数异常）")
    return out_path

def _ensure_gt_path_maybe_dir(gt_path: str) -> str:
    """
    允许传目录（例如 seq_dir），自动拼到 gt/gt.txt；或直接传 gt.txt 文件。
    """
    if os.path.isdir(gt_path):
        cand = os.path.join(gt_path, "gt", "gt.txt")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"GT file not found at {cand}")
        return cand
    return gt_path

# -------------------- 兜底路径（不走 loadtxt） --------------------
def _read_as_dataframe_csv(path: str, ncols: int) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, engine="python", sep=",", dtype=float, comment=None)
    # 纠正列数
    if df.shape[1] != ncols:
        if df.shape[1] > ncols:
            df = df.iloc[:, :ncols]
        else:
            for _ in range(ncols - df.shape[1]):
                df[df.shape[1]] = -1.0
    if ncols == 9:
        df.columns = ["FrameId","Id","X","Y","Width","Height","Confidence","Xw","Yw"]
    else:
        df.columns = ["FrameId","Id","X","Y","Width","Height","Confidence","Xc","Yc","Zc"]
    df["FrameId"] = df["FrameId"].astype(int)
    df["Id"] = df["Id"].astype(int)
    df = df.sort_values(["FrameId","Id"]).reset_index(drop=True)
    return df

def _group_by_frame(df: pd.DataFrame):
    g = df.groupby("FrameId", sort=True)
    frames = {}
    for fid, sub in g:
        ids = sub["Id"].to_numpy(dtype=int)
        boxes = sub[["X","Y","Width","Height"]].to_numpy(dtype=float)
        frames[int(fid)] = (ids, boxes)
    return frames  # {frame_id: (ids, boxes)}

def _compute_iou_matrix(gt_boxes: np.ndarray, hyp_boxes: np.ndarray) -> np.ndarray:
    if gt_boxes.size == 0 or hyp_boxes.size == 0:
        return np.zeros((gt_boxes.shape[0], hyp_boxes.shape[0]), dtype=float)
    gi = gt_boxes.copy()
    hi = hyp_boxes.copy()
    gx1, gy1 = gi[:,0], gi[:,1]
    gx2, gy2 = gi[:,0] + gi[:,2], gi[:,1] + gi[:,3]
    hx1, hy1 = hi[:,0], hi[:,1]
    hx2, hy2 = hi[:,0] + hi[:,2], hi[:,1] + hi[:,3]

    inter_x1 = np.maximum(gx1[:,None], hx1[None,:])
    inter_y1 = np.maximum(gy1[:,None], hy1[None,:])
    inter_x2 = np.minimum(gx2[:,None], hx2[None,:])
    inter_y2 = np.minimum(gy2[:,None], hy2[None,:])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    ga = (gx2 - gx1) * (gy2 - gy1)
    ha = (hx2 - hx1) * (hy2 - hy1)
    union = ga[:,None] + ha[None,:] - inter
    iou = np.where(union > 0, inter / union, 0.0)
    return iou

def eval_via_accumulator(gt_df: pd.DataFrame, res_df: pd.DataFrame, iou_thr: float):
    gt_frames = _group_by_frame(gt_df)
    res_frames = _group_by_frame(res_df)
    all_fids = sorted(set(gt_frames.keys()) | set(res_frames.keys()))
    acc = mm.MOTAccumulator(auto_id=True)
    for fid in all_fids:
        gt_ids, gt_boxes = gt_frames.get(fid, (np.array([], dtype=int), np.empty((0,4))))
        hy_ids, hy_boxes = res_frames.get(fid, (np.array([], dtype=int), np.empty((0,4))))
        iou = _compute_iou_matrix(gt_boxes, hy_boxes)
        dist = 1.0 - iou
        dist[iou < iou_thr] = np.nan
        acc.update(oids=gt_ids.tolist(), hids=hy_ids.tolist(), distances=dist)
    return acc

# -------------------- 主流程 --------------------
def main(gt_path: str, res_path: str, iou_thr: float, fmt: str):
    canon_key, mot_fmt, ncols = _canon_fmt(fmt)
    gt_path = _ensure_gt_path_maybe_dir(gt_path)
    if not os.path.isfile(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")
    if not os.path.isfile(res_path):
        raise FileNotFoundError(f"Result file not found: {res_path}")

    norm_gt = normalize_mot_file(gt_path, ncols)
    norm_res = normalize_mot_file(res_path, ncols)

    used_fallback = False
    # A 路：官方读入 + 官方匹配
    try:
        gt = mm.io.loadtxt(norm_gt, fmt=mot_fmt, min_confidence=-1)
        res = mm.io.loadtxt(norm_res, fmt=mot_fmt, min_confidence=-1)
        # motmetrics 1.4.0: compare_to_groundtruth(positional 'iou', distth=...)
        acc = mm.utils.compare_to_groundtruth(gt, res, 'iou', distth=iou_thr)
    except Exception as e:
        print(f"[WARN] motmetrics.loadtxt 失败，切换兜底评估路径。原因：{e.__class__.__name__}: {e}")
        gt_df = _read_as_dataframe_csv(norm_gt, ncols)
        res_df = _read_as_dataframe_csv(norm_res, ncols)
        acc = eval_via_accumulator(gt_df, res_df, iou_thr)
        used_fallback = True

    # 在这里先创建 mh，避免任何路径下未定义
    mh = mm.metrics.create()

    # —— 兼容 1.4.0 的指标名（长名） —— #
    preferred_metrics = [
        "idf1", "idp", "idr",
        "mota", "motp",
        "recall", "precision",
        "num_switches",
        "num_false_positives",  # FP
        "num_misses",           # FN
        "num_objects",          # GT
        "num_predictions",      # Pred
    ]
    available = set(mh.metrics.keys())
    metrics = [m for m in preferred_metrics if m in available]

    summary = mh.compute(acc, metrics=metrics, name="MambaTracker")

    # 美化展示
    fmt_map = mh.formatters.copy()
    for k in ["idf1", "idp", "idr", "recall", "precision", "mota"]:
        if k in summary.columns:
            fmt_map[k] = lambda v: f"{(v*100):.2f}%" if v is not None else "n/a"
    if "motp" in summary.columns:
        fmt_map["motp"] = lambda v: f"{v:.3f}" if v is not None else "n/a"

    name_map = {
        "idf1": "IDF1", "idp": "IDP", "idr": "IDR",
        "mota": "MOTA", "motp": "MOTP",
        "num_switches": "IDSW",
        "num_false_positives": "FP",
        "num_misses": "FN",
        "num_objects": "GT",
        "num_predictions": "Pred",
        "recall": "Recall",
        "precision": "Precision",
    }

    print("\n=== MOT Metrics (IoU = {:.2f}, fmt = {}, path = {}) ===".format(
        iou_thr, mot_fmt, "fallback" if used_fallback else "official"))
    print(mm.io.render_summary(
        summary,
        formatters=fmt_map,
        namemap={k: name_map.get(k, k) for k in summary.columns}
    ))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="Path to GT file or sequence dir.")
    ap.add_argument("--res", required=True, help="Path to result track.txt.")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold.")
    ap.add_argument("--fmt", type=str, default="mot1.1",
                    help="mot1.1/mot15-2D（9列）或 mot16/mot17/mot20/motchallenge-2D（10列），大小写不敏感")
    args = ap.parse_args()
    main(args.gt, args.res, args.iou, args.fmt)
