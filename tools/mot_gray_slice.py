# -*- coding: utf-8 -*-
"""
生成“灰区/冲突域”切片的 GT 与预测文件，并给出后续评估命令。
使用条件：你的实验目录内已有 track.txt 与 debug.jsonl（运行时带 --debug_jsonl）
"""
import os, argparse, json

def load_gray_frames(debug_path, alpha_min=0.0, min_unmatched_high=1, require_app=True):
    """
    从 debug.jsonl 里筛“灰区”帧：
      - require_app: use_app > 0
      - alpha >= alpha_min
      - (n_det_high - matched_high) >= min_unmatched_high  （说明仍有高分未配上，存在冲突/遮挡）
    返回：set(frames)
    """
    frames = set()
    with open(debug_path, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                j = json.loads(ln)
            except Exception:
                continue
            st = j.get("stats", j)
            use_app = float(st.get("use_app", 0.0))
            alpha = float(st.get("alpha", 0.0))
            n_det_high = int(st.get("n_det_high", 0))
            matched_high = int(st.get("matched_high", 0))
            frame = int(j.get("frame", j.get("frame_id", -1)))

            if frame < 0:
                continue
            if require_app and use_app <= 0:
                continue
            if alpha < alpha_min:
                continue
            if (n_det_high - matched_high) < min_unmatched_high:
                continue
            frames.add(frame)
    return frames

def filter_mot_by_frames(in_txt, out_txt, frames):
    """
    过滤 MOT 格式文本（frame_id 在第 1 列）到 out_txt
    """
    keep = 0
    with open(in_txt, 'r') as fin, open(out_txt, 'w') as fout:
        for ln in fin:
            ln_stripped = ln.strip()
            if not ln_stripped:
                continue
            # 有些 GT/Pred 可能带注释行（如 % 或 #），此处直接忽略
            if ln_stripped[0] in ['#', '%']:
                continue
            parts = ln_stripped.split(',')
            try:
                f_id = int(parts[0])
            except Exception:
                # 不可解析行：跳过
                continue
            if f_id in frames:
                fout.write(ln_stripped + '\n')
                keep += 1
    return keep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True, help="实验目录（含 track.txt 与 debug.jsonl）")
    ap.add_argument("--seq_dir", default="", help="序列目录（含 gt/gt.txt）。若不提供，则必须显式传 --gt")
    ap.add_argument("--gt", default="", help="GT 文件路径（优先于 --seq_dir）")
    ap.add_argument("--debug_name", default="debug.jsonl", help="debug 文件名")
    ap.add_argument("--pred_name", default="track.txt", help="预测文件名")
    ap.add_argument("--out_tag", default="gray", help="输出切片标记（会生成 track_{tag}.txt / gt_{tag}.txt / {tag}_frames.txt）")

    # 灰区判定参数
    ap.add_argument("--alpha_min", type=float, default=0.0, help="要求 alpha >= 该值")
    ap.add_argument("--min_unmatched_high", type=int, default=1, help="要求 (n_det_high - matched_high) >= 该值")
    ap.add_argument("--no_require_app", action="store_true", help="不强制 use_app>0")

    args = ap.parse_args()

    exp = args.exp_dir
    pred_path = os.path.join(exp, args.pred_name)
    debug_path = os.path.join(exp, args.debug_name)

    if not os.path.isfile(pred_path):
        raise FileNotFoundError(f"预测文件不存在: {pred_path}")
    if not os.path.isfile(debug_path):
        raise FileNotFoundError(f"debug 文件不存在: {debug_path}（运行时要带 --debug_jsonl）")

    if args.gt:
        gt_path = args.gt
    else:
        if not args.seq_dir:
            raise ValueError("未提供 --gt，需提供 --seq_dir 以推断 GT 路径。")
        gt_path = os.path.join(args.seq_dir, "gt", "gt.txt")

    if not os.path.isfile(gt_path):
        raise FileNotFoundError(f"GT 文件不存在: {gt_path}")

    # 1) 取灰区帧
    frames = load_gray_frames(
        debug_path,
        alpha_min=args.alpha_min,
        min_unmatched_high=args.min_unmatched_high,
        require_app=not args.no_require_app
    )
    frames_txt = os.path.join(exp, f"{args.out_tag}_frames.txt")
    with open(frames_txt, "w") as fw:
        for f in sorted(frames):
            fw.write(str(f) + "\n")

    # 2) 过滤 GT/Pred
    out_pred = os.path.join(exp, f"track_{args.out_tag}.txt")
    out_gt = os.path.join(exp, f"gt_{args.out_tag}.txt")
    kept_pred = filter_mot_by_frames(pred_path, out_pred, frames)
    kept_gt = filter_mot_by_frames(gt_path, out_gt, frames)

    print(f"[gray] frames={len(frames)} -> {frames_txt}")
    print(f"[gray] pred kept lines: {kept_pred} -> {out_pred}")
    print(f"[gray] gt   kept lines: {kept_gt} -> {out_gt}")
    print()
    print("Next:")
    print(f"python tools/compute_mot_metrics.py --gt {out_gt} --res {out_pred} --iou 0.5 --fmt mot1.1")

if __name__ == "__main__":
    main()
