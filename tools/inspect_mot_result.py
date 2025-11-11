# tools/inspect_mot_result.py
import argparse, os, csv
from collections import Counter, defaultdict

def read_mot_file(path):
    rows, bad_rows, frames, tids = [], [], set(), Counter()
    if not os.path.isfile(path):
        return [], [], set(), Counter(), f"[ERR] file not found: {path}"
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for ln, s in enumerate(f, 1):
            s = s.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(";", ",").split(",")
            if len(parts) < 6:
                bad_rows.append((ln, s, "cols<6"))
                continue
            try:
                fr = int(float(parts[0])); tid = int(float(parts[1]))
                x  = float(parts[2]); y = float(parts[3])
                w  = float(parts[4]); h = float(parts[5])
            except Exception:
                bad_rows.append((ln, s, "parse-float"))
                continue
            rows.append((fr, tid, x, y, w, h))
            frames.add(fr)
            tids[tid] += 1
            if w <= 0 or h <= 0:
                bad_rows.append((ln, s, "non-positive-wh"))
    return rows, bad_rows, frames, tids, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt",  required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    gt_rows, gt_bad, gt_frames, gt_tids, err = read_mot_file(args.gt)
    if err: print(err); return
    res_rows, res_bad, res_frames, res_tids, err2 = read_mot_file(args.res)
    if err2: print(err2); return

    def span(fs): 
        return (min(fs), max(fs), len(fs)) if fs else (None, None, 0)

    print("== GT ==")
    print(f" rows={len(gt_rows)} bad={len(gt_bad)} frames_span={span(gt_frames)} tids={len(gt_tids)}")
    print("== RES ==")
    print(f" rows={len(res_rows)} bad={len(res_bad)} frames_span={span(res_frames)} tids={len(res_tids)}")

    if len(res_rows) == 0:
        print("[ALERT] result rows = 0  →  tracker 没有输出任何轨迹（或全部无效）。")
    else:
        # 检查帧号是否落在 GT 范围
        gt_lo, gt_hi, _ = span(gt_frames)
        out_of_range = [r for r in res_rows if not (gt_lo <= r[0] <= gt_hi)]
        print(f" out_of_range_frames={len(out_of_range)} (gt span: {gt_lo}-{gt_hi})")

    # 打印样例
    print("\n-- RES head --")
    for r in res_rows[:args.show]:
        print(r)
    print("-- RES tail --")
    for r in res_rows[-args.show:]:
        print(r)

    if res_bad:
        print("\n-- RES bad rows (up to 10) --")
        for ln, s, why in res_bad[:10]:
            print(f"[{ln}] {why}: {s}")

if __name__ == "__main__":
    main()
