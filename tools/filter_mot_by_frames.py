# tools/filter_mot_by_frames.py
import argparse, re, os

def load_gray_frames(log_path):
    pat = re.compile(r"GRAY_FRAME\s+(\d+)")
    frames = set()
    with open(log_path, "r") as f:
        for line in f:
            m = pat.search(line)
            if m: frames.add(int(m.group(1)))
    return frames

def filter_mot_txt(src_txt, dst_txt, frames):
    os.makedirs(os.path.dirname(dst_txt), exist_ok=True)
    keep = 0
    with open(src_txt, "r") as fin, open(dst_txt, "w") as fout:
        for line in fin:
            ls = line.strip().split(",")
            if len(ls) < 7: continue
            try:
                f = int(float(ls[0]))
            except: 
                continue
            if f in frames:
                fout.write(line)
                keep += 1
    print(f"[filter] {src_txt} -> {dst_txt}, kept {keep} lines")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gray_log", required=True, help="gray_frames.log from eval run")
    ap.add_argument("--gt", required=True, help="path to GT gt.txt")
    ap.add_argument("--pred", required=True, help="path to pred track.txt")
    ap.add_argument("--out_gt", required=True, help="output filtered gt")
    ap.add_argument("--out_pred", required=True, help="output filtered pred")
    args = ap.parse_args()

    frames = load_gray_frames(args.gray_log)
    if not frames:
        print("[filter] No gray frames found; nothing to slice.")
        exit(0)

    filter_mot_txt(args.gt, args.out_gt, frames)
    filter_mot_txt(args.pred, args.out_pred, frames)
