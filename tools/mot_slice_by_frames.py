# tools/mot_slice_by_frames.py
# 使用帧列表（txt 每行一个 frame_id）裁切 GT 与预测（MOT 1.1）
import argparse, os

def load_frames(p):
    S=set()
    with open(p,'r') as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            if ln.startswith('#'): continue
            try: S.add(int(ln))
            except: pass
    return S

def filter_mot(in_path, out_path, keep_frames):
    kept=0
    with open(in_path,'r') as f, open(out_path,'w') as w:
        for ln in f:
            if not ln.strip(): continue
            sp=ln.split(',')
            try:
                fr=int(sp[0])
            except:
                continue
            if fr in keep_frames:
                w.write(ln)
                kept+=1
    return kept

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="txt: one frame_id per line")
    ap.add_argument("--gt_in", required=True)
    ap.add_argument("--pred_in", required=True)
    ap.add_argument("--gt_out", required=True)
    ap.add_argument("--pred_out", required=True)
    args=ap.parse_args()

    frames=load_frames(args.frames)
    os.makedirs(os.path.dirname(args.gt_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.pred_out), exist_ok=True)

    k1=filter_mot(args.gt_in, args.gt_out, frames)
    k2=filter_mot(args.pred_in, args.pred_out, frames)
    print(f"[slice] frames={len(frames)} kept: gt={k1}, pred={k2}")
    print("Next:")
    print(f"python tools/compute_mot_metrics.py --gt {args.gt_out} --res {args.pred_out} --iou 0.5 --fmt mot1.1")
