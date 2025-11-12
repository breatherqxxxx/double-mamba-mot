import json, argparse, numpy as np, pathlib

p = argparse.ArgumentParser()
p.add_argument("--exp_dir", required=True, help="实验目录，内含 debug.jsonl（来自 motion 跑法）")
p.add_argument("--mode", choices=["abs","q"], default="q",
               help="abs=固定阈值 t1/t2；q=分位数 q1/q2（推荐更稳）")
p.add_argument("--t1", type=float, default=0.02, help="abs模式：slow/mid 分界")
p.add_argument("--t2", type=float, default=0.06, help="abs模式：mid/fast 分界")
p.add_argument("--q1", type=float, default=0.33, help="q模式：slow 上界分位")
p.add_argument("--q2", type=float, default=0.66, help="q模式：fast 下界分位")
args = p.parse_args()

exp = pathlib.Path(args.exp_dir)
dbg = exp / "debug.jsonl"
assert dbg.exists(), f"debug.jsonl not found: {dbg}"

frames, vrels = [], []
with open(dbg, "r") as f:
    for ln in f:
        try:
            j = json.loads(ln)
            fr = int(j.get("frame", j.get("frame_id", -1)))
            vr = float(j.get("v_rel_mean", float("nan")))
            if fr >= 0 and np.isfinite(vr):
                frames.append(fr); vrels.append(vr)
        except Exception:
            pass

if not frames:
    raise SystemExit("No frames with v_rel_mean found. Run motion with --debug_jsonl first.")

frames = np.array(frames, dtype=int)
vrels = np.array(vrels, dtype=float)

if args.mode == "q":
    t1 = float(np.quantile(vrels, args.q1))
    t2 = float(np.quantile(vrels, args.q2))
else:
    t1, t2 = args.t1, args.t2

slow = frames[vrels <  t1]
mid  = frames[(vrels >= t1) & (vrels < t2)]
fast = frames[vrels >= t2]

out = exp / "buckets"
out.mkdir(parents=True, exist_ok=True)
def dump(name, arr):
    (out / f"{name}.txt").write_text("\n".join(map(str, sorted(arr))) + "\n")
dump("frames_slow", slow)
dump("frames_mid",  mid)
dump("frames_fast", fast)

print(f"[bucket] frames total={len(frames)} | t1={t1:.4f} t2={t2:.4f}")
print(f"[bucket] slow={len(slow)} mid={len(mid)} fast={len(fast)}")
print(f"[bucket] wrote: {out}/frames_slow.txt, frames_mid.txt, frames_fast.txt")

