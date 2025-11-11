# tools/inspect_reid_ckpt.py
import argparse, re
import torch
from collections import Counter, defaultdict

def load_state(ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if not isinstance(sd, dict):
        raise TypeError("Checkpoint is not a dict or does not contain 'state_dict'.")
    # 只要 tensor
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    return sd

def strip_prefix(k):
    # 去掉最常见的外层壳
    for p in ["module.", "model."]:
        if k.startswith(p):
            return k[len(p):]
    return k

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to .pth")
    ap.add_argument("--show", type=int, default=30, help="show first N keys")
    args = ap.parse_args()

    sd = load_state(args.ckpt)
    keys = [strip_prefix(k) for k in sd.keys()]
    print(f"[info] total tensor keys: {len(keys)}")

    # 顶层前缀统计
    top1 = [k.split(".", 1)[0] for k in keys]
    cnt = Counter(top1)
    print("\n[top-level prefix histogram]:")
    for k, v in cnt.most_common():
        print(f"  {k:15s} {v}")

    # 模块存在性粗判
    def any_startswith(prefix):
        return any(k.startswith(prefix) for k in keys)

    patterns = {
        "has_base": any_startswith("base."),
        "has_backbone": any_startswith("backbone."),
        "has_head": any_startswith("head."),
        "has_bnneck": any("bnneck" in k for k in keys),
        "has_clf": any(k.startswith(("clf.","classifier.")) for k in keys),
        "raw_resnet": any(k.startswith(("conv1.","bn1.","layer1.","layer2.","layer3.","layer4.","fc.")) for k in keys),
    }
    print("\n[flags]")
    for k, v in patterns.items():
        print(f"  {k:15s}: {v}")

    # 可能的 BNNeck 候选（形状=2048的1D BN参数）
    bn1d_2048 = []
    for k, v in sd.items():
        if v.ndim == 1 and v.numel() == 2048 and any(x in k for x in ["bn", "neck"]):
            bn1d_2048.append(k)
    if bn1d_2048:
        print("\n[candidates for BNNeck (1D-2048)]:")
        for k in bn1d_2048[:10]:
            print(" ", k)

    print("\n[sample keys]:")
    for k in keys[:args.show]:
        print(" ", k)

    print("\n[tip] 如果看不到 'base.' 或 'backbone.'，评测脚本默认匹配会很差。下一步使用 convert 脚本标准化。")

if __name__ == "__main__":
    main()
