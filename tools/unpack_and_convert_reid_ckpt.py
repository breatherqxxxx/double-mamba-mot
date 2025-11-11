# tools/unpack_and_convert_reid_ckpt.py
import argparse, torch, types
from typing import Dict

KEEP_IN_BASE = ("conv1.","bn1.","layer1.","layer2.","layer3.","layer4.")
DROP_IN_BASE = ("fc.",)  # 评测不需要分类 fc

def load_any(ckpt_path):
    obj = torch.load(ckpt_path, map_location="cpu")
    # 常见格式：{"state_dict": ...}
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    # 训练常见格式：{"base": {...}, "head": {...}, "clf": {...}, ...}
    if isinstance(obj, dict):
        return obj
    # 假如直接存了整个模型对象
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError("Unrecognized checkpoint format")

def is_tensor(v):
    return torch.is_tensor(v)

def flatten(prefix: str, obj, out: Dict[str, torch.Tensor]):
    """递归展开到 out（key 全路径）"""
    if is_tensor(obj):
        out[prefix[:-1]] = obj
        return
    # Module → state_dict
    if hasattr(obj, "state_dict") and not isinstance(obj, dict):
        try:
            sd = obj.state_dict()
            for k, v in sd.items():
                out[prefix + k] = v
            return
        except Exception:
            pass
    # dict 递归
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(prefix + f"{k}.", v, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = load_any(args.inp)

    # 展开成扁平 <key -> tensor>
    flat = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            flatten(k + ".", v, flat)
    else:
        raise TypeError("Checkpoint content not dict-like after load")

    # 规范化成 eval 友好的 new_sd
    new_sd = {}
    mapped_base = 0
    mapped_head = 0
    dropped_fc  = 0
    dropped_cls = 0

    # 1) base：收集 ResNet 主干
    for k, v in flat.items():
        kk = k
        # 如果原本就有 backbone./base./encoder. 前缀，剥掉它再附着到 base.
        for pref in ("base.", "backbone.", "encoder.", "net.", "reid.", "feature_extractor."):
            if kk.startswith(pref):
                kk = kk[len(pref):]
                break
        # 判断是否是我们要的主干层
        if kk.startswith(KEEP_IN_BASE) or kk.startswith(DROP_IN_BASE):
            if kk.startswith(DROP_IN_BASE):
                dropped_fc += 1
                continue
            new_sd["base."+kk] = v
            mapped_base += 1

        # 还有一种情况：完全裸 key（没有任何前缀），如 conv1./layer*
        elif k.startswith(KEEP_IN_BASE) or k.startswith(DROP_IN_BASE):
            if k.startswith(DROP_IN_BASE):
                dropped_fc += 1
                continue
            new_sd["base."+k] = v
            mapped_base += 1

    # 2) head.bn（BNNeck）：尽力从 head.* / bnneck.* / neck.* 里提取 BN1d(2048)
    # 先优先 head.bn.* 直接搬
    had_bn = False
    for k, v in flat.items():
        if k.startswith("head.bn.") and v.ndim in (0,1):
            new_sd[k] = v
            had_bn = True
            mapped_head += 1
    # 否则尝试从常见命名里拼出 head.bn.*
    if not had_bn:
        def try_map_bn(prefix):
            nonlocal mapped_head
            ok = 0
            for suf in (".weight",".bias",".running_mean",".running_var",".num_batches_tracked"):
                src = prefix + suf
                if src in flat and flat[src].ndim == 1 and flat[src].numel() in (2048, 512):  # 兼容 2048/512
                    new_sd["head.bn"+suf] = flat[src]
                    ok += 1
            mapped_head += ok
            return ok

        # 可能的前缀候选
        candidates = []
        for k in list(flat.keys()):
            if any(x in k for x in ("bnneck","neck")) and k.endswith(".weight"):
                base = k[:-len(".weight")]
                candidates.append(base)
            if k.startswith("head.") and (".bn" in k or k.count(".")==1):  # head.bn 或 head.bnneck
                base = k.split(".weight")[0].rstrip(".")
                if not base.endswith("weight"):
                    candidates.append(base)

        # 去重后尝试
        tried = set()
        for base in candidates:
            if base in tried: 
                continue
            tried.add(base)
            try_map_bn(base)

    # 3) 丢弃分类头
    for k in flat.keys():
        if k.startswith(("clf.","classifier.")):
            dropped_cls += 1

    torch.save(new_sd, args.out)
    print(f"[unpack+convert] wrote: {args.out}")
    print(f"  mapped_base={mapped_base}, mapped_head={mapped_head}, dropped_fc={dropped_fc}, dropped_cls={dropped_cls}")
    print(f"  total_out_keys={len(new_sd)}")
    if mapped_base == 0:
        print("[WARN] 没有映射到任何 base.*，说明你的 ckpt 没有标准 resnet 主干权重（或命名非常奇特）。")
    if mapped_head == 0:
        print("[INFO] 没有映射到 head.bn.*（可能你没用 BNNeck）。评测时可用 --no_bnneck。")

if __name__ == "__main__":
    main()
