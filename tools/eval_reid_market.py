# tools/eval_reid_market.py
import os, argparse, glob
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50
from torch.utils.data import Dataset, DataLoader

# ----------------------- Dataset -----------------------
def parse_pid_cam(name: str):
    # Market1501: 0002_c6s3_096476_02.jpg
    pid = int(name.split('_')[0])
    cam = int(name.split('_')[1][1])
    return pid, cam

class MarketFolder(Dataset):
    def __init__(self, root, img_h=256, img_w=128):
        self.paths = sorted([p for p in glob.glob(os.path.join(root, '*.jpg'))])
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No jpg under: {root}")
        self.tf = transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        pids, cams = [], []
        for p in self.paths:
            pid, cam = parse_pid_cam(os.path.basename(p))
            pids.append(pid); cams.append(cam)
        self.pids = np.asarray(pids, dtype=np.int32)
        self.cams = np.asarray(cams, dtype=np.int32)

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tf(img), self.pids[i], self.cams[i]

# ----------------------- Model -------------------------
class BNNeck(nn.Module):
    """标准 ReID BNNeck：仅 BatchNorm1d(2048, affine=True)。"""
    def __init__(self, dim=2048):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim)
        # 评测时要使用训练统计，用 eval() 即可

    def forward(self, x):
        return self.bn(x)

class ReIDEvalNet(nn.Module):
    def __init__(self, use_bnneck=True, emb_dim=2048):
        super().__init__()
        base = resnet50(weights=None)
        in_dim = base.fc.in_features  # 2048
        base.fc = nn.Identity()
        self.base = base
        self.use_bnneck = use_bnneck
        self.head = BNNeck(in_dim) if use_bnneck else nn.Identity()
        # 仅用于维度对齐（通常评测直接用 2048，经 BNNeck 后再 L2）
        self.embed = nn.Identity() if emb_dim == in_dim else nn.Linear(in_dim, emb_dim, bias=True)
        self.emb_dim = emb_dim

    def forward(self, x):
        f = self.base(x)         # [N,2048]
        f = self.head(f)         # BNNeck (若有)
        f = self.embed(f)        # 维度变换（默认 Identity）
        f = F.normalize(f, dim=1)
        return f

def load_checkpoint_like_train(model: ReIDEvalNet, ckpt_path: str):
    sd = torch.load(ckpt_path, map_location='cpu')
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']

    # 尝试按训练命名加载
    loaded_any = False

    # 1) base
    base_sd = {k.replace('base.', ''): v for k, v in sd.items() if k.startswith('base.')}
    if base_sd:
        miss = model.base.load_state_dict(base_sd, strict=False)
        print(f"[load] base: missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}")
        loaded_any = True
    else:
        # 退而求其次：直接形状匹配
        tgt = model.base.state_dict()
        base_like = {k: v for k, v in sd.items() if k in tgt and v.shape == tgt[k].shape}
        miss = model.base.load_state_dict(base_like, strict=False)
        print(f"[load:fallback] base-like: missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}")

    # 2) head（BNNeck）
    head_keys = [k for k in sd.keys() if k.startswith('head.')]
    if head_keys:
        try:
            # 可能是 'head.bn.weight' 或直接 'head.weight'
            head_sd = {}
            for k in head_keys:
                v = sd[k]
                if k.startswith('head.bn.'):
                    head_sd[k.replace('head.bn.', 'bn.')] = v
                elif k.startswith('head.'):
                    head_sd[k.replace('head.', 'bn.')] = v
            miss = model.head.load_state_dict(head_sd, strict=False)
            print(f"[load] head(BNNeck): missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}")
            loaded_any = True
        except Exception as e:
            print(f"[load] head load failed -> Identity (reason: {e})")
            model.head = nn.Identity()

    # 3) embed（通常评测用不到，保持 Identity；若 ckpt 里有同名就尝试）
    emb_keys = [k for k in sd.keys() if k.startswith('embed.')]
    if emb_keys and not isinstance(model.embed, nn.Identity):
        try:
            emb_sd = {k.replace('embed.', ''): v for k in emb_keys}
            miss = model.embed.load_state_dict(emb_sd, strict=False)
            print(f"[load] embed: missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}")
            loaded_any = True
        except Exception as e:
            print(f"[load] embed load failed -> Identity (reason: {e})")
            model.embed = nn.Identity()

    # 4) 其余（如 clf/label_map）不影响特征评测
    if not loaded_any:
        print("[WARN] no named keys matched; you may be evaluating untrained features.")

# ---------------------- Eval core -----------------------
@torch.no_grad()
def extract(dl, model, device, amp=False, hflip=True):
    model.eval()
    feats, pids, cams = [], [], []
    for imgs, pid, cam in tqdm(dl, desc='[feat]'):
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            f = model(imgs)
            if hflip:
                f2 = model(torch.flip(imgs, dims=[3]))  # 水平翻转
                f = F.normalize(f + f2, dim=1)
        feats.append(f.cpu().numpy())
        pids.append(pid.numpy()); cams.append(cam.numpy())
    return np.concatenate(feats,0), np.concatenate(pids,0), np.concatenate(cams,0)

def eval_one(sim_row, g_pids, g_cams, q_pid, q_cam):
    order = np.argsort(-sim_row)
    good  = (g_pids == q_pid) & (g_cams != q_cam)
    junk  = (g_pids == -1) | ((g_pids == q_pid) & (g_cams == q_cam))
    order = order[~junk[order]]
    good_pos = np.where(good[order])[0]
    if good_pos.size == 0:
        return None, None
    first_rank = int(good_pos[0])
    hit_ranks = good_pos
    precisions = np.arange(1, hit_ranks.size + 1, dtype=np.float32) / (hit_ranks.astype(np.float32) + 1.0)
    ap = float(precisions.mean()) if hit_ranks.size > 0 else 0.0
    return first_rank, ap

def evaluate(qf, qpid, qcam, gf, gpid, gcam):
    sims = qf @ gf.T
    n_valid = 0; r1=r5=r10=0; ap_sum=0.0
    for i in tqdm(range(qf.shape[0]), desc='[eval]'):
        fr, ap = eval_one(sims[i], gpid, gcam, qpid[i], qcam[i])
        if fr is None: continue
        n_valid += 1
        if fr == 0: r1 += 1
        if fr < 5:  r5 += 1
        if fr < 10: r10 += 1
        ap_sum += ap
    if n_valid == 0: return 0,0,0,0,0
    return (r1/n_valid*100.0, r5/n_valid*100.0, r10/n_valid*100.0, ap_sum/n_valid*100.0, n_valid)

# ------------------------ Main -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query_dir',   required=True, type=str)
    ap.add_argument('--gallery_dir', required=True, type=str)
    ap.add_argument('--weights',     required=True, type=str)
    ap.add_argument('--emb', type=int, default=2048)   # 评测默认 2048
    ap.add_argument('--img_h', type=int, default=256)
    ap.add_argument('--img_w', type=int, default=128)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--no_bnneck', action='store_true', help="若训练时没有 BNNeck，可加这个关掉")
    ap.add_argument('--no_hflip',  action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ReIDEvalNet(use_bnneck=not args.no_bnneck, emb_dim=args.emb).to(device)
    load_checkpoint_like_train(model, args.weights)

    qset = MarketFolder(args.query_dir,   img_h=args.img_h, img_w=args.img_w)
    gset = MarketFolder(args.gallery_dir, img_h=args.img_h, img_w=args.img_w)

    qloader = DataLoader(qset, batch_size=args.batch, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)
    gloader = DataLoader(gset, batch_size=args.batch, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    qf, qpid, qcam = extract(qloader, model, device, amp=args.amp, hflip=not args.no_hflip)
    gf, gpid, gcam = extract(gloader, model, device, amp=args.amp, hflip=not args.no_hflip)
    R1, R5, R10, mAP, n_valid = evaluate(qf, qpid, qcam, gf, gpid, gcam)

    print("===========================================")
    print(f"[RESULT] Valid queries: {n_valid} / {qf.shape[0]}")
    print(f"[RESULT] Rank-1:  {R1:.2f}%")
    print(f"[RESULT] Rank-5:  {R5:.2f}%")
    print(f"[RESULT] Rank-10: {R10:.2f}%")
    print(f"[RESULT] mAP:     {mAP:.2f}%")
    print("===========================================")

if __name__ == '__main__':
    main()
