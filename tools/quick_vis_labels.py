# tools/quick_vis_labels.py
import os, random, cv2, glob
from pathlib import Path

def draw_yolo(img, lbl_path):
    h, w = img.shape[:2]
    if not os.path.exists(lbl_path): 
        return img
    with open(lbl_path,"r") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            cls, cx, cy, ww, hh = line.split()
            cx, cy, ww, hh = map(float, (cx,cy,ww,hh))
            x1 = int((cx - ww/2)*w); y1 = int((cy - hh/2)*h)
            x2 = int((cx + ww/2)*w); y2 = int((cy + hh/2)*h)
            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
    return img

if __name__=="__main__":
    root = "data/datasets/fisheye_yolo"
    subset = "train"  # 或 val
    imgs = glob.glob(f"{root}/images/{subset}/*.jpg") + glob.glob(f"{root}/images/{subset}/*.png")
    imgs = sorted(imgs)
    sample = random.sample(imgs, min(20, len(imgs)))
    out_dir = f"{root}/_vis_{subset}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for p in sample:
        img = cv2.imread(p)
        lbl = p.replace(f"/images/{subset}/", f"/labels/{subset}/").rsplit(".",1)[0] + ".txt"
        vis = draw_yolo(img, lbl)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), vis)
    print("[DONE] wrote:", out_dir)
