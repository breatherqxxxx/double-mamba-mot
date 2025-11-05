import cv2
import os
import argparse

def load_gt(gt_path):
    gt = {}
    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            tid   = int(parts[1])
            x     = float(parts[2])
            y     = float(parts[3])
            w     = float(parts[4])
            h     = float(parts[5])
            # 其余列(置信度/类别/可见度)我们暂时不强依赖
            if frame not in gt:
                gt[frame] = []
            gt[frame].append((tid, x, y, w, h))
    return gt

def main(dataset_dir, out_video):
    img_dir = os.path.join(dataset_dir, "img1")
    gt_path = os.path.join(dataset_dir, "gt", "gt.txt")

    assert os.path.exists(gt_path), f"gt.txt not found at {gt_path}"
    assert os.path.exists(img_dir), f"img1 folder not found at {img_dir}"

    gt = load_gt(gt_path)
    frame_ids = sorted(gt.keys())
    if len(frame_ids) == 0:
        raise RuntimeError("No frames in gt.txt?")

    # 读第一帧，拿分辨率
    first_img_path = os.path.join(img_dir, f"{frame_ids[0]:06d}.jpg")
    first_img = cv2.imread(first_img_path)
    assert first_img is not None, f"Failed to read {first_img_path}"
    h, w = first_img.shape[:2]

    # 创建输出视频
    os.makedirs(os.path.dirname(out_video), exist_ok=True)
    fps_guess = 25.0  # 如果你知道真实FPS，可以手动改
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps_guess, (w, h))

    for frame_id in frame_ids:
        img_path = os.path.join(img_dir, f"{frame_id:06d}.jpg")
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] cannot read frame {img_path}, skip")
            continue

        # 画所有这个frame的GT bbox
        for (tid, x, y, bw, bh) in gt[frame_id]:
            x1 = int(x)
            y1 = int(y)
            x2 = int(x + bw)
            y2 = int(y + bh)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(
                img,
                f"ID {tid}",
                (x1, max(y1-5, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2,
            )

        writer.write(img)

    writer.release()
    print(f"[OK] Preview video saved to {out_video}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path like data/datasets/fisheye_seq")
    parser.add_argument("--out_video", type=str, default="runs/outputs/gt_preview.mp4",
                        help="Where to save the visualization video")
    args = parser.parse_args()
    main(args.dataset_dir, args.out_video)
