import os
import shutil
import argparse
import configparser

def read_gt(gt_path):
    """
    读取 MOT gt.txt。
    返回:
        records: list of dict {
            'frame': int,
            'id': int,
            'x': float, 'y': float, 'w': float, 'h': float,
            'rest': list[str]  # 其余列原样保留
        }
    """
    records = []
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
            rest  = parts[6:]  # conf, class, visibility...
            records.append({
                "frame": frame,
                "id": tid,
                "x": x, "y": y, "w": w, "h": h,
                "rest": rest
            })
    return records


def write_gt(records, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for r in records:
            line_parts = [
                str(r["frame"]),
                str(r["id"]),
                f"{r['x']:.2f}",
                f"{r['y']:.2f}",
                f"{r['w']:.2f}",
                f"{r['h']:.2f}",
            ]
            line_parts += r["rest"]
            f.write(",".join(line_parts) + "\n")


def load_seqinfo(seqinfo_path):
    """
    读取 seqinfo.ini
    """
    cfg = configparser.ConfigParser()
    cfg.read(seqinfo_path)
    info = {}
    info["name"]       = cfg.get("Sequence", "name", fallback="seq")
    info["imDir"]      = cfg.get("Sequence", "imDir", fallback="img1")
    info["frameRate"]  = cfg.getint("Sequence", "frameRate", fallback=25)
    info["seqLength"]  = cfg.getint("Sequence", "seqLength", fallback=0)
    info["imWidth"]    = cfg.getint("Sequence", "imWidth", fallback=0)
    info["imHeight"]   = cfg.getint("Sequence", "imHeight", fallback=0)
    info["imExt"]      = cfg.get("Sequence", "imExt", fallback=".jpg")
    return info


def write_seqinfo(info, new_length, out_path, seq_name):
    """
    写新的 seqinfo.ini
    """
    cfg = configparser.ConfigParser()
    cfg["Sequence"] = {
        "name": seq_name,
        "imDir": "img1",
        "frameRate": str(info["frameRate"]),
        "seqLength": str(new_length),
        "imWidth": str(info["imWidth"]),
        "imHeight": str(info["imHeight"]),
        "imExt": info["imExt"],
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        cfg.write(f)


def remap_and_copy_frames(src_img_dir, dst_img_dir, frame_start, frame_end, zero_pad=6, ext=".jpg"):
    """
    把 [frame_start, frame_end] 区间内的帧复制到新目录，并重新编号成从1开始：
    原 frame_start -> 000001.jpg
    原 frame_start+1 -> 000002.jpg
    ...
    返回一个 dict: old_frame -> new_frame_index
    """
    os.makedirs(dst_img_dir, exist_ok=True)
    mapping = {}
    new_idx = 1
    for old_f in range(frame_start, frame_end + 1):
        src_name = f"{old_f:0{zero_pad}d}{ext}"
        dst_name = f"{new_idx:0{zero_pad}d}{ext}"

        src_path = os.path.join(src_img_dir, src_name)
        dst_path = os.path.join(dst_img_dir, dst_name)
        if not os.path.exists(src_path):
            print(f"[WARN] frame {old_f} image {src_path} not found, skipping.")
            continue

        shutil.copy2(src_path, dst_path)
        mapping[old_f] = new_idx
        new_idx += 1
    return mapping, new_idx - 1  # last new_idx-1 is new length


def filter_and_remap_gt(records, frame_start, frame_end, frame_map):
    """
    过滤掉不在[start, end]范围内的gt行，并把frame号改成新的连续编号。
    """
    out = []
    for r in records:
        if r["frame"] < frame_start or r["frame"] > frame_end:
            continue
        if r["frame"] not in frame_map:
            # 对应图像缺了的话，最好跳过
            continue
        new_frame = frame_map[r["frame"]]
        nr = {
            "frame": new_frame,
            "id":   r["id"],
            "x":    r["x"],
            "y":    r["y"],
            "w":    r["w"],
            "h":    r["h"],
            "rest": r["rest"][:],  # copy
        }
        out.append(nr)
    return out


def main(
    src_seq_dir,
    dst_train_dir,
    dst_test_dir,
    train_ratio
):
    """
    src_seq_dir: data/datasets/fisheye_seq
    dst_train_dir: data/splits/fisheye_train
    dst_test_dir:  data/splits/fisheye_test
    """
    # 路径准备
    src_img_dir = os.path.join(src_seq_dir, "img1")
    src_gt_path = os.path.join(src_seq_dir, "gt", "gt.txt")
    src_seqinfo = os.path.join(src_seq_dir, "seqinfo.ini")

    assert os.path.exists(src_img_dir), f"{src_img_dir} not found"
    assert os.path.exists(src_gt_path), f"{src_gt_path} not found"

    records = read_gt(src_gt_path)
    all_frames = sorted({r["frame"] for r in records})
    min_f, max_f = min(all_frames), max(all_frames)

    # 如果没有 seqinfo.ini，我也能继续，但有的话就用
    if os.path.exists(src_seqinfo):
        info = load_seqinfo(src_seqinfo)
        frameRate = info["frameRate"]
        imWidth   = info["imWidth"]
        imHeight  = info["imHeight"]
        imExt     = info["imExt"]
    else:
        # 猜
        frameRate = 25
        # 我们直接去读一帧看看size可不可以，这里偷懒不写自动推断，假设你已有seqinfo.ini
        imWidth   = 1536
        imHeight  = 1536
        imExt     = ".jpg"
        info = {
            "frameRate": frameRate,
            "imWidth": imWidth,
            "imHeight": imHeight,
            "imExt": imExt
        }

    total_frames = max_f - min_f + 1
    split_frame  = min_f + int(total_frames * train_ratio)

    # train = [min_f, split_frame]
    # test  = [split_frame+1, max_f]
    train_start, train_end = min_f, split_frame
    test_start,  test_end  = split_frame + 1, max_f

    print(f"[INFO] total frames: {total_frames}")
    print(f"[INFO] train frames: {train_start}..{train_end}")
    print(f"[INFO] test  frames: {test_start}..{test_end}")

    # 1. 拷贝train图像并重命名
    train_img_dir = os.path.join(dst_train_dir, "img1")
    train_map, train_len = remap_and_copy_frames(
        src_img_dir, train_img_dir, train_start, train_end,
        zero_pad=6, ext=imExt
    )

    # 2. 拷贝test图像并重命名
    test_img_dir = os.path.join(dst_test_dir, "img1")
    test_map, test_len = remap_and_copy_frames(
        src_img_dir, test_img_dir, test_start, test_end,
        zero_pad=6, ext=imExt
    )

    # 3. 写train gt
    train_gt_records = filter_and_remap_gt(records, train_start, train_end, train_map)
    write_gt(train_gt_records, os.path.join(dst_train_dir, "gt", "gt.txt"))

    # 4. 写test gt
    test_gt_records = filter_and_remap_gt(records, test_start, test_end, test_map)
    write_gt(test_gt_records, os.path.join(dst_test_dir, "gt", "gt.txt"))

    # 5. 写train seqinfo.ini
    write_seqinfo(
        info,
        new_length=train_len,
        out_path=os.path.join(dst_train_dir, "seqinfo.ini"),
        seq_name="fisheye_train"
    )

    # 6. 写test seqinfo.ini
    write_seqinfo(
        info,
        new_length=test_len,
        out_path=os.path.join(dst_test_dir, "seqinfo.ini"),
        seq_name="fisheye_test"
    )

    print("[DONE] split finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_seq_dir",
        type=str,
        default="data/datasets/fisheye_seq",
        help="原始完整序列目录 (含img1/, gt/, seqinfo.ini)"
    )
    parser.add_argument(
        "--dst_train_dir",
        type=str,
        default="data/splits/fisheye_train",
        help="输出训练子集目录"
    )
    parser.add_argument(
        "--dst_test_dir",
        type=str,
        default="data/splits/fisheye_test",
        help="输出测试子集目录"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="前多少比例帧作为训练集"
    )
    args = parser.parse_args()

    main(
        src_seq_dir=args.src_seq_dir,
        dst_train_dir=args.dst_train_dir,
        dst_test_dir=args.dst_test_dir,
        train_ratio=args.train_ratio
    )
