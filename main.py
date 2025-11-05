# main.py
import os
import cv2
import argparse
import numpy as np
from collections import defaultdict, deque

from detector.yolov8_detector import YOLOv8Detector
from tracker.byte_tracker import ByteTracker
from utils.visuals import draw_tracks
from utils.debug_checks import assert_tracker_input, synthetic_mot_test


def safe_dtype_str(x):
    """安全获取 dtype 字符串，避免 NumPy 在 __str__ 时抛异常。"""
    try:
        dt = getattr(x, "dtype", None)
        if dt is None:
            return None
        name = getattr(dt, "name", None)
        return name if name is not None else str(dt)
    except Exception as e:
        return f"<unavailable: {e.__class__.__name__}>"


# ---------------- 健康监控（Health Monitor）---------------- #

def _get_tid(track_obj):
    """从各种轨迹结构里稳健地拿 track_id（dict 或对象）。"""
    if isinstance(track_obj, dict):
        return int(track_obj.get("track_id", track_obj.get("id", -1)))
    return int(getattr(track_obj, "track_id", getattr(track_obj, "id", -1)))

def draw_dets_debug(frame, boxes_xyxy, scores, class_ids, score_thresh=0.3):
    """
    简单可视化YOLO检测结果：绿色框+分数。
    用来验证输出视频真的会写上东西。
    """
    out_img = frame.copy()
    if len(boxes_xyxy) == 0:
        return out_img

    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = boxes_xyxy[i]
        conf = float(scores[i]) if i < len(scores) else 0.0
        clsid = int(class_ids[i]) if i < len(class_ids) else -1

        # 过滤太低分的框，避免满屏花
        if conf < score_thresh:
            continue

        # 转 int
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        color = (0, 255, 0)
        cv2.rectangle(out_img, (x1, y1), (x2, y2), color, 2)
        label = f"{clsid}:{conf:.2f}"
        cv2.putText(out_img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out_img



class HealthMon:
    """
    运行期健康监控：
    - 统计平均检测数/轨迹数
    - 新ID产生速率（越低越稳）
    - 轨迹中位寿命（越高越稳）
    - 大量空轨迹帧占比、短寿命轨迹占比等
    """
    def __init__(self, horizon: int = 100):
        self.horizon = horizon
        self.frames = 0
        self.seen = set()
        self.id_age = defaultdict(int)
        self.births = 0
        self.track_counts = deque(maxlen=horizon)
        self.det_counts = deque(maxlen=horizon)
        self.zero_track_frames = 0

    def step(self, tracks, det_count: int):
        self.frames += 1
        ids = []
        for t in tracks or []:
            tid = _get_tid(t)
            if tid < 0:
                continue
            ids.append(tid)
            if tid not in self.seen:
                self.seen.add(tid)
                self.births += 1
            self.id_age[tid] += 1

        if len(ids) == 0:
            self.zero_track_frames += 1

        self.track_counts.append(len(ids))
        self.det_counts.append(int(det_count))

    def summary(self):
        import numpy as np
        if self.frames == 0:
            return {}
        ages = [a for a in self.id_age.values() if a > 0]
        med_age = int(np.median(ages)) if ages else 0
        new_id_rate = self.births / max(1, self.frames)  # 每帧新增ID速率
        avg_tracks = float(np.mean(self.track_counts)) if self.track_counts else 0.0
        avg_dets = float(np.mean(self.det_counts)) if self.det_counts else 0.0
        zero_ratio = self.zero_track_frames / self.frames
        short_ratio = (sum(1 for a in ages if a <= 2) / max(1, len(ages))) if ages else 1.0
        return dict(
            frames=self.frames,
            avg_tracks=avg_tracks,
            avg_dets=avg_dets,
            new_id_rate=new_id_rate,
            median_track_age=med_age,
            zero_track_frames_ratio=zero_ratio,
            short_lived_track_ratio=short_ratio,
        )

    def assert_ok(self):
        """
        返回 (problems, stats)
        problems：发现的问题列表（为空则健康）
        """
        s = self.summary()
        problems = []
        # 这些阈值是经验值，可按场景微调
        if s.get('avg_dets', 0) > 0 and s.get('zero_track_frames_ratio', 1.0) > 0.5:
            problems.append('大量帧没有轨迹（疑似坐标制/阈值/生命周期设置错误或跟踪断链）')
        if s.get('median_track_age', 0) < 5:
            problems.append('轨迹寿命过短（疑似坐标制错误或 IOU 阈值过严、max_age 过小）')
        if s.get('new_id_rate', 1.0) > 0.8:
            problems.append('新 ID 产生过快（疑似 ID 抖动/匹配失败/无外观约束）')
        if s.get('short_lived_track_ratio', 1.0) > 0.6:
            problems.append('短寿命轨迹比例过高（检测抖动或阈值设置不当）')
        return problems, s


# ---------------- 主程序 ---------------- #

def main(
    video_path: str,
    output_path: str,
    tracker_fmt: str = "tlwh",
    run_synth_test: bool = False,
    det_conf: float = 0.5,
    det_classes: list[int] = (0,),
    high_conf_thresh: float = 0.3,
    low_conf_thresh: float = 0.05,
    iou_thresh: float = 0.2,
    max_age: int = 60,
    health_print_every: int = 50,   # 每多少帧打印一次健康状态
):
    """
    稳定版主程序：
    - Ultralytics 自带流式读取与推理
    - 送入 ByteTrack 前做格式/类型/数值检查与转换
    - 合成压测 + 运行期健康监控
    """
    # 1) 输出目录
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 2) 初始化 Detector & Tracker
    detector = YOLOv8Detector(model_path="yolov8m.pt")
    tracker = ByteTracker(
        high_conf_thresh=high_conf_thresh,
        low_conf_thresh=low_conf_thresh,
        iou_thresh=iou_thresh,
        max_age=max_age,
        mamba_weight_path="models/motion_mamba_pretrained.pth",
    )

    # 3) 可选：合成压测，快速定位工程/参数错误
    if run_synth_test:
        def _wrapper(tlwh, scores, cls):
            return tracker.update(tlwh, scores, cls)
        ok, msg = synthetic_mot_test(_wrapper, noise=0.5, drop_prob=0.1, T=80)
        print("[SyntheticTest]", msg)

    # 4) Writer 延迟到拿到首帧后创建；健康监控
    out = None
    frame_count = 0
    printed_debug = False
    writer_size = None
    writer_fps = None
    health = HealthMon(horizon=100)

    # 5) 推理+跟踪循环（Ultralytics 自读视频）
    for frame, bboxes_xyxy, scores, class_ids in detector.stream(
        source=video_path,
        conf=det_conf,
        classes=list(det_classes),
    ):
        frame_count += 1

        # 初始化 writer
        if out is None:
            h, w = frame.shape[:2]
            writer_size = (w, h)
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
            cap.release()
            if not fps or fps <= 1e-3:
                fps = 25.0
            writer_fps = float(fps)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, writer_fps, writer_size)

        # 首帧调试打印（安全）
        if not printed_debug:
            print(
                f"[Debug] type={type(frame)}, "
                f"shape={getattr(frame, 'shape', None)}, "
                f"dtype={safe_dtype_str(frame)}"
            )
            printed_debug = True

        print(f"Processing frame {frame_count}...")

        # 6) —— 送入 ByteTrack 前做检查/转换 —— #
        det_count = len(bboxes_xyxy)
        if det_count == 0:
            empty_boxes = np.zeros((0, 4), dtype=np.float32)
            empty_scores = np.zeros((0,), dtype=np.float32)
            empty_cls = np.zeros((0,), dtype=np.int32)

            confirmed_tracks = tracker.update(
                empty_boxes,
                empty_scores,
                empty_cls,
                frame_shape=frame.shape,
            )

            health.step(confirmed_tracks, det_count)

            # 用tracks画
            annotated_frame = draw_tracks(frame, confirmed_tracks)

            # 没track的话不用fallback，因为也没检测；但可以保留原图
            if (confirmed_tracks is None) or (len(confirmed_tracks) == 0):
                annotated_frame = frame

            out.write(annotated_frame)

            # 定期打印健康状态
            if frame_count % health_print_every == 0:
                problems, stats = health.assert_ok()
                print("[Health]", stats)
                if problems:
                    print("[Health][WARN]", " | ".join(problems))
            continue

        # 非空检测帧：做格式/类型/数值校验与自动转换
        boxes_for_tracker = assert_tracker_input(
            boxes_expected_fmt="xyxy",      # YOLO 输出为 xyxy
            tracker_expected_fmt=tracker_fmt,
            boxes=bboxes_xyxy,
            scores=scores,
            class_ids=class_ids,
            frame_shape=frame.shape,
        )

        # 确保 dtype
        scores = np.asarray(scores, dtype=np.float32)
        class_ids = np.asarray(class_ids, dtype=np.int32)

        # 7) 跟踪
        confirmed_tracks = tracker.update(boxes_for_tracker, scores, class_ids)

        # ---- 调试输出：看 tracker 返回了什么 ----
        if frame_count % 30 == 1:  # 每30帧采样一次，避免刷屏
            print("[Debug][Tracks] num tracks:", len(confirmed_tracks))
            if len(confirmed_tracks):
                first_trk = confirmed_tracks[0]
                print("[Debug][Track sample type]:", type(first_trk))
                if isinstance(first_trk, dict):
                    print("[Debug][Track sample keys]:", list(first_trk.keys()))
                    print("[Debug][Track sample value]:", first_trk)
                else:
                    print("[Debug][Track sample dir]:", dir(first_trk))
                    # 尝试读常见属性
                    for attr in ["track_id", "id", "tlwh", "bbox", "xyxy", "tlbr", "box", "rect"]:
                        if hasattr(first_trk, attr):
                            print(f"[Debug][Track sample {attr}]:", getattr(first_trk, attr))

        # 8) 健康监控
        health.step(confirmed_tracks, det_count)

        # 9) 可视化并写出
        annotated_frame = draw_tracks(frame, confirmed_tracks)

        # 兜底测试：如果track明显是空的，就画检测结果，确认写视频是正常的
        if (confirmed_tracks is None) or (len(confirmed_tracks) == 0):
            annotated_frame = draw_dets_debug(frame, bboxes_xyxy, scores, class_ids)

        out.write(annotated_frame)


        # (可选) 实时查看
        # cv2.imshow("Tracking", annotated_frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

        # 定期打印健康状态
        if frame_count % health_print_every == 0:
            problems, stats = health.assert_ok()
            print("[Health]", stats)
            if problems:
                print("[Health][WARN]", " | ".join(problems))

    # 收尾
    if out is not None:
        out.release()
    cv2.destroyAllWindows()

    # 最终健康总结
    problems, stats = health.assert_ok()
    print("[Health][FINAL]", stats)
    if problems:
        print("[Health][FINAL][WARN]", " | ".join(problems))
    else:
        print("[Health][FINAL] 状态良好")

    print(f"Processing complete. Output video saved to {output_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack(Mamba) Robust Tracking")
    parser.add_argument("--video_path", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output_path", type=str, default="output/result.mp4",
                        help="Path to save the output video file.")
    parser.add_argument("--tracker_fmt", type=str, default="tlwh", choices=["tlwh", "xyxy"],
                        help="传入 ByteTracker.update 的 boxes 格式（大多数 ByteTrack 实现用 tlwh）")
    parser.add_argument("--run_synth_test", action="store_true",
                        help="是否先跑合成序列自检，快速判断是否存在工程化问题")
    parser.add_argument("--det_conf", type=float, default=0.5, help="YOLO 置信度阈值")
    parser.add_argument("--high_conf_thresh", type=float, default=0.3)
    parser.add_argument("--low_conf_thresh", type=float, default=0.05)
    parser.add_argument("--iou_thresh", type=float, default=0.2)
    parser.add_argument("--max_age", type=int, default=60)
    parser.add_argument("--health_print_every", type=int, default=50,
                        help="每多少帧打印一次健康状态")
    args = parser.parse_args()

    main(
        video_path=args.video_path,
        output_path=args.output_path,
        tracker_fmt=args.tracker_fmt,
        run_synth_test=args.run_synth_test,
        det_conf=args.det_conf,
        high_conf_thresh=args.high_conf_thresh,
        low_conf_thresh=args.low_conf_thresh,
        iou_thresh=args.iou_thresh,
        max_age=args.max_age,
        health_print_every=args.health_print_every,
    )
