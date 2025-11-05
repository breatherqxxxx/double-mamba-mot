# RUN_LOGS – 训练/评测留痕与复现实验记录

本目录用于沉淀每次 **检测→跟踪→评测** 的关键产物与指标，做到可追溯、可复现、可对比。

## 目录约定
- `RUN_LOGS/summary.csv`：所有 run 的“总表”（脚本自动追加）
- `RUN_LOGS/`（可选）：其它辅助快照（环境导出、GPU 列表等）

评测结果本体仍放在各自的输出目录下，例如：
- `eval_results/<run_name>/track.txt`（MOT 9 列）
- `eval_results/<run_name>/metrics_iouXX.txt`（评测日志，由脚本生成）
- `eval_results/<run_name>/params.json`（建议：记录本次 run 的阈值/权重路径等）

## 推荐留痕（每次 run 最少存这些）
1. `eval_results/<run_name>/track.txt`  
2. `eval_results/<run_name>/metrics_iou05.txt`（可由脚本自动生成）
3. `eval_results/<run_name>/params.json`（推荐由运行脚本写入）
4. 权重指纹：`yolo_best.pt.md5`（可放在 `eval_results/<run_name>/` 里）

## summary.csv 字段说明（部分）
- 时间戳：`timestamp`
- 运行名：`run_name`（即 `eval_results/<run_name>` 的目录名）
- 数据与评测：`seq_dir`, `gt_path`, `iou_thr`, `fmt`
- 检测权重：`yolo_weights`, `yolo_md5`
- Mamba 权重：`mamba_weights`, `mamba_md5`
- 关键阈值：`det_conf, high_conf, low_conf, iou_high, iou_low, min_hits, max_age, nms_iou, max_det, update_iou_min`
- 指标：`IDF1, IDP, IDR, MOTA, MOTP, Recall, Precision, IDSW, FP, FN, GT, Pred`
- 产物：`track_path`, `metrics_path`, `params_path`
- 环境：`git_commit`（如有 Git）、`cuda_devices`, `gpu_names`（若可获取）

## 快速使用
- 记录**单个** run（会自动评测并写入 csv）：
  ```bash
  python tools/runlog.py log \
    --out_dir eval_results/y8m_D_lock \
    --gt data/splits/fisheye_test/gt/gt.txt \
    --iou 0.5 --fmt mot1.1 \
    --yolo_weights runs_fisheye/yolov8m_fisheye_8gpu_amp/weights/best.pt \
    --mamba_weights models/motion_mamba_pretrained.pth
