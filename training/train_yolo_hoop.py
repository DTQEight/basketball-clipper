# -*- coding: utf-8 -*-
"""训练单类 hoop 检测模型（GTX 1650 4GB 预算）。

数据：training/hoop_data（build_hoop_dataset.py 从历史人工标定生成）
基座：yolov8n.pt（COCO 预训练，仅借用通用特征；类别会重置为 0=hoop）
产物：training/runs/yolo_hoop/weights/best.pt

用法：
  env\\Scripts\\python.exe -u training\\train_yolo_hoop.py [epochs] [batch]
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "training" / "hoop_data" / "data.yaml"
BASE = PROJECT_ROOT / "yolov8n.pt"

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def main():
    from ultralytics import YOLO

    if not DATA.exists():
        raise SystemExit(f"找不到数据集: {DATA}（先运行 training/build_hoop_dataset.py）")
    model = YOLO(str(BASE))
    model.train(
        data=str(DATA), epochs=epochs, imgsz=640, batch=batch, device=0,
        workers=2, patience=12, cos_lr=True, lr0=0.01, lrf=0.01,
        optimizer="auto",
        # 篮筐/篮网是正立、有方向性的目标，不做水平翻转；适度缩放/平移增强
        mosaic=0.3, close_mosaic=8, scale=0.3, translate=0.1, fliplr=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, erasing=0.0,
        cache="disk",
        project=str(PROJECT_ROOT / "training" / "runs"),
        name="yolo_hoop", exist_ok=True, save_period=10, val=True,
        plots=True,
    )
    best = PROJECT_ROOT / "training" / "runs" / "yolo_hoop" / "weights" / "best.pt"
    print("best:", best)


if __name__ == "__main__":
    main()
