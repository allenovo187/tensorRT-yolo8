#!/usr/bin/env python3
from ultralytics import YOLO
import torch
import os
import json
from datetime import datetime
from pathlib import Path

DATA_YAML = "data/neu-det-yolo/neu_det.yaml"    
BASE_MODEL = "yolov8s.pt"                         
IMG_SIZE = 640
BATCH = 16                                        
DEVICE = 0                                       
WORKERS = 8                                      
# STAGE1
STAGE1_EPOCHS = 30
STAGE1_FREEZE = 10                               
STAGE1_LR0 = 0.001
# STAGE2
STAGE2_EPOCHS = 50
STAGE2_FREEZE = 0                                 
STAGE2_LR0 = 0.0001                               

OPTIMIZER = "AdamW"
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0
PATIENCE = 15
BOX_GAIN = 7.5
CLS_GAIN = 0.5
DFL_GAIN = 1.5
LABEL_SMOOTHING = 0.1
LRF = 0.01                                        # 最终学习率系数 lr0 * lrf

AUGMENTATION = dict(
    rect=True,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,          
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    flipud=0.0,           
    bgr=0.0,
)

PROJECT = "runs/detect"
NAME = f"neu_det_finetune_{datetime.now().strftime('%m%d_%H%M')}"


def _train_one_stage(model_path, stage_name, epochs, freeze, lr0):
    print(f"\n{'='*50}")
    print(f"[{stage_name}] freeze={freeze}, epochs={epochs}, lr0={lr0}")
    print(f"[{stage_name}] 输出: {os.path.join(PROJECT, stage_name)}")
    print(f"{'='*50}\n")

    model = YOLO(model_path)

    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=BATCH,
        freeze=freeze,
        patience=PATIENCE,
        save=True,
        save_period=10,
        device=DEVICE,
        workers=WORKERS,
        project=PROJECT,
        name=stage_name,
        exist_ok=True,
        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=lr0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        warmup_momentum=0.8,
        box=BOX_GAIN,
        cls=CLS_GAIN,
        dfl=DFL_GAIN,
        label_smoothing=LABEL_SMOOTHING,
        nbs=64,
        overlap_mask=True,
        val=True,
        plots=True,
        verbose=True,
        **AUGMENTATION,
    )

    save_dir = Path(model.trainer.save_dir)   
    print(f"[INFO] 实际保存目录: {save_dir}")

    try:
        map50 = float(results.box.map50)
        map50_95 = float(results.box.map)
    except AttributeError:
        map50 = float(results.results_dict.get("metrics/mAP50(B)", 0))
        map50_95 = float(results.results_dict.get("metrics/mAP50-95(B)", 0))

    return best_pt, map50, map50_95


def main():
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        raise RuntimeError("No GPU available, abort.")

    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"Data config not found: {DATA_YAML}")

    stage1_name = f"{NAME}_s1_freeze{STAGE1_FREEZE}"
    stage1_best, s1_map50, s1_map50_95 = _train_one_stage(
        model_path=BASE_MODEL,
        stage_name=stage1_name,
        epochs=STAGE1_EPOCHS,
        freeze=STAGE1_FREEZE,
        lr0=STAGE1_LR0,
    )

    print(f"\n[STAGE1 DONE] Best mAP50: {s1_map50:.4f}")
    print(f"[STAGE1 DONE] Best mAP50-95: {s1_map50_95:.4f}")
    print(f"[STAGE1 DONE] Weights: {stage1_best}")

    stage2_name = f"{NAME}_s2_unfreeze"
    stage2_best, s2_map50, s2_map50_95 = _train_one_stage(
        model_path=stage1_best,
        stage_name=stage2_name,
        epochs=STAGE2_EPOCHS,
        freeze=STAGE2_FREEZE,
        lr0=STAGE2_LR0,
    )

    print(f"\n[STAGE2 DONE] Best mAP50: {s2_map50:.4f}")
    print(f"[STAGE2 DONE] Best mAP50-95: {s2_map50_95:.4f}")
    print(f"[STAGE2 DONE] Weights: {stage2_best}")

    meta = {
        "model": BASE_MODEL,
        "data_yaml": DATA_YAML,
        "img_size": IMG_SIZE,
        "batch": BATCH,
        "stage1": {
            "name": stage1_name,
            "epochs": STAGE1_EPOCHS,
            "freeze_layers": STAGE1_FREEZE,
            "lr0": STAGE1_LR0,
            "best_map50": s1_map50,
            "best_map50_95": s1_map50_95,
            "weights": stage1_best,
        },
        "stage2": {
            "name": stage2_name,
            "epochs": STAGE2_EPOCHS,
            "freeze_layers": STAGE2_FREEZE,
            "lr0": STAGE2_LR0,
            "best_map50": s2_map50,
            "best_map50_95": s2_map50_95,
            "weights": stage2_best,
        },
    }

    meta_path = os.path.join(PROJECT, NAME, "train_meta.json")
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*50}")
    print(f"[ALL DONE] 两阶段微调完成")
    print(f"[ALL DONE] Stage1 mAP50: {s1_map50:.4f} | Stage2 mAP50: {s2_map50:.4f}")
    print(f"[ALL DONE] Final mAP50-95: {s2_map50_95:.4f}")
    print(f"[ALL DONE] 最终权重: {stage2_best}")
    print(f"[ALL DONE] Meta: {meta_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()