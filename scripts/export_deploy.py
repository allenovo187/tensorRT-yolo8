#!/usr/bin/env python3
import torch
from ultralytics import YOLO
from pathlib import Path

PT_PATH = "runs/detect/neu_det_finetune_0530_1517_s2_unfreeze/weights/best.pt"
ONNX_PATH = "best-finetuned.onnx"

print("[INFO] Loading model...")
model = YOLO(PT_PATH)
model.model.eval().fuse().cpu() 

dummy = torch.zeros(1, 3, 640, 640)

print("[INFO] Exporting ONNX (opset=12)...")
torch.onnx.export(
    model.model,
    dummy,
    ONNX_PATH,
    opset_version=12,
    input_names=['images'],
    output_names=['output0'],
    dynamic_axes={
        'images': {0: 'batch', 2: 'height', 3: 'width'},
        'output0': {0: 'batch'}
    },
    do_constant_folding=True,
)

print(f"[DONE] ONNX: {Path(ONNX_PATH).absolute()} ({Path(ONNX_PATH).stat().st_size/1e6:.1f} MB)")

try:
    import subprocess
    subprocess.run(['onnxslim', ONNX_PATH, ONNX_PATH], check=True, capture_output=True)
    print("[DONE] Simplified.")
except Exception as e:
    print(f"[WARN] Simplify skipped: {e}")