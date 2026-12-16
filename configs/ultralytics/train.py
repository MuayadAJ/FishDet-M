"""Train a YOLO model on FishDet-M with Ultralytics.

Set `path` in configs/ultralytics/data.yaml to your dataset root, then run:
    python configs/ultralytics/train.py
"""
from ultralytics import YOLO

model = YOLO("yolo12l.pt")  # COCO-pretrained starting weights
model.train(data="configs/ultralytics/data.yaml", epochs=100, imgsz=640, batch=16)
