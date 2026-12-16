# FishDet-M

A large-scale unified benchmark for underwater fish detection.

[Project page](https://muayadaj.github.io/FishDet-M/) · [Paper](https://arxiv.org/abs/2507.17859) · [Dataset (Zenodo)](https://zenodo.org/records/16355312) · [Dataset (Hugging Face)](https://huggingface.co/datasets/GE9X/FishDet-M) · [Models](https://huggingface.co/GE9X/FishDet-M-Models)

## Abstract

Accurate fish detection in underwater imagery is essential for ecological monitoring, aquaculture automation, and robotic perception, but practical deployment is limited by fragmented datasets, heterogeneous imaging conditions, and inconsistent evaluation protocols. FishDet-M unifies 13 publicly available datasets, spanning marine, brackish, occluded, and aquarium scenes, under COCO-style bounding box annotations. We benchmark 28 object detection models, from the YOLOv8 to YOLO12 series to R-CNN and Transformer-based detectors, using mAP, mAP@50, mAP@75, scale-specific AP, latency, and parameter count. A leave-one-source-out evaluation shows that detectors trained on FishDet-M transfer to sources excluded from training, with performance depending on the target source.

## Highlights

- 13 fish detection datasets unified into one benchmark: 105,556 images and 296,885 bounding boxes
- 28 detectors evaluated on shared splits: YOLOv8–YOLO12, YOLO-NAS, RT-DETR, R-CNN family, DETR variants, RetinaNet, FCOS, SSDlite
- Diverse conditions: turbidity, occlusion, camouflage, dense schools, and scale variation
- Leave-one-source-out evaluation of generalization to unseen sources
- Dataset and trained checkpoints publicly available

## FishDet-M App

A desktop app (PyQt5) for running the FishDet-M YOLO and RT-DETR models on single images or whole folders.

![FishDet-M App: YOLO12x detecting a dense school of fish](static/images/app_screenshot.png)

```bash
git clone https://github.com/MuayadAJ/FishDet-M.git
cd FishDet-M
pip install -r app/requirements.txt

# download the Ultralytics checkpoints (YOLOv8–YOLO12, RT-DETR-L)
pip install -U huggingface_hub
huggingface-cli download GE9X/FishDet-M-Models --include "yolo*/*.pt" "rtdetr/*.pt" --local-dir app/models

python app/app.py --models-dir app/models
```

Pick a model and a confidence threshold, then load an image or a folder and run detection. Annotated results can be saved with **Download Result**.

## Models

All checkpoints are on [Hugging Face](https://huggingface.co/GE9X/FishDet-M-Models).

### Ultralytics: YOLOv8, YOLOv10, YOLO11, YOLO12, RT-DETR-L

Files: `yolov8/`, `yolov10/`, `yolo11/`, `yolo12/` (n, s, m, l, x), `rtdetr/rtdetr-l.pt`. Input size 640.

```python
from ultralytics import YOLO, RTDETR

model = YOLO("yolo12/yolo12x.pt")        # RT-DETR: RTDETR("rtdetr/rtdetr-l.pt")
results = model.predict("image.jpg", imgsz=640)
```

### SuperGradients: YOLO-NAS-L

File: `yolo-nas/yolo_nas_l.pth`

```python
from super_gradients.training import models

model = models.get("yolo_nas_l", num_classes=1, checkpoint_path="yolo-nas/yolo_nas_l.pth")
```

### MMDetection

The following MMDetection base configs were used.

| Model | File | Base config |
|---|---|---|
| Faster R-CNN | `mmdet/faster_rcnn/faster_rcnn.pth` | `faster-rcnn_r50_fpn_1x_coco` |
| Cascade R-CNN | `mmdet/cascade_rcnn/cascade_rcnn.pth` | `cascade-rcnn_r50_fpn_1x_coco` |
| Sparse R-CNN | `mmdet/sparse_rcnn_r50_fpn_fish/sparse_rcnn_r50_fpn_fish.pth` | `sparse-rcnn_r50_fpn_ms-480-800-3x_coco` |
| RetinaNet | `mmdet/retinanet/retinanet.pth` | `retinanet_r50_fpn_1x_coco` |
| FCOS | `mmdet/fcos/fcos.pth` | `fcos_r50-caffe_fpn_gn-head-center-normbbox-centeronreg-giou_1x_coco` |
| DETR | `mmdet/detr_fish_full/detr_fish_full.pth` | `detr_r50_8xb2-150e_coco` |
| Deformable DETR | `mmdet/def_detr/def_detr.pth` | `deformable-detr_r50_16xb2-50e_coco` |
| SSDlite | `mmdet/mobilenetv2_ssd/mobilenetv2_ssd.pth` | `ssdlite_mobilenetv2-scratch_8xb24-600e_coco` |

### Training, fine-tuning and evaluation

Follow the official guides: [Ultralytics](https://docs.ultralytics.com/modes/train/), [MMDetection](https://mmdetection.readthedocs.io/en/latest/user_guides/index.html), and [SuperGradients](https://github.com/Deci-AI/super-gradients).

## Citation

```bibtex
@article{abujabal2025fishdetm,
  title={FishDet-M: A Large-Scale Multi-Domain Benchmark for Fish Detection in Challenging Underwater Environments},
  author={Abujabal, Muayad and Saad Saoud, Lyes and Hussain, Irfan},
  journal={arXiv preprint arXiv:2507.17859},
  year={2025},
  doi={10.48550/arXiv.2507.17859}
}
```
