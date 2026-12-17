# FishDet-M: A Large-Scale Multi-Domain Benchmark for Fish Detection in Challenging Underwater Environments

A large-scale unified benchmark for underwater fish detection.

[Project page](https://muayadaj.github.io/FishDet-M/) · [Paper](https://arxiv.org/abs/2507.17859) · [Dataset (Zenodo)](https://zenodo.org/records/16355312) · [Dataset (Hugging Face)](https://huggingface.co/datasets/GE9X/FishDet-M) · [Models](https://huggingface.co/GE9X/FishDet-M-Models)

<p align="center"><img src="static/images/fig_samples.jpg" alt="Example images from FishDet-M" width="800"></p>

<p align="center"><em>Representative examples from FishDet-M illustrating visual diversity and detection challenges, including blurry fish, close-up views, occlusion, dense fish groups, lighting degradation, haze, and small targets.</em></p>

## Abstract

Accurate fish detection in underwater imagery is essential for ecological monitoring, aquaculture automation, and robotic perception. However, practical deployment remains limited by fragmented datasets, heterogeneous imaging conditions, and inconsistent evaluation protocols. To address these gaps, we present *FishDet-M*, a large-scale unified benchmark for fish detection, comprising 13 publicly available datasets spanning diverse aquatic environments including marine, brackish, occluded, and aquarium scenes. All data are harmonized using COCO-style bounding box annotations, enabling consistent evaluation across heterogeneous sources.

We systematically benchmark 28 contemporary object detection models, covering the YOLOv8 to YOLO12 series, as well as R-CNN and Transformer-based models. Evaluations are conducted using standard metrics including mAP, mAP@50, and mAP@75, along with scale-specific metrics (AP<sub>S</sub>, AP<sub>M</sub>, AP<sub>L</sub>) and inference profiling in terms of latency and parameter count. Under default training configurations, results highlight the favorable trade-off between accuracy and efficiency offered by YOLO12x and YOLO11m, while Transformer-based models exhibit reduced performance on small objects. A leave-one-source-out evaluation further shows that detectors trained on FishDet-M transfer to sources excluded from training, with performance depending on the target source, highlighting the value of local validation before ecological deployment.

FishDet-M establishes a standardized and reproducible platform to evaluate fish detection in complex aquatic scenes. All datasets, pretrained models, and evaluation tools are publicly available to facilitate future research in underwater computer vision and ecological monitoring.

## Highlights

- 13 fish detection datasets unified into one benchmark: 105,556 images and 296,885 bounding boxes
- 28 detectors evaluated on shared splits: YOLOv8–YOLO12, YOLO-NAS, RT-DETR, R-CNN family, DETR variants, RetinaNet, FCOS, SSDlite
- Diverse conditions: turbidity, occlusion, camouflage, dense schools, and scale variation
- Leave-one-source-out evaluation of generalization to unseen sources
- Dataset and trained checkpoints publicly available

## FishDet-M App

A desktop app (PyQt5) for running the FishDet-M YOLO and RT-DETR models on single images or whole folders.

<p align="center"><img src="static/images/app_screenshot.png" alt="FishDet-M App: YOLO12x detecting a dense school of fish" width="500"></p>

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

**Running inference**

```python
from ultralytics import YOLO, RTDETR

model = YOLO("yolo12/yolo12x.pt")        # RT-DETR: RTDETR("rtdetr/rtdetr-l.pt")
results = model.predict("image.jpg", imgsz=640)
```

**Training**

Example training configuration: [`configs/ultralytics/train_yolo12l.yaml`](configs/ultralytics/train_yolo12l.yaml). Update the dataset root (`path`) in [`configs/ultralytics/data.yaml`](configs/ultralytics/data.yaml) first.

```bash
yolo train cfg=configs/ultralytics/train_yolo12l.yaml
# or, in Python
python configs/ultralytics/train.py
```

For more options, see the [Ultralytics documentation](https://docs.ultralytics.com/modes/train/).

### SuperGradients: YOLO-NAS-L

File: `yolo-nas/yolo_nas_l.pth`

**Running inference**

```python
from super_gradients.training import models

model = models.get("yolo_nas_l", num_classes=1, checkpoint_path="yolo-nas/yolo_nas_l.pth")
results = model.predict("image.jpg")
```

**Training**

Training script used for FishDet-M: [`configs/yolo_nas/train_yolo_nas_l.py`](configs/yolo_nas/train_yolo_nas_l.py). Point `--dataset-root` to your FishDet-M dataset in YOLO format (`images/` and `labels/` folders).

```bash
python configs/yolo_nas/train_yolo_nas_l.py --dataset-root /path/to/FishDet-M
```

For more options, see the [SuperGradients documentation](https://github.com/Deci-AI/super-gradients).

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

The full configs used for FishDet-M are in [`configs/mmdet/`](configs/mmdet/), one per model. Set `data_root` to your FishDet-M COCO dataset folder. Examples assume an [MMDetection 3.x](https://github.com/open-mmlab/mmdetection) installation.

**Running inference**

```python
from mmdet.apis import DetInferencer

inferencer = DetInferencer(model="configs/mmdet/faster_rcnn.py", weights="mmdet/faster_rcnn/faster_rcnn.pth")
results = inferencer("image.jpg", out_dir="outputs")
```

**Training and evaluation**

```bash
# train
python tools/train.py /path/to/FishDet-M/configs/mmdet/faster_rcnn.py

# evaluate a checkpoint
python tools/test.py /path/to/FishDet-M/configs/mmdet/faster_rcnn.py faster_rcnn.pth
```

For more options, see the [MMDetection documentation](https://mmdetection.readthedocs.io/en/latest/user_guides/index.html).

## Evaluation

COCO bbox evaluation with pycocotools (`eval/`).

```bash
pip install pycocotools pandas tqdm matplotlib ultralytics
```

Run models on a folder of images and evaluate (writes predictions and a results CSV):

```bash
# YOLO and RT-DETR: every .pt in the models folder
python eval/eval_ultralytics.py --models-folder models --images test/images --gt test/annotations.json --output results/ultralytics
```

Per-source evaluation on all 13 sources in one run (expects one image folder and one annotation file per source):

```bash
# YOLO and RT-DETR
python eval/eval_ultralytics_per_source.py --models-folder models --images-root test/images --ann-root test/annotations --output results/per_source

# YOLO-NAS-L (needs super-gradients)
python eval/eval_yolo_nas_per_source.py --checkpoint yolo_nas_l.pth --images-root test/images --ann-root test/annotations --output results/per_source_nas
```

Evaluate an existing prediction file (COCO results format):

```bash
python eval/eval_predictions.py --gt test/annotations.json --pred predictions.json
```

MMDetection models: use MMDetection's built-in evaluation (`tools/test.py` with the COCO metric), see the [MMDetection guide](https://mmdetection.readthedocs.io/en/latest/user_guides/test.html).

Precision-recall curves:

```bash
python eval/plot_pr_curves.py --pred results/ultralytics/predictions/*_predictions.json --gt test/annotations.json --output results/pr
```

## Leave-one-source-out (LOSO)

[`configs/loso/loso_sources.csv`](configs/loso/loso_sources.csv) gives the source of each FishDet-M image (`split,file_name,source`). [`configs/loso/make_loso_split.py`](configs/loso/make_loso_split.py) builds the split for one held-out source directly from the FishDet-M release, so there is no need to download the 13 original source datasets one by one:

- `train/`: training images of the other 12 sources (YOLO format)
- `val/`: the full FishDet-M test split
- `held_out/`: all images (train, val and test) of the held-out source, with COCO annotations

```bash
python configs/loso/make_loso_split.py --dataset-root /path/to/FishDet-M --exclude DeepFish --output loso/DeepFish

# train (YOLO12m, as in the paper)
yolo train model=yolo12m.pt data=loso/DeepFish/data.yaml epochs=100 imgsz=640

# evaluate on the held-out source (put the trained weights in a folder)
python eval/eval_ultralytics.py --models-folder loso_models --images loso/DeepFish/held_out/images --gt loso/DeepFish/held_out/annotations.json --output results/loso/DeepFish
```

Sources: AAS, Aquarium, Brackish-MOT, DeepFish, Fish4Knowledge, FishDataset, FishExtend, FishNet, FishVideo, FISH-video, MedFish, TrashCan, UIIS.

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
