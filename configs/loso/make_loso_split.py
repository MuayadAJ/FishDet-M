"""Build one leave-one-source-out (LOSO) split of FishDet-M.

For the excluded source, writes:
  train/   YOLO images + labels from the training split of the other 12 sources
  val/     YOLO images + labels of the full FishDet-M test split
  held_out/images + held_out/annotations.json
           all images (train, val, test) of the excluded source, COCO format
  data.yaml

Usage:
    python configs/loso/make_loso_split.py --dataset-root /path/to/FishDet-M --exclude DeepFish --output loso/DeepFish
"""
import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

MANIFEST = Path(__file__).with_name("loso_sources.csv")


def yolo_line(bbox, width, height):
    # clip to image, convert xywh (pixels) -> normalized center format
    x1, y1 = max(0.0, min(bbox[0], width)), max(0.0, min(bbox[1], height))
    x2, y2 = max(0.0, min(bbox[0] + bbox[2], width)), max(0.0, min(bbox[1] + bbox[3], height))
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    vals = [(x1 + w / 2) / width, (y1 + h / 2) / height, w / width, h / height]
    return "0 " + " ".join(f"{min(max(v, 0.0), 1.0):.6f}" for v in vals)


def place(src, dst, symlink):
    if symlink:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="FishDet-M root containing coco_{train,val,test}.json and {train,val,test}/images")
    p.add_argument("--exclude", required=True, help="source to hold out (see loso_sources.csv)")
    p.add_argument("--output", type=Path, required=True, help="output folder (must not exist)")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    args = p.parse_args()

    source_of = {}
    with args.manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source_of[(row["split"], row["file_name"])] = row["source"]
    sources = sorted(set(source_of.values()))
    excluded = next((s for s in sources if s.lower() == args.exclude.lower()), None)
    if excluded is None:
        p.error(f"unknown source {args.exclude!r}; choose from: {', '.join(sources)}")

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    held_out = {"images": [], "annotations": [], "categories": None}
    counts = defaultdict(int)

    for split in ["train", "val", "test"]:
        coco = json.loads((args.dataset_root / f"coco_{split}.json").read_text(encoding="utf-8"))
        held_out["categories"] = coco["categories"]
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        image_dir = args.dataset_root / split / "images"

        for im in coco["images"]:
            name = im["file_name"]
            src = source_of.get((split, name))
            # YOLO training data: the other 12 sources (train split);
            # validation: the full FishDet-M test split
            target = None
            if split == "train" and src is not None and src != excluded:
                target = "train"
            elif split == "test":
                target = "val"
            if target:
                img_dir, lbl_dir = out / target / "images", out / target / "labels"
                img_dir.mkdir(parents=True, exist_ok=True)
                lbl_dir.mkdir(parents=True, exist_ok=True)
                place(image_dir / name, img_dir / name, args.symlink)
                lines = [l for a in anns[im["id"]] if (l := yolo_line(a["bbox"], im["width"], im["height"]))]
                (lbl_dir / f"{Path(name).stem}.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")
                counts[target] += 1

            # held-out evaluation: every image of the excluded source
            if src == excluded:
                (out / "held_out" / "images").mkdir(parents=True, exist_ok=True)
                new_name = f"{split}_{name}"
                place(image_dir / name, out / "held_out" / "images" / new_name, args.symlink)
                new_id = len(held_out["images"]) + 1
                held_out["images"].append({**im, "id": new_id, "file_name": new_name})
                for a in anns[im["id"]]:
                    held_out["annotations"].append({**a, "id": len(held_out["annotations"]) + 1, "image_id": new_id})
                counts["held_out"] += 1

    (out / "held_out" / "annotations.json").write_text(json.dumps(held_out), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnames:\n  0: fish\n", encoding="utf-8")
    print(f"excluded {excluded}: train {counts['train']}, val {counts['val']}, held_out {counts['held_out']} images -> {out}")


if __name__ == "__main__":
    main()
