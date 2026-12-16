#!/usr/bin/env python3
"""
Automated COCO Evaluation for Multiple Models
"""

import os
import sys
import json
import glob
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Add paths to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from coco_metric import StandaloneCOCOMetric


def run_yolo_batch_inference_with_tqdm(models_folder: str, 
                                      images_path: str, 
                                      output_folder: str,
                                      image_id_mapping: dict = None,
                                      conf: float = 0.001):
    """Run YOLO inference with tqdm progress bars."""
    from ultralytics import RTDETR, YOLO
    
    os.makedirs(output_folder, exist_ok=True)
    model_files = glob.glob(os.path.join(models_folder, "*.pt"))
    
    if not model_files:
        print(f"No .pt model files found in {models_folder}")
        return
    
    for model_path in model_files:
        model_name = Path(model_path).stem
        print(f"Processing model: {model_name}")
        
        try:
            is_rtdetr = "rtdetr" in Path(model_path).name.lower().replace("-", "").replace("_", "")
            model = RTDETR(model_path) if is_rtdetr else YOLO(model_path)
            
            # Get list of image files for progress bar
            if os.path.isdir(images_path):
                image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
                image_files = [f for f in os.listdir(images_path) 
                             if Path(f).suffix.lower() in image_extensions]
                total_images = len(image_files)
            else:
                total_images = 1
            
            results = model(images_path, conf=conf, save=False, verbose=False, stream=True)
            
            coco_predictions = []
            
            for result in tqdm(results, desc=f"Images for {model_name}", total=total_images):
                img_path = result.path
                img_name = Path(img_path).name
                
                if image_id_mapping:
                    img_id = image_id_mapping.get(img_name, img_name)
                else:
                    img_id = Path(img_name).stem
                
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = boxes[i]
                        w = x2 - x1
                        h = y2 - y1
                        
                        prediction = {
                            "image_id": img_id,
                            "category_id": int(classes[i]),
                            "bbox": [float(x1), float(y1), float(w), float(h)],
                            "score": float(scores[i])
                        }
                        coco_predictions.append(prediction)
            
            output_file = os.path.join(output_folder, f"{model_name}_predictions.json")
            with open(output_file, 'w') as f:
                json.dump(coco_predictions, f, indent=2)
            
            tqdm.write(f"Saved {len(coco_predictions)} predictions for {model_name}")
            
        except Exception as e:
            tqdm.write(f"Error processing {model_name}: {str(e)}")
            continue


def create_image_id_mapping_from_coco(coco_gt_file: str) -> dict:
    """Create image ID mapping from COCO ground truth file."""
    with open(coco_gt_file, 'r') as f:
        coco_data = json.load(f)
    
    mapping = {}
    for img in coco_data['images']:
        mapping[img['file_name']] = img['id']
    
    return mapping


def evaluate_all_models(predictions_folder: str, 
                       ground_truth_file: str,
                       results_csv: str = "evaluation_results.csv"):
    """
    Evaluate all prediction JSON files against ground truth.
    
    Args:
        predictions_folder: Folder containing prediction JSON files
        ground_truth_file: COCO format ground truth annotations
        results_csv: Output CSV file with all results
    """
    
    # Find all prediction JSON files
    pred_files = glob.glob(os.path.join(predictions_folder, "*_predictions.json"))
    
    if not pred_files:
        print(f"No prediction files found in {predictions_folder}")
        return
    
    all_results = []
    
    for pred_file in tqdm(pred_files, desc="Evaluating models"):
        model_name = Path(pred_file).stem.replace("_predictions", "")
        
        try:
            # Load predictions
            with open(pred_file, 'r') as f:
                coco_predictions = json.load(f)
            
            # Convert to grouped format
            pred_by_image = {}
            for pred in coco_predictions:
                img_id = pred['image_id']
                if img_id not in pred_by_image:
                    pred_by_image[img_id] = {'image_id': img_id, 'bboxes': [], 'scores': [], 'labels': []}
                
                # Convert bbox from xywh to xyxy
                bbox = pred['bbox']
                xyxy = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                
                pred_by_image[img_id]['bboxes'].append(xyxy)
                pred_by_image[img_id]['scores'].append(pred['score'])
                pred_by_image[img_id]['labels'].append(pred['category_id'])
            
            predictions = list(pred_by_image.values())
            
            # Initialize evaluator
            evaluator = StandaloneCOCOMetric(
                ann_file=ground_truth_file,
                classwise=False
            )
            
            # Evaluate
            evaluator.process_predictions(predictions)
            results = evaluator.evaluate()
            
            # Add model name to results
            results['model'] = model_name
            all_results.append(results)
            
            tqdm.write(f"{model_name} - mAP: {results.get('mAP', 'N/A')}")
            
        except Exception as e:
            tqdm.write(f"Error evaluating {model_name}: {str(e)}")
            continue
    
    # Save results to CSV
    if all_results:
        df = pd.DataFrame(all_results)
        # Reorder columns to put model name first
        cols = ['model'] + [col for col in df.columns if col != 'model']
        df = df[cols]
        df.to_csv(results_csv, index=False)
        print(f"\nResults saved to {results_csv}")
        print(df)
    else:
        print("No successful evaluations")


def full_pipeline(models_folder: str,
                  images_path: str,
                  ground_truth_file: str,
                  output_base_folder: str,
                  conf: float = 0.001):
    """
    Complete pipeline: inference + evaluation for all models.
    
    Args:
        models_folder: Folder with YOLO .pt files
        images_path: Images for inference
        ground_truth_file: COCO annotations
        output_base_folder: Base output folder
        conf: Confidence threshold
    """
    
    # Create folders
    predictions_folder = os.path.join(output_base_folder, "predictions")
    results_folder = os.path.join(output_base_folder, "results")
    os.makedirs(predictions_folder, exist_ok=True)
    os.makedirs(results_folder, exist_ok=True)
    
    print("Step 1: Running inference on all models...")
    
    # Create image ID mapping
    image_mapping = create_image_id_mapping_from_coco(ground_truth_file)
    
    # Run inference with tqdm
    run_yolo_batch_inference_with_tqdm(
        models_folder=models_folder,
        images_path=images_path,
        output_folder=predictions_folder,
        image_id_mapping=image_mapping,
        conf=conf
    )
    
    print("\nStep 2: Evaluating all models...")
    
    # Run evaluations
    results_csv = os.path.join(results_folder, "all_models_evaluation_val.csv")
    evaluate_all_models(predictions_folder, ground_truth_file, results_csv)


# Usage
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="YOLO inference + COCO evaluation for all .pt models in a folder")
    parser.add_argument("--models-folder", dest="models_folder", required=True, help="folder with YOLO .pt files")
    parser.add_argument("--images", dest="images_path", required=True, help="folder with evaluation images")
    parser.add_argument("--gt", dest="ground_truth_file", required=True, help="COCO ground-truth JSON")
    parser.add_argument("--output", dest="output_base_folder", required=True, help="output folder")
    args = parser.parse_args()
    models_folder = args.models_folder
    images_path = args.images_path
    ground_truth_file = args.ground_truth_file
    output_base_folder = args.output_base_folder
    
    # Full pipeline (inference + evaluation)
    full_pipeline(
        models_folder=models_folder,
        images_path=images_path,
        ground_truth_file=ground_truth_file,
        output_base_folder=output_base_folder,
        conf=0.001
    )