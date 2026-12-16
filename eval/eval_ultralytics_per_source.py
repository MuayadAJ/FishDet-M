#!/usr/bin/env python3
"""
Multi-Dataset YOLO Batch Evaluation
Run YOLO and RT-DETR models on multiple datasets and generate COCO evaluation metrics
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
    """Evaluate all prediction JSON files against ground truth."""
    
    pred_files = glob.glob(os.path.join(predictions_folder, "*_predictions.json"))
    
    if not pred_files:
        print(f"No prediction files found in {predictions_folder}")
        return
    
    all_results = []
    
    for pred_file in tqdm(pred_files, desc="Evaluating models"):
        model_name = Path(pred_file).stem.replace("_predictions", "")
        
        try:
            with open(pred_file, 'r') as f:
                coco_predictions = json.load(f)
            
            # Convert to grouped format
            pred_by_image = {}
            for pred in coco_predictions:
                img_id = pred['image_id']
                if img_id not in pred_by_image:
                    pred_by_image[img_id] = {'image_id': img_id, 'bboxes': [], 'scores': [], 'labels': []}
                
                bbox = pred['bbox']
                xyxy = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                
                pred_by_image[img_id]['bboxes'].append(xyxy)
                pred_by_image[img_id]['scores'].append(pred['score'])
                pred_by_image[img_id]['labels'].append(pred['category_id'])
            
            predictions = list(pred_by_image.values())
            
            evaluator = StandaloneCOCOMetric(
                ann_file=ground_truth_file,
                classwise=False
            )
            
            evaluator.process_predictions(predictions)
            results = evaluator.evaluate()
            
            results['model'] = model_name
            all_results.append(results)
            
            tqdm.write(f"{model_name} - mAP: {results.get('mAP', 'N/A')}")
            
        except Exception as e:
            tqdm.write(f"Error evaluating {model_name}: {str(e)}")
            continue
    
    if all_results:
        df = pd.DataFrame(all_results)
        cols = ['model'] + [col for col in df.columns if col != 'model']
        df = df[cols]
        df.to_csv(results_csv, index=False)
        print(f"\nResults saved to {results_csv}")
        print(df)
    else:
        print("No successful evaluations")

def process_single_dataset(models_folder: str,
                          dataset_name: str,
                          images_path: str,
                          ground_truth_file: str,
                          output_base_folder: str,
                          conf: float = 0.001):
    """Process a single dataset through the full pipeline."""
    
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Create dataset-specific folders
    dataset_output = os.path.join(output_base_folder, dataset_name)
    predictions_folder = os.path.join(dataset_output, "predictions")
    results_folder = os.path.join(dataset_output, "results")
    
    os.makedirs(predictions_folder, exist_ok=True)
    os.makedirs(results_folder, exist_ok=True)
    
    # Step 1: Run inference
    print(f"Step 1: Running inference for {dataset_name}...")
    
    image_mapping = create_image_id_mapping_from_coco(ground_truth_file)
    
    run_yolo_batch_inference_with_tqdm(
        models_folder=models_folder,
        images_path=images_path,
        output_folder=predictions_folder,
        image_id_mapping=image_mapping,
        conf=conf
    )
    
    # Step 2: Evaluate
    print(f"Step 2: Evaluating {dataset_name}...")
    
    results_csv = os.path.join(results_folder, f"{dataset_name}_evaluation_results.csv")
    evaluate_all_models(predictions_folder, ground_truth_file, results_csv)
    
    return results_csv

def process_all_datasets(models_folder: str, 
                        base_images_path: str,
                        base_annotations_path: str,
                        output_base_folder: str,
                        conf: float = 0.001):
    """Process all 13 datasets."""
    
    # Dataset configurations
    datasets = [
        ("Aquarium", "Aquarium__val", "Aquarium__val_annotations.json"),
        ("Brackish", "brackish_val", "brackish_val_annotations.json"),
        ("DeepComar", "deepcomar_val", "deepcomar_val_annotations.json"),
        ("DeepFish", "DeepFish_val", "DeepFish_val_annotations.json"),
        ("FishVideo", "Fish Video_val", "Fish Video_val_annotations.json"),
        ("FishDataset", "fish_dataset_val", "fish_dataset_val_annotations.json"),
        ("Fish4Knowledge", "Fish4Knowledge Dataset_val", "Fish4Knowledge Dataset_val_annotations.json"),
        ("Fishnet", "Fishnet_val", "Fishnet_val_annotations.json"),
        ("FISHVideo2", "FISH-video_val", "FISH-video_val_annotations.json"),
        ("Trash", "trash_val", "trash_val_annotations.json"),
        ("UIIS", "uiis_val_new", "uiis_val_new_annotations.json"),
        ("AAS", "AAS", "AAS_val_annotations.json"),
        ("fishextend_1", "fishextend_1", "fishextend_1.json")
    ]
    
    all_results_files = []
    
    for dataset_name, image_folder, annotation_file in datasets:
        images_path = os.path.join(base_images_path, image_folder)
        ground_truth_file = os.path.join(base_annotations_path, annotation_file)
        
        # Check if paths exist
        if not os.path.exists(images_path):
            print(f"Warning: Images path not found: {images_path}")
            continue
        if not os.path.exists(ground_truth_file):
            print(f"Warning: Annotations file not found: {ground_truth_file}")
            continue
        
        try:
            results_file = process_single_dataset(
                models_folder=models_folder,
                dataset_name=dataset_name,
                images_path=images_path,
                ground_truth_file=ground_truth_file,
                output_base_folder=output_base_folder,
                conf=conf
            )
            all_results_files.append((dataset_name, results_file))
        except Exception as e:
            print(f"Error processing {dataset_name}: {str(e)}")
            continue
    
    # Combine all results
    print(f"\n{'='*60}")
    print("COMBINING ALL RESULTS")
    print(f"{'='*60}")
    
    combine_all_results(all_results_files, output_base_folder)

def combine_all_results(results_files: list, output_base_folder: str):
    """Combine results from all datasets into summary files."""
    
    all_data = []
    
    for dataset_name, results_file in results_files:
        if os.path.exists(results_file):
            try:
                df = pd.read_csv(results_file)
                df['dataset'] = dataset_name
                all_data.append(df)
            except Exception as e:
                print(f"Error reading {results_file}: {str(e)}")
    
    if all_data:
        # Combine all results
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Reorder columns
        cols = ['dataset', 'model'] + [col for col in combined_df.columns if col not in ['dataset', 'model']]
        combined_df = combined_df[cols]
        
        # Save combined results
        combined_file = os.path.join(output_base_folder, "ALL_DATASETS_COMBINED_RESULTS.csv")
        combined_df.to_csv(combined_file, index=False)
        
        # Create summary by model (average across datasets)
        # -1 means pycocotools had no objects of that size in a dataset; leave it out of the averages
        summary_df = combined_df.replace(-1.0, float('nan')).groupby('model').agg({
            'mAP': 'mean',
            'mAP_50': 'mean',
            'mAP_75': 'mean',
            'mAP_s': 'mean',
            'mAP_m': 'mean',
            'mAP_l': 'mean'
        }).round(4)
        
        summary_file = os.path.join(output_base_folder, "SUMMARY_BY_MODEL.csv")
        summary_df.to_csv(summary_file)
        
        print(f"Combined results saved to: {combined_file}")
        print(f"Model summary saved to: {summary_file}")
        print("\nModel Performance Summary (Average mAP across all datasets):")
        print(summary_df.sort_values('mAP', ascending=False))
    else:
        print("No results to combine")

# Main execution
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="YOLO and RT-DETR multi-dataset COCO evaluation")
    parser.add_argument("--models-folder", dest="models_folder", required=True, help="folder with YOLO and RT-DETR .pt files")
    parser.add_argument("--images-root", dest="base_images_path", required=True, help="folder containing the per-dataset image folders")
    parser.add_argument("--ann-root", dest="base_annotations_path", required=True, help="folder containing the per-dataset COCO annotation files")
    parser.add_argument("--output", dest="output_base_folder", required=True, help="output folder")
    args = parser.parse_args()
    models_folder = args.models_folder
    base_images_path = args.base_images_path
    base_annotations_path = args.base_annotations_path
    output_base_folder = args.output_base_folder
    
    # Process all datasets
    process_all_datasets(
        models_folder=models_folder,
        base_images_path=base_images_path,
        base_annotations_path=base_annotations_path,
        output_base_folder=output_base_folder,
        conf=0.001
    )