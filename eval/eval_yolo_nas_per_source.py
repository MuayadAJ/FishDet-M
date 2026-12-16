#!/usr/bin/env python3
"""
Multi-Dataset YOLO-NAS Batch Evaluation
Run YOLO-NAS models on multiple datasets and generate COCO evaluation metrics
"""

import os
import sys
import json
import glob
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
import numpy as np

# Fix for PyTorch 2.6 compatibility with SuperGradients
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar,
])

# Add paths to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from coco_metric import StandaloneCOCOMetric

def run_yolo_nas_batch_inference_with_tqdm(checkpoint_path: str, 
                                           images_path: str, 
                                           output_folder: str,
                                           image_id_mapping: dict = None,
                                           conf: float = 0.001):
    """Run YOLO-NAS inference with tqdm progress bars."""
    from super_gradients.training import models
    
    os.makedirs(output_folder, exist_ok=True)
    
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint file not found: {checkpoint_path}")
        return
    
    model_name = "YOLO_NAS_L"
    print(f"Processing YOLO-NAS model: {model_name}")
    
    try:
        # Load YOLO-NAS model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = models.get(
            model_name="yolo_nas_l",
            num_classes=1,
            checkpoint_path=checkpoint_path
        )
        model = model.to(device)
        model.eval()
        print(f"  Model loaded on: {device}")
        
        # Get list of image files for progress bar
        if os.path.isdir(images_path):
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            image_files = [f for f in os.listdir(images_path) 
                         if Path(f).suffix.lower() in image_extensions]
            total_images = len(image_files)
            print(f"  Found {total_images} images to process")
        else:
            total_images = 1
            print(f"  Processing single image: {images_path}")
        
        # YOLO-NAS inference
        if os.path.isdir(images_path):
            image_paths = [os.path.join(images_path, f) for f in image_files]
        else:
            image_paths = [images_path]
        
        coco_predictions = []
        
        # Process images with progress bar
        for img_path in tqdm(image_paths, desc=f"Processing {model_name}"):
            try:
                img_name = Path(img_path).name
                
                if image_id_mapping:
                    img_id = image_id_mapping.get(img_name, img_name)
                else:
                    img_id = Path(img_name).stem
                
                # Run prediction
                result = model.predict(img_path, conf=conf)
                
                # Extract predictions
                if hasattr(result, 'prediction') and result.prediction is not None:
                    prediction = result.prediction
                    
                    if hasattr(prediction, 'bboxes_xyxy') and prediction.bboxes_xyxy is not None:
                        boxes = prediction.bboxes_xyxy
                        scores = prediction.confidence
                        classes = prediction.labels.astype(int)
                        
                        # Process each detection
                        for i in range(len(boxes)):
                            x1, y1, x2, y2 = boxes[i]
                            w = x2 - x1
                            h = y2 - y1
                            
                            # Validate bounding box
                            if w <= 0 or h <= 0:
                                continue
                                
                            pred_dict = {
                                "image_id": img_id,
                                "category_id": int(classes[i]),
                                "bbox": [float(x1), float(y1), float(w), float(h)],
                                "score": float(scores[i])
                            }
                            coco_predictions.append(pred_dict)
            
            except Exception as e:
                tqdm.write(f"  Error processing image {img_path}: {e}")
                continue
        
        # Save predictions
        output_file = os.path.join(output_folder, f"{model_name}_predictions.json")
        with open(output_file, 'w') as f:
            json.dump(coco_predictions, f, indent=2)
        
        print(f"  ✓ Saved {len(coco_predictions)} predictions for {model_name}")
        
    except Exception as e:
        print(f"  ✗ Error processing {model_name}: {str(e)}")
        return

def create_image_id_mapping_from_coco(coco_gt_file: str) -> dict:
    """Create image ID mapping from COCO ground truth file."""
    try:
        with open(coco_gt_file, 'r') as f:
            coco_data = json.load(f)
        
        mapping = {}
        for img in coco_data['images']:
            mapping[img['file_name']] = img['id']
        
        print(f"Created image ID mapping for {len(mapping)} images")
        return mapping
        
    except Exception as e:
        print(f"Error creating image ID mapping: {e}")
        return {}

def evaluate_all_models(predictions_folder: str, 
                       ground_truth_file: str,
                       results_csv: str = "evaluation_results.csv"):
    """Evaluate all prediction JSON files against ground truth."""
    
    pred_files = glob.glob(os.path.join(predictions_folder, "*_predictions.json"))
    
    if not pred_files:
        print(f"No prediction files found in {predictions_folder}")
        return
    
    print(f"Found {len(pred_files)} prediction files to evaluate")
    all_results = []
    
    for pred_file in tqdm(pred_files, desc="Evaluating models"):
        model_name = Path(pred_file).stem.replace("_predictions", "")
        
        try:
            with open(pred_file, 'r') as f:
                coco_predictions = json.load(f)
            
            if not coco_predictions:
                print(f"  Warning: No predictions found for {model_name}")
                continue
            
            # Convert to grouped format
            pred_by_image = {}
            for pred in coco_predictions:
                img_id = pred['image_id']
                if img_id not in pred_by_image:
                    pred_by_image[img_id] = {
                        'image_id': img_id, 
                        'bboxes': [], 
                        'scores': [], 
                        'labels': []
                    }
                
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
            
            mAP = results.get('mAP', 'N/A')
            mAP_50 = results.get('mAP_50', 'N/A')
            print(f"  ✓ {model_name} - mAP: {mAP}, mAP@50: {mAP_50}")
            
        except Exception as e:
            print(f"  ✗ Error evaluating {model_name}: {str(e)}")
            continue
    
    if all_results:
        df = pd.DataFrame(all_results)
        cols = ['model'] + [col for col in df.columns if col != 'model']
        df = df[cols]
        df.to_csv(results_csv, index=False)
        print(f"\n✓ Results saved to {results_csv}")
        
        if 'mAP' in df.columns:
            top_models = df.nlargest(3, 'mAP')
            print("\nTop performing models:")
            for _, row in top_models.iterrows():
                print(f"  {row['model']}: mAP = {row['mAP']:.4f}")
        
        return df
    else:
        print("No successful evaluations")
        return None

def process_single_dataset(checkpoint_path: str,
                          dataset_name: str,
                          images_path: str,
                          ground_truth_file: str,
                          output_base_folder: str,
                          conf: float = 0.001):
    """Process a single dataset through the full pipeline."""
    
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}")
    
    dataset_output = os.path.join(output_base_folder, dataset_name)
    predictions_folder = os.path.join(dataset_output, "predictions")
    results_folder = os.path.join(dataset_output, "results")
    
    os.makedirs(predictions_folder, exist_ok=True)
    os.makedirs(results_folder, exist_ok=True)
    
    if not os.path.exists(images_path):
        print(f"✗ Images path not found: {images_path}")
        return None
    if not os.path.exists(ground_truth_file):
        print(f"✗ Ground truth file not found: {ground_truth_file}")
        return None
    
    print(f"Step 1: Running YOLO-NAS inference for {dataset_name}...")
    
    image_mapping = create_image_id_mapping_from_coco(ground_truth_file)
    
    run_yolo_nas_batch_inference_with_tqdm(
        checkpoint_path=checkpoint_path,
        images_path=images_path,
        output_folder=predictions_folder,
        image_id_mapping=image_mapping,
        conf=conf
    )
    
    print(f"Step 2: Evaluating {dataset_name}...")
    
    results_csv = os.path.join(results_folder, f"{dataset_name}_evaluation_results.csv")
    df = evaluate_all_models(predictions_folder, ground_truth_file, results_csv)
    
    if df is not None:
        print(f"✓ Successfully processed {dataset_name}")
        return results_csv
    else:
        print(f"✗ Failed to process {dataset_name}")
        return None

def process_all_datasets(checkpoint_path: str, 
                        base_images_path: str,
                        base_annotations_path: str,
                        output_base_folder: str,
                        conf: float = 0.001):
    """Process all datasets including additional ones."""
    
    # All datasets (original 11 + 2 additional)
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
    
    print(f"Starting YOLO-NAS evaluation of {len(datasets)} datasets")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Confidence threshold: {conf}")
    
    all_results_files = []
    successful_datasets = 0
    
    for dataset_name, image_folder, annotation_file in datasets:
        images_path = os.path.join(base_images_path, image_folder)
        ground_truth_file = os.path.join(base_annotations_path, annotation_file)
        
        try:
            results_file = process_single_dataset(
                checkpoint_path=checkpoint_path,
                dataset_name=dataset_name,
                images_path=images_path,
                ground_truth_file=ground_truth_file,
                output_base_folder=output_base_folder,
                conf=conf
            )
            
            if results_file:
                all_results_files.append((dataset_name, results_file))
                successful_datasets += 1
                
        except Exception as e:
            print(f"✗ Error processing {dataset_name}: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE: {successful_datasets}/{len(datasets)} datasets successful")
    print(f"{'='*60}")
    
    if all_results_files:
        print("Combining all results...")
        combine_all_results(all_results_files, output_base_folder)
    else:
        print("No successful datasets to combine")

def combine_all_results(results_files: list, output_base_folder: str):
    """Combine results from all datasets into summary files."""
    
    all_data = []
    
    for dataset_name, results_file in results_files:
        if os.path.exists(results_file):
            try:
                df = pd.read_csv(results_file)
                df['dataset'] = dataset_name
                all_data.append(df)
                print(f"  ✓ Loaded results for {dataset_name}")
            except Exception as e:
                print(f"  ✗ Error reading {results_file}: {str(e)}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        cols = ['dataset', 'model'] + [col for col in combined_df.columns if col not in ['dataset', 'model']]
        combined_df = combined_df[cols]
        
        combined_file = os.path.join(output_base_folder, "ALL_DATASETS_COMBINED_RESULTS.csv")
        combined_df.to_csv(combined_file, index=False)
        
        numeric_cols = ['mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l']
        available_cols = [col for col in numeric_cols if col in combined_df.columns]
        
        if available_cols:
            # -1 means pycocotools had no objects of that size in a dataset; leave it out of the averages
            summary_df = combined_df.replace(-1.0, float('nan')).groupby('model')[available_cols].mean().round(4)
            summary_df['num_datasets'] = combined_df.groupby('model').size()
            
            if 'mAP' in summary_df.columns:
                summary_df = summary_df.sort_values('mAP', ascending=False)
            
            summary_file = os.path.join(output_base_folder, "SUMMARY_BY_MODEL.csv")
            summary_df.to_csv(summary_file)
            
            print(f"\n✓ Combined results saved to: {combined_file}")
            print(f"✓ Model summary saved to: {summary_file}")
            print(f"\nYOLO-NAS Model Performance Summary (Average across {len(results_files)} datasets):")
            print(summary_df.to_string())
        else:
            print("No numeric columns found for summary")
    else:
        print("No results to combine")

# Main execution
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="YOLO-NAS-L multi-dataset COCO evaluation")
    parser.add_argument("--checkpoint", dest="checkpoint_path", required=True, help="YOLO-NAS-L .pth checkpoint")
    parser.add_argument("--images-root", dest="base_images_path", required=True, help="folder containing the per-dataset image folders")
    parser.add_argument("--ann-root", dest="base_annotations_path", required=True, help="folder containing the per-dataset COCO annotation files")
    parser.add_argument("--output", dest="output_base_folder", required=True, help="output folder")
    args = parser.parse_args()
    checkpoint_path = args.checkpoint_path
    base_images_path = args.base_images_path
    base_annotations_path = args.base_annotations_path
    output_base_folder = args.output_base_folder
    
    print("Multi-Dataset YOLO-NAS Batch Evaluation")
    print("=" * 40)
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"✗ Checkpoint file not found: {checkpoint_path}")
        sys.exit(1)
    
    print(f"Using YOLO-NAS checkpoint: {Path(checkpoint_path).name}")
    
    # Process all datasets
    process_all_datasets(
        checkpoint_path=checkpoint_path,
        base_images_path=base_images_path,
        base_annotations_path=base_annotations_path,
        output_base_folder=output_base_folder,
        conf=0.001
    )