#!/usr/bin/env python3
"""
Simple COCO Evaluator that inherits from StandaloneCOCOMetric
"""

import json
import sys
import os

# Add the coco_metric.py directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from coco_metric import StandaloneCOCOMetric


class SimpleCOCOEvaluator(StandaloneCOCOMetric):
    """Simple evaluator that processes COCO format predictions directly."""
    
    def __init__(self, ann_file: str, classwise: bool = True):
        """Initialize with ground truth annotations file."""
        super().__init__(ann_file=ann_file, classwise=classwise)
    
    def evaluate_from_json(self, predictions_file: str) -> dict:
        """
        Evaluate predictions from a COCO format JSON file.
        
        Args:
            predictions_file: Path to predictions JSON file
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Load predictions
        with open(predictions_file, 'r') as f:
            coco_predictions = json.load(f)
        
        # Group predictions by image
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
            
            # Convert bbox from xywh to xyxy format
            bbox = pred['bbox']
            xyxy = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
            
            pred_by_image[img_id]['bboxes'].append(xyxy)
            pred_by_image[img_id]['scores'].append(pred['score'])
            pred_by_image[img_id]['labels'].append(pred['category_id'])
        
        # Convert to list format
        predictions = list(pred_by_image.values())
        
        # Process and evaluate
        self.process_predictions(predictions)
        return self.evaluate()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="COCO evaluation of a COCO-format prediction JSON")
    parser.add_argument("--gt", dest="ground_truth_file", required=True, help="COCO ground-truth JSON")
    parser.add_argument("--pred", dest="predictions_file", required=True, help="COCO-format predictions JSON")
    args = parser.parse_args()
    ground_truth_file = args.ground_truth_file
    predictions_file = args.predictions_file
    
    # Initialize evaluator
    evaluator = SimpleCOCOEvaluator(ground_truth_file, classwise=True)
    
    # Evaluate predictions
    print("Evaluating YOLO NAS predictions...")
    results = evaluator.evaluate_from_json(predictions_file)
    
    # Print results
    print("\n" + "="*50)
    print("FINAL EVALUATION RESULTS")
    print("="*50)
    
    # Main metrics
    main_metrics = ['mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l']
    for metric in main_metrics:
        if metric in results:
            print(f"{metric:10}: {results[metric]:.3f}")
    
    print("\nClass-wise results included in detailed output above.")