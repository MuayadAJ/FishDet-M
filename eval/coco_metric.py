#!/usr/bin/env python3
"""
Standalone COCO BBox Metric Evaluator
"""

import datetime
import json
import os
import tempfile
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:
    raise ImportError("Please install pycocotools: pip install pycocotools")

try:
    from terminaltables import AsciiTable
except ImportError:
    class AsciiTable:
        def __init__(self, data):
            self.data = data
        
        @property
        def table(self):
            if not self.data:
                return ""
            
            col_widths = [max(len(str(row[i])) for row in self.data) 
                         for i in range(len(self.data[0]))]
            
            lines = []
            for i, row in enumerate(self.data):
                line = " | ".join(str(cell).ljust(col_widths[j]) 
                                for j, cell in enumerate(row))
                lines.append(line)
                if i == 0:
                    lines.append("-" * len(line))
            
            return "\n".join(lines)


class StandaloneCOCOMetric:
    """Standalone COCO evaluation metric for bbox only."""
    
    def __init__(self,
                 ann_file: str,
                 classwise: bool = False,
                 proposal_nums: Sequence[int] = (100, 300, 1000),
                 metric_items: Optional[Sequence[str]] = None,
                 format_only: bool = False,
                 outfile_prefix: Optional[str] = None):
        """
        Initialize COCO metric evaluator.
        
        Args:
            ann_file: Path to COCO format annotation file
            classwise: Whether to evaluate per-class metrics
            proposal_nums: Numbers of proposals for evaluation
            metric_items: Specific metric items to record
            format_only: Only format results without evaluation
            outfile_prefix: Prefix for output files
        """
        self.classwise = classwise
        self.proposal_nums = list(proposal_nums)
        self.metric_items = metric_items
        self.format_only = format_only
        self.outfile_prefix = outfile_prefix
        
        # Initialize COCO API
        self._coco_api = COCO(ann_file)
        self.cat_ids = None
        self.img_ids = None
        self.results = []
    
    def xyxy2xywh(self, bbox: np.ndarray) -> List[float]:
        """Convert xyxy bbox to xywh format."""
        return [float(bbox[0]), float(bbox[1]), 
                float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])]
    
    def process_predictions(self, predictions: List[Dict]):
        """
        Process predictions.
        
        Args:
            predictions: List of prediction dictionaries with keys:
                - 'image_id': Image identifier
                - 'bboxes': Array of bboxes in xyxy format, shape (N, 4)
                - 'scores': Array of confidence scores, shape (N,)
                - 'labels': Array of class labels, shape (N,)
        """
        self.results = []
        
        for pred in predictions:
            result = {
                'img_id': pred['image_id'],
                'bboxes': np.array(pred['bboxes']),
                'scores': np.array(pred['scores']),
                'labels': np.array(pred['labels'])
            }
            
            gt = {'img_id': pred['image_id']}
            self.results.append((gt, result))
    
    def results2json(self, results: List[Dict], outfile_prefix: str) -> Dict[str, str]:
        """Convert results to COCO JSON format."""
        bbox_json_results = []
        
        for idx, result in enumerate(results):
            image_id = result.get('img_id', idx)
            labels = result['labels']
            bboxes = result['bboxes']
            scores = result['scores']
            
            for i, label in enumerate(labels):
                data = {
                    'image_id': int(image_id),
                    'bbox': self.xyxy2xywh(bboxes[i]),
                    'score': float(scores[i]),
                    'category_id': int(self.cat_ids[label]) if self.cat_ids else int(label)
                }
                bbox_json_results.append(data)
        
        result_files = {}
        result_files['bbox'] = f'{outfile_prefix}.bbox.json'
        
        with open(result_files['bbox'], 'w') as f:
            json.dump(bbox_json_results, f)
        
        return result_files
    
    def evaluate(self) -> Dict[str, float]:
        """Compute COCO bbox metrics."""
        if not self.results:
            raise ValueError("No results to evaluate. Call process_predictions first.")
        
        gts, preds = zip(*self.results)
        
        if self.outfile_prefix is None:
            tmp_dir = tempfile.mkdtemp()
            outfile_prefix = os.path.join(tmp_dir, 'results')
        else:
            outfile_prefix = self.outfile_prefix
            tmp_dir = None
        
        # Setup category and image IDs
        if self.cat_ids is None:
            self.cat_ids = self._coco_api.getCatIds()
        
        if self.img_ids is None:
            self.img_ids = self._coco_api.getImgIds()
        
        result_files = self.results2json(preds, outfile_prefix)
        eval_results = OrderedDict()
        
        if self.format_only:
            print(f"Results saved in {os.path.dirname(outfile_prefix)}")
            return eval_results
        
        print("Evaluating bbox...")
        
        try:
            with open(result_files['bbox'], 'r') as f:
                predictions = json.load(f)
            
            coco_dt = self._coco_api.loadRes(predictions)
            
        except (IndexError, json.JSONDecodeError):
            print("Error loading prediction results")
            return eval_results
        
        # Run COCO evaluation
        coco_eval = COCOeval(self._coco_api, coco_dt, 'bbox')
        coco_eval.params.catIds = self.cat_ids
        coco_eval.params.imgIds = self.img_ids
        coco_eval.params.maxDets = list(self.proposal_nums)
        
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Extract metrics
        coco_metric_names = {
            'mAP': 0, 'mAP_50': 1, 'mAP_75': 2,
            'mAP_s': 3, 'mAP_m': 4, 'mAP_l': 5,
            'AR@100': 6, 'AR@300': 7, 'AR@1000': 8,
            'AR_s@1000': 9, 'AR_m@1000': 10, 'AR_l@1000': 11
        }
        
        items = ['mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l']
        metric_items = self.metric_items if self.metric_items else items
        
        for item in metric_items:
            if item in coco_metric_names:
                val = coco_eval.stats[coco_metric_names[item]]
                eval_results[item] = float(f'{val:.3f}')
        
        # Print summary
        ap = coco_eval.stats[:6]
        print(f'bbox mAP: {ap[0]:.3f} {ap[1]:.3f} {ap[2]:.3f} '
              f'{ap[3]:.3f} {ap[4]:.3f} {ap[5]:.3f}')
        
        # Class-wise evaluation
        if self.classwise:
            self._evaluate_classwise(coco_eval, eval_results)
        
        # Cleanup
        if tmp_dir:
            import shutil
            shutil.rmtree(tmp_dir)
        
        return eval_results
    
    def _evaluate_classwise(self, coco_eval, eval_results: Dict):
        """Evaluate per-class metrics."""
        precisions = coco_eval.eval['precision']
        
        results_per_category = []
        for idx, cat_id in enumerate(self.cat_ids):
            cat_info = self._coco_api.loadCats(cat_id)[0]
            precision = precisions[:, :, idx, 0, -1]
            precision = precision[precision > -1]
            
            if precision.size:
                ap = np.mean(precision)
            else:
                ap = float('nan')
            
            category_result = [cat_info['name'], f'{ap:.3f}']
            eval_results[f'{cat_info["name"]}_precision'] = round(ap, 3)
            
            # Add IoU-specific results
            for iou_idx in [0, 5]:  # @50 and @75
                precision_iou = precisions[iou_idx, :, idx, 0, -1]
                precision_iou = precision_iou[precision_iou > -1]
                ap_iou = np.mean(precision_iou) if precision_iou.size else float('nan')
                category_result.append(f'{ap_iou:.3f}')
            
            # Add area-specific results
            for area_idx in [1, 2, 3]:  # small, medium, large
                precision_area = precisions[:, :, idx, area_idx, -1]
                precision_area = precision_area[precision_area > -1]
                ap_area = np.mean(precision_area) if precision_area.size else float('nan')
                category_result.append(f'{ap_area:.3f}')
            
            results_per_category.append(tuple(category_result))
        
        # Print table
        headers = ['Category', 'mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l']
        table_data = [headers] + results_per_category
        table = AsciiTable(table_data)
        print('\n' + table.table)


# Usage with your files
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="COCO bbox evaluation of a COCO-format prediction JSON")
    parser.add_argument("--pred", dest="preds_file", required=True, help="COCO-format predictions JSON")
    parser.add_argument("--gt", dest="ground_truth_file", required=True, help="COCO ground-truth JSON")
    args = parser.parse_args()
    preds_file = args.preds_file
    ground_truth_file = args.ground_truth_file
    
    # Load COCO format predictions
    with open(preds_file, 'r') as f:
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
        classwise=True
    )
    
    # Process and evaluate
    evaluator.process_predictions(predictions)
    results = evaluator.evaluate()
    
    print("\nFinal Evaluation Results:")
    for key, value in results.items():
        print(f"{key}: {value}")