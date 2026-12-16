#!/usr/bin/env python3
"""
Generate PR curves from existing fixed prediction JSON files
"""

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def generate_pr_curves_from_fixed_predictions(prediction_files, ground_truth_file, output_folder):
    """Generate PR curves from already fixed prediction JSON files."""
    
    os.makedirs(output_folder, exist_ok=True)
    all_results = []
    
    for pred_file in prediction_files:
        if not os.path.exists(pred_file):
            print(f"⚠️ File not found: {pred_file}")
            continue
        
        # Extract model name from filename
        filename = os.path.basename(pred_file)
        model_name = filename.replace('_fixed_predictions.json', '')
        print(f"\n🔍 Processing {model_name}...")
        
        # Load fixed predictions
        with open(pred_file, 'r') as f:
            predictions = json.load(f)
        print(f"  Loaded {len(predictions)} predictions")
        
        if not predictions:
            print(f"  ⚠️ No predictions found for {model_name}")
            continue
        
        try:
            # Initialize COCO evaluation
            coco_gt = COCO(ground_truth_file)
            coco_dt = coco_gt.loadRes(predictions)
            
            # Get category info
            cat_ids = coco_gt.getCatIds()
            category_id = cat_ids[0] if cat_ids else 1
            
            # Run evaluation
            coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
            coco_eval.params.catIds = [category_id]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            
            # Extract metrics
            metrics = {
                'model': model_name,
                'mAP': round(coco_eval.stats[0], 3),
                'mAP_50': round(coco_eval.stats[1], 3),
                'mAP_75': round(coco_eval.stats[2], 3),
                'mAP_s': round(coco_eval.stats[3], 3),
                'mAP_m': round(coco_eval.stats[4], 3),
                'mAP_l': round(coco_eval.stats[5], 3)
            }
            all_results.append(metrics)
            
            # Generate PR curve data
            iou_map = {round(iou, 2): idx for idx, iou in enumerate(coco_eval.params.iouThrs)}
            pr_data = []
            
            for iou_target in [0.5, 0.75]:
                iou_idx = iou_map[round(iou_target, 2)]
                precision = coco_eval.eval['precision'][iou_idx, :, 0, 0, 2]  # area=all, maxDets=100
                recall = coco_eval.params.recThrs
                
                for r_idx, (rec, prec) in enumerate(zip(recall, precision)):
                    pr_data.append({
                        'model': model_name,
                        'iou_threshold': f"{iou_target:.2f}",
                        'category_id': category_id,
                        'recall': rec,
                        'precision': prec if prec >= 0 else 0.0,
                        'recall_idx': r_idx
                    })
            
            # Save PR curve CSV
            df = pd.DataFrame(pr_data)
            csv_path = os.path.join(output_folder, f"{model_name}_pr_curves.csv")
            df.to_csv(csv_path, index=False)
            print(f"  ✅ Saved PR curve CSV: {csv_path}")
            
            # Plot PR curve
            plt.figure(figsize=(8, 6))
            for iou in ['0.50', '0.75']:
                df_iou = df[df['iou_threshold'] == iou]
                plt.plot(df_iou['recall'], df_iou['precision'], 
                        label=f'IoU {iou}', linewidth=2, marker='o', markersize=2)
            
            plt.xlabel("Recall", fontsize=12)
            plt.ylabel("Precision", fontsize=12)
            plt.title(f"PR Curve: {model_name}", fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xlim([0, 1])
            plt.ylim([0, 1])
            plt.tight_layout()
            
            plot_path = os.path.join(output_folder, f"{model_name}_pr_curve.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  📈 Saved PR plot: {plot_path}")
            print(f"  🎯 mAP@0.5: {metrics['mAP_50']}, mAP@0.75: {metrics['mAP_75']}")
            
        except Exception as e:
            print(f"  ❌ Error evaluating {model_name}: {e}")
    
    # Save comparison summary
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_path = os.path.join(output_folder, "model_comparison_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\n📊 Saved model comparison: {summary_path}")
        
        # Print summary table
        print("\n" + "="*70)
        print("MODEL COMPARISON SUMMARY")
        print("="*70)
        print(f"{'Model':<25} {'mAP':<8} {'mAP@0.5':<8} {'mAP@0.75':<8}")
        print("-"*70)
        for result in all_results:
            print(f"{result['model']:<25} {result['mAP']:<8} {result['mAP_50']:<8} {result['mAP_75']:<8}")
        
        # Generate comparison plot
        plt.figure(figsize=(12, 8))
        models = [r['model'] for r in all_results]
        map_50 = [r['mAP_50'] for r in all_results]
        map_75 = [r['mAP_75'] for r in all_results]
        
        x = range(len(models))
        width = 0.35
        
        plt.bar([i - width/2 for i in x], map_50, width, label='mAP@0.5', alpha=0.8)
        plt.bar([i + width/2 for i in x], map_75, width, label='mAP@0.75', alpha=0.8)
        
        plt.xlabel('Models')
        plt.ylabel('mAP Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x, [m.replace('_', '\n') for m in models], rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        comparison_plot = os.path.join(output_folder, "model_comparison.png")
        plt.savefig(comparison_plot, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 Saved comparison plot: {comparison_plot}")
    
    return all_results


def generate_combined_pr_plot(prediction_files, ground_truth_file, output_folder):
    """Generate a single plot with all models' PR curves."""
    
    plt.figure(figsize=(14, 10))
    colors = plt.cm.tab10(range(len(prediction_files)))
    
    for i, pred_file in enumerate(prediction_files):
        if not os.path.exists(pred_file):
            continue
            
        filename = os.path.basename(pred_file)
        model_name = filename.replace('_fixed_predictions.json', '')
        
        try:
            with open(pred_file, 'r') as f:
                predictions = json.load(f)
            
            if not predictions:
                continue
                
            coco_gt = COCO(ground_truth_file)
            coco_dt = coco_gt.loadRes(predictions)
            
            coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
            coco_eval.params.catIds = coco_gt.getCatIds()
            coco_eval.evaluate()
            coco_eval.accumulate()
            
            # Extract PR data for IoU 0.5
            iou_map = {round(iou, 2): idx for idx, iou in enumerate(coco_eval.params.iouThrs)}
            iou_idx = iou_map[0.5]
            precision = coco_eval.eval['precision'][iou_idx, :, 0, 0, 2]
            recall = coco_eval.params.recThrs
            
            # Plot
            plt.plot(recall, precision, label=f"{model_name} (mAP@0.5: {coco_eval.stats[1]:.3f})", 
                    color=colors[i], linewidth=2)
            
        except Exception as e:
            print(f"Error processing {model_name}: {e}")
    
    plt.xlabel("Recall", fontsize=14)
    plt.ylabel("Precision", fontsize=14)
    plt.title("PR Curves Comparison (IoU=0.5)", fontsize=16)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    
    combined_plot = os.path.join(output_folder, "combined_pr_curves.png")
    plt.savefig(combined_plot, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 Saved combined PR curves: {combined_plot}")


# Main execution
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Precision-recall curves (IoU 0.50/0.75) from COCO-format prediction JSON files")
    parser.add_argument("--gt", dest="ground_truth_file", required=True, help="COCO ground-truth JSON")
    parser.add_argument("--output", dest="output_folder", required=True, help="output folder")
    parser.add_argument("--pred", dest="prediction_files", nargs="+", required=True, help="prediction JSON files")
    args = parser.parse_args()
    prediction_files = args.prediction_files
    ground_truth_file = args.ground_truth_file
    output_folder = args.output_folder
    
    # Generate individual PR curves and metrics
    results = generate_pr_curves_from_fixed_predictions(
        prediction_files, 
        ground_truth_file, 
        output_folder
    )
    
    # Generate combined comparison plot
    generate_combined_pr_plot(
        prediction_files,
        ground_truth_file, 
        output_folder
    )
    
    print(f"\n🎉 All results saved to: {output_folder}")