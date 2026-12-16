import os
import torch
import numpy as np

# Fix for PyTorch 2.6 compatibility with SuperGradients
# Add safe globals for numpy operations
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar,
])

from super_gradients.training import Trainer
from super_gradients.training.datasets import YoloDarknetFormatDetectionDataset
from super_gradients.training.transforms.transforms import DetectionMosaic, DetectionRandomAffine, DetectionHSV, DetectionHorizontalFlip, DetectionPaddedRescale, DetectionStandardize, DetectionTargetsFormatTransform
from super_gradients.training.utils.collate_fn import DetectionCollateFN
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics_050
from super_gradients.training.models.detection_models.pp_yolo_e import PPYoloEPostPredictionCallback
from torch.utils.data import DataLoader

def train_fish_detection(dataset_root):
    """Simple YOLO-NAS-L training for fish detection with PyTorch 2.6 compatibility"""
    
    # Initialize trainer
    trainer = Trainer(experiment_name="fish_detection", ckpt_root_dir="./checkpoints")
    
    # Dataset paths (YOLO format: images/{train,test}, labels/{train,test} under dataset_root)
    train_imgs_dir = os.path.join(dataset_root, 'images', 'train')
    train_labels_dir = os.path.join(dataset_root, 'labels', 'train')
    val_imgs_dir = os.path.join(dataset_root, 'images', 'test')
    val_labels_dir = os.path.join(dataset_root, 'labels', 'test')
    
    # Check directories and file types with detailed breakdown
    def check_directory_detailed(path, name):
        if not os.path.exists(path):
            print(f"Error: {name} directory not found: {path}")
            return False
        
        all_files = [f for f in os.listdir(path) if not f.startswith('.')]
        
        # Count by extension
        extensions = {}
        for f in all_files:
            ext = os.path.splitext(f)[1].lower()
            extensions[ext] = extensions.get(ext, 0) + 1
        
        print(f"📁 {name}: {len(all_files)} total files")
        print(f"   Extensions breakdown: {extensions}")
        
        # For images, count valid image extensions
        if 'images' in name.lower():
            image_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            valid_images = [f for f in all_files if any(f.lower().endswith(ext) for ext in image_exts)]
            print(f"   → Valid images: {len(valid_images)}")
            return len(valid_images)
        else:
            # For labels, count txt files
            txt_files = [f for f in all_files if f.lower().endswith('.txt')]
            print(f"   → Valid labels: {len(txt_files)}")
            return len(txt_files)
    
    # Check each directory with detailed breakdown
    train_img_count = check_directory_detailed(train_imgs_dir, "Train images")
    train_label_count = check_directory_detailed(train_labels_dir, "Train labels") 
    val_img_count = check_directory_detailed(val_imgs_dir, "Val images")
    val_label_count = check_directory_detailed(val_labels_dir, "Val labels")
    
    print(f"\n📊 Summary:")
    print(f"Train: {train_img_count} images, {train_label_count} labels")
    print(f"Val: {val_img_count} images, {val_label_count} labels")
    
    if train_img_count == 0 or train_label_count == 0:
        print("❌ No valid files found!")
        return
    
    # Training transforms
    train_transforms = [
        DetectionMosaic(prob=0.5, input_dim=(640, 640)),
        DetectionRandomAffine(degrees=0, translate=0.1, scales=(0.5, 1.5), shear=0, target_size=(640, 640)),
        DetectionHSV(prob=0.5, hgain=5, sgain=30, vgain=30),
        DetectionHorizontalFlip(prob=0.5),
        DetectionPaddedRescale(input_dim=(640, 640)),
        DetectionStandardize(max_value=255),
        DetectionTargetsFormatTransform(max_targets=50, input_dim=(640, 640), output_format="LABEL_CXCYWH")
    ]
    
    # Validation transforms
    val_transforms = [
        DetectionPaddedRescale(input_dim=(640, 640)),
        DetectionStandardize(max_value=255),
        DetectionTargetsFormatTransform(max_targets=50, input_dim=(640, 640), output_format="LABEL_CXCYWH")
    ]
    
    # Create datasets
    train_dataset = YoloDarknetFormatDetectionDataset(
        data_dir=train_imgs_dir,
        images_dir="",  # Empty since data_dir already points to images
        labels_dir=train_labels_dir,
        classes=['fish'],
        input_dim=(640, 640),
        transforms=train_transforms,
        cache_annotations=True
    )
    
    val_dataset = YoloDarknetFormatDetectionDataset(
        data_dir=val_imgs_dir,
        images_dir="",  # Empty since data_dir already points to images  
        labels_dir=val_labels_dir,
        classes=['fish'],
        input_dim=(640, 640),
        transforms=val_transforms,
        cache_annotations=True
    )
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=8,  # Reduced for YOLO-NAS-L
        shuffle=True,
        num_workers=2,  # Reduced for Windows
        drop_last=True,
        pin_memory=True,
        collate_fn=DetectionCollateFN()
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        drop_last=False,
        pin_memory=True,
        collate_fn=DetectionCollateFN()
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Load YOLO-NAS-L model
    from super_gradients.training import models
    
    model = models.get(
        model_name="yolo_nas_l",
        num_classes=1,
        pretrained_weights="coco"
    )
    
    # Stock training parameters optimized for single class
    train_params = {
        # Basic training settings
        'max_epochs': 100,
        'initial_lr': 5e-4,
        'optimizer': 'AdamW',
        'optimizer_params': {'weight_decay': 0.0001},
        
        # Learning rate schedule
        'lr_mode': 'cosine',
        'cosine_final_lr_ratio': 0.1,
        'warmup_mode': 'linear_epoch_step',
        'warmup_initial_lr': 1e-6,
        'lr_warmup_epochs': 3,
        
        # Training stability
        'mixed_precision': True,
        'average_best_models': False,  # Disable to avoid PyTorch 2.6 issues
        'ema': True,
        'ema_params': {'decay': 0.9, 'decay_type': 'threshold'},
        'zero_weight_decay_on_bias_and_bn': True,
        
        # Loss and metrics
        'loss': PPYoloELoss(
            use_static_assigner=False,
            num_classes=1,
            reg_max=16
        ),
        'valid_metrics_list': [
            DetectionMetrics_050(
                score_thres=0.1,
                top_k_predictions=300,
                num_cls=1,
                normalize_targets=True,
                post_prediction_callback=PPYoloEPostPredictionCallback(
                    score_threshold=0.01,
                    nms_top_k=1000,
                    max_predictions=300,
                    nms_threshold=0.7
                )
            )
        ],
        'metric_to_watch': 'mAP@0.50',
        'greater_metric_to_watch_is_better': True,
        'save_ckpt_epoch_list': [25, 50, 75, 100],
        'save_tensorboard_to_file': True,
    }
    
    # Start training
    print("Starting fish detection training with YOLO-NAS-L...")
    print(f"Batch size: 8 (reduced for YOLO-NAS-L)")
    print(f"Training for {train_params['max_epochs']} epochs")
    
    try:
        trainer.train(
            model=model,
            training_params=train_params,
            train_loader=train_dataloader,
            valid_loader=val_dataloader
        )
        print("Training completed successfully! 🎉")
        print("Model saved in ./checkpoints/fish_detection/")
    except Exception as e:
        print(f"Training encountered an issue: {e}")
        print("However, your model may still be saved in the checkpoints directory.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train YOLO-NAS-L on FishDet-M (SuperGradients)")
    parser.add_argument("--dataset-root", required=True, help="FishDet-M dataset root in YOLO format (images/ and labels/ folders)")
    train_fish_detection(parser.parse_args().dataset_root)