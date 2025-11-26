"""
Test script for CC-SSL models
Tests all students and teacher, generates predictions and visualizations
"""

import torch
import argparse
import os
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from models import UNet, SwinUNet, GeomAwareUNet
from models.teacher import TeacherModel
from data import FetalHeadDataset
from utils import SegmentationMetrics
import numpy as np


def visualize_predictions(model, test_loader, device, save_dir, num_samples=10, model_name="model"):
    """
    Visualize predictions and save them
    
    Args:
        model: Model to test
        test_loader: Test data loader
        device: Device to run on
        save_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        model_name: Name of the model for saving
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    sample_count = 0
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Visualizing {model_name}"):
            if sample_count >= num_samples:
                break
                
            images = images.to(device)
            masks = masks.to(device)
            
            predictions = model(images)
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                # Get tensors
                img = images[i].cpu()
                mask = masks[i].cpu()
                pred = predictions[i].cpu()
                
                # Convert image from RGB to grayscale for display
                if img.shape[0] == 3:
                    img_display = img.permute(1, 2, 0).numpy()
                    # Denormalize if normalized
                    if img_display.min() < 0:
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_display = img_display * std + mean
                    img_display = np.clip(img_display, 0, 1)
                    # Convert to grayscale
                    img_display = 0.299 * img_display[:, :, 0] + 0.587 * img_display[:, :, 1] + 0.114 * img_display[:, :, 2]
                else:
                    img_display = img.squeeze().numpy()
                
                # Convert mask and prediction to numpy
                mask_np = mask.squeeze().numpy()
                pred_np = (pred.squeeze().numpy() > 0.5).astype(np.float32)
                
                # Create visualization
                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                
                # Original image
                axes[0].imshow(img_display, cmap='gray')
                axes[0].set_title('Input Image')
                axes[0].axis('off')
                
                # Ground truth mask
                axes[1].imshow(mask_np, cmap='gray')
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                
                # Prediction
                axes[2].imshow(pred_np, cmap='gray')
                axes[2].set_title('Prediction')
                axes[2].axis('off')
                
                # Overlay
                overlay = img_display.copy()
                overlay = np.stack([overlay, overlay, overlay], axis=-1)
                # Red for ground truth
                overlay[mask_np > 0.5, 0] = 1.0
                overlay[mask_np > 0.5, 1] = 0.0
                overlay[mask_np > 0.5, 2] = 0.0
                # Green for prediction
                overlay[pred_np > 0.5, 0] = 0.0
                overlay[pred_np > 0.5, 1] = 1.0
                overlay[pred_np > 0.5, 2] = 0.0
                # Yellow for intersection
                intersection = (mask_np > 0.5) & (pred_np > 0.5)
                overlay[intersection, 0] = 1.0
                overlay[intersection, 1] = 1.0
                overlay[intersection, 2] = 0.0
                
                axes[3].imshow(overlay)
                axes[3].set_title('Overlay (Red=GT, Green=Pred, Yellow=Intersection)')
                axes[3].axis('off')
                
                # Compute metrics
                metrics_calc = SegmentationMetrics(voxel_spacing=None)
                metrics = metrics_calc.compute_all_metrics(
                    pred.unsqueeze(0), 
                    mask.unsqueeze(0)
                )
                
                title = f'{model_name} - Dice: {metrics["dice"]:.4f}, IoU: {metrics["iou"]:.4f}'
                if not np.isnan(metrics['hd95']):
                    title += f', HD95: {metrics["hd95"]:.2f}'
                if not np.isnan(metrics['asd']):
                    title += f', ASD: {metrics["asd"]:.2f}'
                
                plt.suptitle(title, fontsize=12)
                plt.tight_layout()
                
                # Save
                save_path = os.path.join(save_dir, f'{model_name}_sample_{sample_count:03d}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1


def test_model(model, test_loader, device, model_name="model"):
    """
    Test model and return comprehensive metrics
    
    Args:
        model: Model to test
        test_loader: Test data loader
        device: Device to run on
        model_name: Name of the model
    
    Returns:
        dict: Dictionary with all metrics (Dice, IoU, HD95, ASD)
    """
    model.eval()
    
    metrics_calc = SegmentationMetrics(voxel_spacing=None)  # Use pixel units
    all_metrics = {
        'dice': [],
        'iou': [],
        'hd95': [],
        'asd': []
    }
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc=f"Testing {model_name}"):
            images = images.to(device)
            masks = masks.to(device)
            
            predictions = model(images)
            
            # Compute all metrics
            batch_metrics = metrics_calc.compute_all_metrics(predictions, masks)
            all_metrics['dice'].append(batch_metrics['dice'])
            all_metrics['iou'].append(batch_metrics['iou'])
            if not np.isnan(batch_metrics['hd95']):
                all_metrics['hd95'].append(batch_metrics['hd95'])
            if not np.isnan(batch_metrics['asd']):
                all_metrics['asd'].append(batch_metrics['asd'])
    
    return {
        'dice': np.mean(all_metrics['dice']),
        'iou': np.mean(all_metrics['iou']),
        'hd95': np.mean(all_metrics['hd95']) if all_metrics['hd95'] else float('nan'),
        'asd': np.mean(all_metrics['asd']) if all_metrics['asd'] else float('nan'),
        'model_name': model_name
    }


def main():
    parser = argparse.ArgumentParser(description='Test CC-SSL Models')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--test_image_dir', type=str, required=True, help='Test images directory')
    parser.add_argument('--test_mask_dir', type=str, required=True, help='Test masks directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256], 
                       help='Image size [height, width] (default: [256, 256])')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--save_dir', type=str, default='test_results', help='Directory to save results')
    parser.add_argument('--num_visualizations', type=int, default=10, help='Number of samples to visualize')
    parser.add_argument('--test_all', action='store_true', help='Test all models (students + teacher)')
    parser.add_argument('--swin_pretrained', action='store_true', 
                       help='Use pretrained weights for Swin-UNet')
    parser.add_argument('--swin_pretrained_path', type=str, default=None,
                       help='Path to local pretrained weights for Swin-UNet')
    
    args = parser.parse_args()
    
    # Convert img_size to tuple
    if isinstance(args.img_size, list):
        if len(args.img_size) == 1:
            args.img_size = (args.img_size[0], args.img_size[0])
        else:
            args.img_size = tuple(args.img_size)
    elif isinstance(args.img_size, int):
        args.img_size = (args.img_size, args.img_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Create test dataset
    test_dataset = FetalHeadDataset(
        image_dir=args.test_image_dir,
        mask_dir=args.test_mask_dir,
        transform=FetalHeadDataset.get_transforms(is_training=False, img_size=args.img_size),
        is_labeled=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    results = {}
    
    if args.test_all:
        # Test all models
        # Check for local pretrained weights
        swin_pretrained_path = getattr(args, 'swin_pretrained_path', None)
        swin_pretrained = getattr(args, 'swin_pretrained', False)
        
        models_to_test = {
            'Student_A': (UNet(n_channels=3, n_classes=1), 'A'),
            'Student_B': (SwinUNet(in_channels=3, num_classes=1, 
                                  pretrained=swin_pretrained,
                                  pretrained_path=swin_pretrained_path), 'B'),
            'Student_C': (GeomAwareUNet(n_channels=3, n_classes=1), 'C'),
            'Teacher': (None, None)  # Will be handled separately
        }
        
        for model_name, (model, key) in models_to_test.items():
            if model_name == 'Teacher':
                # Initialize teacher
                student = UNet(n_channels=3, n_classes=1).to(device)
                teacher = TeacherModel(student).to(device)
                teacher.load_state_dict(checkpoint['teacher'])
                model = teacher
            else:
                model = model.to(device)
                model.load_state_dict(checkpoint['students'][key])
            
            print(f"\n{'='*60}")
            print(f"Testing {model_name}")
            print(f"{'='*60}")
            
            # Test
            metrics = test_model(model, test_loader, device, model_name)
            results[model_name] = metrics
            
            # Visualize
            vis_dir = os.path.join(args.save_dir, f'{model_name}_visualizations')
            visualize_predictions(model, test_loader, device, vis_dir, 
                               args.num_visualizations, model_name)
            
            print(f"{model_name} - Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}", end='')
            if 'hd95' in metrics and not np.isnan(metrics['hd95']):
                print(f", HD95: {metrics['hd95']:.4f}", end='')
            if 'asd' in metrics and not np.isnan(metrics['asd']):
                print(f", ASD: {metrics['asd']:.4f}", end='')
            print()
    else:
        # Test only teacher
        student = UNet(n_channels=3, n_classes=1).to(device)
        teacher = TeacherModel(student).to(device)
        teacher.load_state_dict(checkpoint['teacher'])
        
        print(f"\n{'='*60}")
        print(f"Testing Teacher")
        print(f"{'='*60}")
        
        metrics = test_model(teacher, test_loader, device, "Teacher")
        results['Teacher'] = metrics
        
        vis_dir = os.path.join(args.save_dir, 'Teacher_visualizations')
        visualize_predictions(teacher, test_loader, device, vis_dir, 
                           args.num_visualizations, "Teacher")
        
        print(f"Teacher - Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}", end='')
        if 'hd95' in metrics and not np.isnan(metrics['hd95']):
            print(f", HD95: {metrics['hd95']:.4f}", end='')
        if 'asd' in metrics and not np.isnan(metrics['asd']):
            print(f", ASD: {metrics['asd']:.4f}", end='')
        print()
    
    # Save results summary
    results_file = os.path.join(args.save_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("Test Results Summary\n")
        f.write("="*60 + "\n\n")
        for model_name, metrics in results.items():
            f.write(f"{model_name}:\n")
            f.write(f"  Dice Coefficient: {metrics['dice']:.4f}\n")
            f.write(f"  IoU: {metrics['iou']:.4f}\n")
            if 'hd95' in metrics and not np.isnan(metrics['hd95']):
                f.write(f"  HD95: {metrics['hd95']:.4f}\n")
            if 'asd' in metrics and not np.isnan(metrics['asd']):
                f.write(f"  ASD: {metrics['asd']:.4f}\n")
            f.write("\n")
    
    print(f"\nResults saved to {args.save_dir}")
    print(f"Visualizations saved to {os.path.join(args.save_dir, '*_visualizations')}")


if __name__ == '__main__':
    main()

