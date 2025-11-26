"""
Evaluation script for CC-SSL models
"""

import torch
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import UNet, SwinUNet, GeomAwareUNet
from models.teacher import TeacherModel
from data import FetalHeadDataset
from utils import SegmentationMetrics


def evaluate_model(model, test_loader, device, use_comprehensive_metrics=True):
    """
    Evaluate model on test set
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        device: Device to run on
        use_comprehensive_metrics: If True, compute all metrics (Dice, IoU, HD95, ASD)
    
    Returns:
        dict: Dictionary with all metrics
    """
    model.eval()
    
    if use_comprehensive_metrics:
        metrics_calc = SegmentationMetrics(voxel_spacing=None)  # Use pixel units
        all_metrics = {
            'dice': [],
            'iou': [],
            'hd95': [],
            'asd': []
        }
    else:
        # Fallback to basic metrics only
        total_dice = 0.0
        total_iou = 0.0
    
    num_batches = 0
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)
            
            predictions = model(images)
            
            if use_comprehensive_metrics:
                batch_metrics = metrics_calc.compute_all_metrics(predictions, masks)
                all_metrics['dice'].append(batch_metrics['dice'])
                all_metrics['iou'].append(batch_metrics['iou'])
                if not np.isnan(batch_metrics['hd95']):
                    all_metrics['hd95'].append(batch_metrics['hd95'])
                if not np.isnan(batch_metrics['asd']):
                    all_metrics['asd'].append(batch_metrics['asd'])
            else:
                from utils import compute_dice, compute_iou
                dice = compute_dice(predictions, masks)
                iou = compute_iou(predictions, masks)
                total_dice += dice
                total_iou += iou
            
            num_batches += 1
    
    if use_comprehensive_metrics:
        return {
            'dice': np.mean(all_metrics['dice']),
            'iou': np.mean(all_metrics['iou']),
            'hd95': np.mean(all_metrics['hd95']) if all_metrics['hd95'] else float('nan'),
            'asd': np.mean(all_metrics['asd']) if all_metrics['asd'] else float('nan')
        }
    else:
        return {
            'dice': total_dice / num_batches,
            'iou': total_iou / num_batches
        }


def main():
    parser = argparse.ArgumentParser(description='Evaluate CC-SSL Model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--test_image_dir', type=str, required=True, help='Test images directory')
    parser.add_argument('--test_mask_dir', type=str, required=True, help='Test masks directory')
    parser.add_argument('--model_type', type=str, choices=['teacher', 'student_a', 'student_b', 'student_c'],
                       default='teacher', help='Which model to evaluate')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256], 
                       help='Image size [height, width] (default: [256, 256])')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--swin_pretrained', action='store_true', 
                       help='Use pretrained weights for Swin-UNet')
    parser.add_argument('--swin_pretrained_path', type=str, default=None,
                       help='Path to local pretrained weights for Swin-UNet')
    
    args = parser.parse_args()
    
    # Convert img_size to tuple if it's a list
    if isinstance(args.img_size, list):
        if len(args.img_size) == 1:
            args.img_size = (args.img_size[0], args.img_size[0])
        else:
            args.img_size = tuple(args.img_size)
    elif isinstance(args.img_size, int):
        args.img_size = (args.img_size, args.img_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Initialize model based on type (images are RGB - 3 channels)
    if args.model_type == 'teacher':
        # Initialize with student A, then load teacher weights
        student = UNet(n_channels=3, n_classes=1).to(device)
        teacher = TeacherModel(student).to(device)
        teacher.load_state_dict(checkpoint['teacher'])
        model = teacher
    elif args.model_type == 'student_a':
        model = UNet(n_channels=3, n_classes=1).to(device)
        model.load_state_dict(checkpoint['students']['A'])
    elif args.model_type == 'student_b':
        swin_pretrained_path = getattr(args, 'swin_pretrained_path', None)
        swin_pretrained = getattr(args, 'swin_pretrained', False)
        model = SwinUNet(in_channels=3, num_classes=1, 
                        pretrained=swin_pretrained,
                        pretrained_path=swin_pretrained_path).to(device)
        model.load_state_dict(checkpoint['students']['B'])
    elif args.model_type == 'student_c':
        model = GeomAwareUNet(n_channels=3, n_classes=1).to(device)
        model.load_state_dict(checkpoint['students']['C'])
    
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
    
    # Evaluate
    print(f"Evaluating {args.model_type}...")
    metrics = evaluate_model(model, test_loader, device, use_comprehensive_metrics=True)
    
    print(f"\nResults:")
    print(f"Dice Coefficient: {metrics['dice']:.4f}")
    print(f"IoU: {metrics['iou']:.4f}")
    if 'hd95' in metrics and not np.isnan(metrics['hd95']):
        print(f"HD95: {metrics['hd95']:.4f}")
    if 'asd' in metrics and not np.isnan(metrics['asd']):
        print(f"ASD: {metrics['asd']:.4f}")


if __name__ == '__main__':
    main()

