""" 
Prediction script for unlabeled images
Tests all models (Students A, B, and Teacher) on unlabeled images
Teacher performs hard copy from best student before prediction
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
import cv2

from models import UNet, SwinUNet
from models.teacher import CrossAttentionTeacher
from data import FetalHeadDataset
from judge.ds_af import DualScoringJudge


def find_best_student(checkpoint, device):
    """
    Find the best student based on validation loss or quality scores
    
    Returns:
        tuple: (best_student_name, best_student_model, best_quality)
    """
    # Check if we have validation losses in checkpoint
    if 'history' in checkpoint:
        history = checkpoint['history']
        if 'student_a_val_loss' in history and len(history['student_a_val_loss']) > 0:
            # Find student with lowest validation loss
            val_losses = {
                'A': history['student_a_val_loss'][-1] if history['student_a_val_loss'] else float('inf'),
                'B': history['student_b_val_loss'][-1] if history['student_b_val_loss'] else float('inf')
            }
            if 'student_c_val_loss' in history:
                val_losses['C'] = history['student_c_val_loss'][-1] if history['student_c_val_loss'] else float('inf')
            best_name = min(val_losses.keys(), key=lambda k: val_losses[k])
            print(f"Best student based on validation loss: {best_name} (loss: {val_losses[best_name]:.4f})")
            return best_name, None, None
    
    # Fallback: use Student A as default
    print("No validation history found, using Student A as default")
    return 'A', None, None


def print_teacher_info(teacher, best_student_name):
    """
    Print information about teacher model
    
    Args:
        teacher: Teacher model
        best_student_name: Name of the best student (for reference)
    
    Note:
        Teacher now learns from pseudo-labels, not weight copying.
        The teacher in the checkpoint should already be trained on best student's pseudo-labels.
    """
    print(f"Teacher model loaded (Cross-Attention Teacher Network)")
    print(f"Best student during training: {best_student_name}")
    print(f"Note: Teacher learns from pseudo-labels, not weight copying")
    print(f"All students contribute through their predictions")


def visualize_predictions_unlabeled(model, dataloader, device, save_dir, model_name, num_samples=20):
def build_teacher_from_checkpoint(args, device, checkpoint):
    key = 'teacher' if args.teacher_variant == 'live' else 'teacher_ema'
    if key not in checkpoint:
        raise KeyError(f"Checkpoint does not contain '{key}' weights.")
    teacher = CrossAttentionTeacher(
        in_channels=3,
        num_classes=1,
        base_channels=args.teacher_base_channels,
        num_students=2,
        student_channels=args.teacher_student_channels,
        proj_channels=args.teacher_proj_channels,
        num_heads=args.teacher_cross_heads,
        num_fusion_blocks=args.teacher_num_fusion_blocks,
        bilinear=False
    ).to(device)
    teacher.load_state_dict(checkpoint[key])
    teacher.eval()
    return teacher
    """
    Visualize predictions on unlabeled images
    
    Args:
        model: Model to test
        dataloader: DataLoader for unlabeled images
        device: Device to run on
        save_dir: Directory to save visualizations
        model_name: Name of the model
        num_samples: Number of samples to visualize
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    sample_count = 0
    
    with torch.no_grad():
        for batch_idx, images in enumerate(tqdm(dataloader, desc=f"Predicting {model_name}")):
            if sample_count >= num_samples:
                break
            
            # Handle tuple return (some datasets return (image,))
            if isinstance(images, tuple):
                images = images[0]
            
            images = images.to(device)
            # Models output logits, convert to probabilities
            predictions_logits = model(images)
            predictions = torch.sigmoid(predictions_logits)
            
            # Convert predictions to numpy for visualization
            predictions_np = predictions.cpu().numpy()
            images_np = images.cpu().numpy()
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                # Denormalize image (ImageNet normalization)
                img = images_np[i].transpose(1, 2, 0)
                img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img = np.clip(img, 0, 1)
                
                # Convert RGB to grayscale for display
                if img.shape[2] == 3:
                    img_gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                else:
                    img_gray = (img[:, :, 0] * 255).astype(np.uint8)
                
                # Get prediction mask
                pred_mask = predictions_np[i, 0] if predictions_np.shape[1] == 1 else predictions_np[i]
                pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
                
                # Create visualization
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                # Original image
                axes[0].imshow(img_gray, cmap='gray')
                axes[0].set_title('Original Image')
                axes[0].axis('off')
                
                # Prediction mask
                axes[1].imshow(pred_mask, cmap='gray')
                axes[1].set_title(f'{model_name} Prediction')
                axes[1].axis('off')
                
                # Overlay
                overlay = img_gray.copy()
                overlay_colored = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
                pred_colored = (pred_mask > 127).astype(np.uint8)
                overlay_colored[:, :, 1] = np.maximum(overlay_colored[:, :, 1], pred_colored * 255)
                overlay_colored[:, :, 0] = np.minimum(overlay_colored[:, :, 0], 255 - pred_colored * 200)
                
                axes[2].imshow(overlay_colored)
                axes[2].set_title('Overlay (Green = Prediction)')
                axes[2].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f'{model_name}_sample_{sample_count:03d}.png'), 
                           dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1


def compute_quality_scores(predictions_list, images, judge, student_names):
    """
    Compute quality scores for predictions using the judge
    
    Args:
        predictions_list: List of prediction tensors from all students
        images: Input images
        judge: DualScoringJudge instance
    
    Returns:
        dict: Quality scores per model
    """
    judge.eval()
    with torch.no_grad():
        scores = judge(predictions_list, images)
        best_indices, best_scores = judge.select_best(scores)
    
    # Average scores per model
    avg_scores = scores.mean(dim=0).cpu().numpy()
    
    scores_dict = {
        name: float(avg_scores[idx])
        for idx, name in enumerate(student_names)
    }
    scores_dict['best_avg'] = float(best_scores.mean().item())
    return scores_dict


def main():
    parser = argparse.ArgumentParser(description='Predict on Unlabeled Images with All Models')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--unlabeled_image_dir', type=str, required=True, 
                       help='Directory with unlabeled images')
    parser.add_argument('--save_dir', type=str, default='predictions_unlabeled',
                       help='Directory to save predictions')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--img_size', type=int, nargs='+', default=[256, 256],
                       help='Image size [height, width]')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of samples to visualize per model')
    parser.add_argument('--swin_pretrained', action='store_true',
                       help='Use pretrained weights for Swin-UNet')
    parser.add_argument('--swin_pretrained_path', type=str, default=None,
                       help='Path to local pretrained weights for Swin-UNet')
    parser.add_argument('--teacher_variant', type=str, default='live',
                       choices=['live', 'ema'],
                       help='Which teacher weights to use (live or EMA)')
    parser.add_argument('--teacher_base_channels', type=int, default=64)
    parser.add_argument('--teacher_proj_channels', type=int, default=64)
    parser.add_argument('--teacher_student_channels', type=int, default=64)
    parser.add_argument('--teacher_cross_heads', type=int, default=4)
    parser.add_argument('--teacher_num_fusion_blocks', type=int, default=2)
    parser.add_argument('--skip_hard_copy', action='store_true',
                       help='Skip hard copy step (use teacher as-is)')
    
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
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    # weights_only=False needed for PyTorch 2.6+ (checkpoint contains numpy objects)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Find best student
    best_student_name, _, _ = find_best_student(checkpoint, device)
    
    # Initialize all models
    print("Initializing models...")
    students = {
        'A': UNet(n_channels=3, n_classes=1).to(device),
        'B': SwinUNet(in_channels=3, num_classes=1,
                     pretrained=args.swin_pretrained,
                     pretrained_path=args.swin_pretrained_path).to(device)
    }
    student_names = list(students.keys())
    
    # Load student weights
    for name, model in students.items():
        if 'students' in checkpoint and name in checkpoint['students']:
            model.load_state_dict(checkpoint['students'][name])
            print(f"✓ Loaded Student {name} weights")
        else:
            print(f"⚠ Warning: No weights found for Student {name}")
    
    # Initialize teacher
    teacher = build_teacher_from_checkpoint(args, device, checkpoint)
    
    # Print teacher information
    # Note: Teacher now learns from pseudo-labels during training, not weight copying
    print(f"\nTeacher Model Information:")
    print_teacher_info(teacher, best_student_name)
    if args.skip_hard_copy:
        print("(Note: --skip_hard_copy is deprecated, teacher uses pseudo-label learning)")
    
    # Initialize judge for quality scoring
    judge = DualScoringJudge().to(device)
    judge.eval()
    
    # Create unlabeled dataset
    print(f"\nLoading unlabeled images from {args.unlabeled_image_dir}...")
    unlabeled_dataset = FetalHeadDataset(
        image_dir=args.unlabeled_image_dir,
        mask_dir=None,  # No masks for unlabeled
        transform=FetalHeadDataset.get_transforms(is_training=False, img_size=args.img_size),
        is_labeled=False
    )
    
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"Found {len(unlabeled_dataset)} unlabeled images")
    
    # Run predictions for all models
    print("\n" + "="*60)
    print("Running predictions on all models...")
    print("="*60)
    
    models_to_test = {
        'Student_A': students['A'],
        'Student_B': students['B'],
        'Teacher': teacher
    }
    
    all_predictions = {}
    quality_scores_all = {name: [] for name in student_names}
    
    # First pass: collect predictions and compute quality scores
    print("\nCollecting predictions and computing quality scores...")
    with torch.no_grad():
        for batch_idx, images in enumerate(tqdm(unlabeled_loader, desc="Processing batches")):
            if isinstance(images, tuple):
                images = images[0]
            images = images.to(device)
            
            # Get predictions from all students (models output logits)
            student_preds = {}
            for name, model in students.items():
                model.eval()
                logits = model(images)
                student_preds[name] = torch.sigmoid(logits)  # Convert to probabilities for judge
            
            # Compute quality scores
            predictions_list = [student_preds[name] for name in student_names]
            scores = compute_quality_scores(predictions_list, images, judge, student_names)
            
            for name in student_names:
                quality_scores_all[name].append(scores[name])
    
    # Print average quality scores
    print("\n" + "="*60)
    print("Average Quality Scores (across all unlabeled images):")
    print("="*60)
    for name in student_names:
        avg_score = np.mean(quality_scores_all[name])
        print(f"Student {name}: {avg_score:.4f}")
    
    # Generate visualizations for each model
    print("\n" + "="*60)
    print("Generating visualizations...")
    print("="*60)
    
    for model_name, model in models_to_test.items():
        print(f"\nVisualizing {model_name}...")
        vis_dir = os.path.join(args.save_dir, f'{model_name}_predictions')
        visualize_predictions_unlabeled(
            model, unlabeled_loader, device, vis_dir, model_name, args.num_samples
        )
        print(f"✓ Saved visualizations to {vis_dir}")
    
    print("\n" + "="*60)
    print("Prediction complete!")
    print(f"Results saved to: {args.save_dir}")
    print("="*60)


if __name__ == '__main__':
    main()

