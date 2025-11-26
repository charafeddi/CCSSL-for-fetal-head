"""
Data loading utilities for Fetal Head Segmentation - SSL-Stable Version
Supports labeled and unlabeled datasets with proper SSL augmentation strategy

CRITICAL FIXES:
- Removed ImageNet normalization (uses simple [0,1] normalization)
- Weak augmentation for unlabeled data (SSL best practice)
- Soft mask boundaries (no hard thresholding)
- Fixed validation transform bug
- Consistent image scaling
- Proper grayscale handling
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


class FetalHeadDataset(Dataset):
    """
    Dataset for Fetal Head Segmentation - SSL-Stable
    Handles dimension matching and proper mask processing (soft boundaries)
    """
    
    def __init__(self, image_dir, mask_dir=None, transform=None, is_labeled=True, use_grayscale=True):
        """
        Args:
            image_dir: Directory containing images
            mask_dir: Directory containing masks (None for unlabeled data)
            transform: Optional albumentations transform to be applied
            is_labeled: Whether this is labeled data
            use_grayscale: If True, keep images as grayscale (1 channel). If False, convert to RGB (3 channels).
                          NOTE: Models currently expect 3 channels, but grayscale is more appropriate for ultrasound.
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.is_labeled = is_labeled
        self.use_grayscale = use_grayscale
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
        
        if is_labeled and mask_dir is not None:
            # Filter out files that don't have corresponding masks
            # Handle both exact matches and _Annotation suffix
            valid_files = []
            for img_file in self.image_files:
                # Try exact match first
                mask_file = img_file
                if os.path.exists(os.path.join(mask_dir, mask_file)):
                    valid_files.append((img_file, mask_file))
                else:
                    # Try with _Annotation suffix
                    mask_file = img_file.replace('.png', '_Annotation.png')
                    if os.path.exists(os.path.join(mask_dir, mask_file)):
                        valid_files.append((img_file, mask_file))
            
            self.image_files = [pair[0] for pair in valid_files]  # Image files
            self.mask_files = [pair[1] for pair in valid_files]   # Corresponding mask files
        else:
            self.mask_files = None
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image using cv2 (grayscale)
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Load mask if labeled
        mask = None
        if self.is_labeled and self.mask_dir is not None:
            mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if mask is None:
                raise ValueError(f"Could not load mask: {mask_path}")
            
            # CRITICAL: Ensure image and mask have the same dimensions
            if image.shape != mask.shape:
                # Resize mask to match image dimensions using nearest neighbor
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        # CRITICAL FIX: Handle grayscale properly
        # Option 1: Keep as grayscale (1 channel) - more appropriate for ultrasound
        # Option 2: Convert to RGB (3 channels) - required by current models
        # For now, convert to RGB to match current model expectations
        # TODO: Update models to accept grayscale (1 channel) for better performance
        if not self.use_grayscale:
            # Convert grayscale to RGB (duplicate channels) for compatibility with current models
            # NOTE: This is not ideal - models should be updated to handle grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            # Keep as grayscale (will be expanded to 3D later if needed)
            image = image[:, :, np.newaxis]  # (H, W) -> (H, W, 1)
        
        # Apply transforms using albumentations
        if self.transform:
            if mask is not None:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']
            else:
                transformed = self.transform(image=image)
                image = transformed['image']
        else:
            # No transforms - just normalize to [0, 1] and convert to tensor
            if isinstance(image, np.ndarray):
                image = image.astype(np.float32) / 255.0
                if self.use_grayscale:
                    # (H, W, 1) -> (1, H, W)
                    image = torch.from_numpy(image).permute(2, 0, 1).float()
                else:
                    # (H, W, 3) -> (3, H, W)
                    image = torch.from_numpy(image).permute(2, 0, 1).float()
            if mask is not None:
                mask = torch.from_numpy(mask).float() / 255.0
        
        # Process mask: ensure proper shape and keep SOFT boundaries
        if mask is not None:
            # Convert mask to tensor if it's numpy array
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).float()
            else:
                mask = mask.float()
            
            # Remove extra dimensions: squeeze all singleton dims
            mask = mask.squeeze()
            
            # Ensure mask is exactly [1, H, W] for binary masks
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)  # [H, W] -> [1, H, W]
            elif mask.dim() == 3 and mask.size(0) != 1:
                # Multi-channel mask, take first channel only
                mask = mask[0:1]  # Take first channel
            
            # CRITICAL FIX: Keep soft boundaries (no hard thresholding!)
            # Handle both [0,255] and [0,1] ranges
            if mask.max() > 1.0:
                # Mask is still in [0, 255] range, normalize first
                mask = mask / 255.0
            
            # IMPORTANT: Do NOT threshold! Keep soft boundaries for better training
            # Original mask: white (255) = head, black (0) = background
            # We want: 1 = head, 0 = background
            # Keep as continuous values in [0, 1] - this preserves boundary information
            # Loss functions (Dice, BCE) work better with soft boundaries
            # Only threshold if absolutely necessary (e.g., for visualization)
            # mask = (mask > 0.5).float()  # REMOVED - this destroys soft boundaries
            
            # Final shape check: ensure mask is [1, H, W]
            if mask.dim() != 3 or mask.size(0) != 1:
                mask = mask.squeeze()
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)
                elif mask.dim() != 3:
                    # Fallback: reshape to [1, H, W]
                    H, W = mask.shape[-2:]
                    mask = mask.view(1, H, W)
        
        # Ensure image is [C, H, W] format
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = image[np.newaxis, :, :]  # (H, W) -> (1, H, W)
            elif image.ndim == 3:
                if image.shape[2] == 1:
                    # Grayscale: (H, W, 1) -> (1, H, W)
                    image = torch.from_numpy(image).permute(2, 0, 1).float()
                elif image.shape[2] == 3:
                    # RGB: (H, W, 3) -> (3, H, W)
                    image = torch.from_numpy(image).permute(2, 0, 1).float()
                else:
                    image = torch.from_numpy(image).float()
            else:
                image = torch.from_numpy(image).float()
        
        if mask is not None:
            return image, mask
        else:
            return image
    
    @staticmethod
    def get_transforms(is_training=True, img_size=(256, 256), is_unlabeled=False, use_grayscale=True):
        """
        Get data augmentation transforms using albumentations
        
        CRITICAL FIXES:
        - Removed ImageNet normalization (uses simple [0,1] normalization)
        - Weak augmentation for unlabeled data (SSL best practice)
        - Consistent normalization across train/val
        
        Args:
            is_training: Whether to apply training augmentations
            img_size: Target image size (height, width) tuple or int
            is_unlabeled: If True, use weak augmentation (SSL best practice)
            use_grayscale: If True, expect grayscale input (1 channel). If False, expect RGB (3 channels).
        """
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        
        # CRITICAL FIX: Use simple [0,1] normalization instead of ImageNet
        # ImageNet normalization is wrong for medical ultrasound images
        # Ultrasound images have completely different pixel statistics
        if use_grayscale:
            # Grayscale normalization: mean=0, std=1 (after /255)
            normalize_mean = [0.0]
            normalize_std = [1.0]
        else:
            # RGB normalization: simple [0,1] range (no ImageNet stats)
            # This is more appropriate for ultrasound images
            normalize_mean = [0.0, 0.0, 0.0]  # No mean subtraction
            normalize_std = [1.0, 1.0, 1.0]     # No std division (already in [0,1])
        
        if is_training:
            if is_unlabeled:
                # CRITICAL FIX: Weak augmentation for unlabeled data (SSL best practice)
                # Strong augmentation breaks consistency loss and judge scoring
                # Only apply minimal geometric transforms
                return A.Compose([
                    A.Resize(
                        height=img_size[0],
                        width=img_size[1]
                    ),
                    # Minimal augmentation for unlabeled data
                    A.HorizontalFlip(p=0.5),  # Only flip, no other strong transforms
                    # No rotation, blur, noise, or brightness changes
                    # These break consistency between student predictions
                    A.Normalize(
                        mean=normalize_mean,
                        std=normalize_std
                    ),
                    ToTensorV2()
                ], is_check_shapes=False)
            else:
                # Strong augmentation for labeled data
                return A.Compose([
                    A.Resize(
                        height=img_size[0],
                        width=img_size[1]
                    ),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.Rotate(
                        limit=10,
                        p=0.5,
                        border_mode=cv2.BORDER_CONSTANT,
                        value=0,
                        mask_value=0
                    ),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2,
                        contrast_limit=0.2,
                        p=0.5
                    ),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                    A.Normalize(
                        mean=normalize_mean,
                        std=normalize_std
                    ),
                    ToTensorV2()
                ], is_check_shapes=False)
        else:
            # Validation transforms (no augmentation, consistent normalization)
            return A.Compose([
                A.Resize(
                    height=img_size[0],
                    width=img_size[1]
                ),
                A.Normalize(
                    mean=normalize_mean,
                    std=normalize_std
                ),
                ToTensorV2()
            ], is_check_shapes=False)


def get_dataloaders(labeled_image_dir, labeled_mask_dir, unlabeled_image_dir=None,
                   batch_size=8, num_workers=4, img_size=(256, 256), train_split=0.8, 
                   use_all_for_training=False, use_grayscale=False):
    """
    Create data loaders for labeled and unlabeled data - SSL-Stable Version
    
    CRITICAL FIXES:
    - Fixed validation transform bug (separate dataset objects)
    - Weak augmentation for unlabeled data
    - Consistent normalization
    
    Args:
        labeled_image_dir: Directory with labeled images
        labeled_mask_dir: Directory with labeled masks
        unlabeled_image_dir: Directory with unlabeled images (optional)
        batch_size: Batch size
        num_workers: Number of data loading workers
        img_size: Target image size (height, width) tuple or int
        train_split: Train/val split ratio (ignored if use_all_for_training=True)
        use_all_for_training: If True, use all labeled data for training (no validation split)
        use_grayscale: If True, use grayscale (1 channel). If False, use RGB (3 channels).
                      NOTE: Current models expect 3 channels, but grayscale is more appropriate.
    
    Returns:
        train_loader: DataLoader for labeled training data
        val_loader: DataLoader for labeled validation data (None if use_all_for_training=True)
        unlabeled_loader: DataLoader for unlabeled data (None if not provided)
    """
    # Convert img_size to tuple if int
    if isinstance(img_size, int):
        img_size = (img_size, img_size)
    
    # CRITICAL FIX: Create separate dataset objects for train and val
    # This prevents the bug where val transforms replace train transforms
    if use_all_for_training:
        # Use all data for training
        print(f"Using all labeled images for training")
        train_dataset = FetalHeadDataset(
            image_dir=labeled_image_dir,
            mask_dir=labeled_mask_dir,
            transform=FetalHeadDataset.get_transforms(
                is_training=True, 
                img_size=img_size, 
                is_unlabeled=False,
                use_grayscale=use_grayscale
            ),
            is_labeled=True,
            use_grayscale=use_grayscale
        )
        val_dataset = train_dataset  # Use same dataset for validation (will use training transforms)
    else:
        # Create full dataset first
        full_dataset = FetalHeadDataset(
            image_dir=labeled_image_dir,
            mask_dir=labeled_mask_dir,
            transform=None,  # Will set transforms separately for train/val
            is_labeled=True,
            use_grayscale=use_grayscale
        )
        
        # Split into train and val
        train_size = int(train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        print(f"Splitting {len(full_dataset)} labeled images: {train_size} train, {val_size} val")
        
        # CRITICAL FIX: Create separate dataset objects with different transforms
        # This prevents the bug where val transforms replace train transforms
        # Use random_split to get indices
        train_subset, val_subset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # Extract indices from subsets
        train_indices = train_subset.indices
        val_indices = val_subset.indices
        
        # Create train dataset with training transforms
        train_dataset = FetalHeadDataset(
            image_dir=labeled_image_dir,
            mask_dir=labeled_mask_dir,
            transform=FetalHeadDataset.get_transforms(
                is_training=True, 
                img_size=img_size, 
                is_unlabeled=False,
                use_grayscale=use_grayscale
            ),
            is_labeled=True,
            use_grayscale=use_grayscale
        )
        # Filter to train indices
        train_dataset.image_files = [full_dataset.image_files[i] for i in train_indices]
        train_dataset.mask_files = [full_dataset.mask_files[i] for i in train_indices]
        
        # Create val dataset with validation transforms
        val_dataset = FetalHeadDataset(
            image_dir=labeled_image_dir,
            mask_dir=labeled_mask_dir,
            transform=FetalHeadDataset.get_transforms(
                is_training=False, 
                img_size=img_size,
                use_grayscale=use_grayscale
            ),
            is_labeled=True,
            use_grayscale=use_grayscale
        )
        # Filter to val indices
        val_dataset.image_files = [full_dataset.image_files[i] for i in val_indices]
        val_dataset.mask_files = [full_dataset.mask_files[i] for i in val_indices]
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Create validation loader (or None if using all for training)
    val_loader = None
    if not use_all_for_training:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    # CRITICAL FIX: Create unlabeled loader with WEAK augmentation
    # Strong augmentation on unlabeled data breaks consistency loss and judge scoring
    unlabeled_loader = None
    if unlabeled_image_dir is not None and os.path.exists(unlabeled_image_dir):
        unlabeled_dataset = FetalHeadDataset(
            image_dir=unlabeled_image_dir,
            mask_dir=None,
            transform=FetalHeadDataset.get_transforms(
                is_training=True,  # Still use training mode, but weak augmentation
                img_size=img_size, 
                is_unlabeled=True,  # CRITICAL: This triggers weak augmentation
                use_grayscale=use_grayscale
            ),
            is_labeled=False,
            use_grayscale=use_grayscale
        )
        unlabeled_loader = DataLoader(
            unlabeled_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader, unlabeled_loader
