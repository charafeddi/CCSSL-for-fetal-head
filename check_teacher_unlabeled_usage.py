"""
Check if teacher is actually learning from unlabeled data during training.
This diagnoses the user's concern that teacher might only be training on labeled data.
"""

import torch
import yaml
import os

def check_config(config_path='config.yaml'):
    """Check config for flags that disable unlabeled data."""
    print("="*60)
    print("CHECKING CONFIG FOR UNLABELED DATA USAGE")
    print("="*60)
    
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Check teacher_pretrain_only
    teacher_pretrain_only = config.get('teacher_pretrain_only', False)
    print(f"\n1. teacher_pretrain_only: {teacher_pretrain_only}")
    if teacher_pretrain_only:
        print("   ⚠️  WARNING: teacher_pretrain_only is True!")
        print("   → This DISABLES unlabeled data for teacher")
        print("   → Teacher will only train on labeled data")
    else:
        print("   ✓ teacher_pretrain_only is False (unlabeled data enabled)")
    
    # Check unlabeled_image_dir
    unlabeled_dir = config.get('data', {}).get('unlabeled_image_dir', None)
    print(f"\n2. unlabeled_image_dir: {unlabeled_dir}")
    if unlabeled_dir and os.path.exists(unlabeled_dir):
        num_files = len([f for f in os.listdir(unlabeled_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        print(f"   ✓ Directory exists with {num_files} images")
    else:
        print(f"   ⚠️  WARNING: Directory not found or empty!")
        print("   → No unlabeled data available")
    
    # Check warmup_epochs
    warmup_epochs = config.get('training', {}).get('warmup_epochs', 0)
    print(f"\n3. warmup_epochs: {warmup_epochs}")
    print(f"   → During warmup (epochs 0-{warmup_epochs-1}), pseudo-label learning is SKIPPED")
    print(f"   → Teacher still processes unlabeled data but doesn't learn from it")
    
    # Check teacher_pl_weight
    teacher_pl_weight = config.get('teacher', {}).get('teacher_pl_weight', None)
    teacher_pl_weight_max = config.get('teacher', {}).get('teacher_pl_weight_max', None)
    print(f"\n4. teacher_pl_weight: {teacher_pl_weight}")
    print(f"   teacher_pl_weight_max: {teacher_pl_weight_max}")
    if teacher_pl_weight is None:
        print("   ⚠️  WARNING: teacher_pl_weight not set in config!")
        print("   → Will use default (check trainer code)")
    elif teacher_pl_weight == 0:
        print("   ⚠️  WARNING: teacher_pl_weight is 0!")
        print("   → Teacher will NOT learn from pseudo-labels")
    
    # Check recovery_mode
    recovery_mode = config.get('recovery_mode', False)
    print(f"\n5. recovery_mode: {recovery_mode}")
    if recovery_mode:
        print("   ⚠️  WARNING: recovery_mode is True!")
        print("   → This DISABLES KD/consistency (unlabeled learning)")
        recovery_epochs = config.get('recovery_epochs', 8)
        print(f"   → Will run for {recovery_epochs} epochs")
    
    print("\n" + "="*60)
    print("DIAGNOSIS:")
    print("="*60)
    
    issues = []
    if teacher_pretrain_only:
        issues.append("teacher_pretrain_only=True (disables unlabeled data)")
    if not unlabeled_dir or not os.path.exists(unlabeled_dir):
        issues.append("unlabeled_image_dir not found or empty")
    if teacher_pl_weight == 0:
        issues.append("teacher_pl_weight=0 (no pseudo-label learning)")
    if recovery_mode:
        issues.append("recovery_mode=True (disables unlabeled learning)")
    
    if issues:
        print("\n❌ ISSUES FOUND:")
        for issue in issues:
            print(f"   → {issue}")
        print("\n💡 RECOMMENDATION:")
        print("   → Fix these issues and re-train")
        print("   → Teacher needs unlabeled data to learn properly")
    else:
        print("\n✓ Config looks OK - teacher should be using unlabeled data")
        print("\n💡 If teacher still seems to only use labeled data:")
        print("   → Check training logs for 'KD Weight' and 'Unlabeled Grad Scale'")
        print("   → If KD Weight is always 0.0, teacher is not learning from unlabeled data")
        print("   → Check if quality gating is too strict (filtering out all unlabeled samples)")

if __name__ == '__main__':
    check_config()

