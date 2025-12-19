"""
Visualization utilities for learning curves and metrics
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import os
import json


def plot_learning_curves(history, save_path=None):
    """
    Plot learning curves for all models (students + teacher)
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = history.get('epochs', [])
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    if 'train_loss' in history and len(history['train_loss']) == len(epochs):
        ax.plot(epochs, history['train_loss'], label='Total Loss', linewidth=2)
    if 'train_sup_loss' in history and len(history['train_sup_loss']) == len(epochs):
        ax.plot(epochs, history['train_sup_loss'], label='Supervised Loss', linestyle='--')
    if 'train_cons_loss' in history and len(history['train_cons_loss']) == len(epochs):
        ax.plot(epochs, history['train_cons_loss'], label='Consistency Loss', linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Losses')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax = axes[0, 1]
    if 'val_loss' in history and len(history['val_loss']) == len(epochs):
        ax.plot(epochs, history['val_loss'], label='Teacher (best)', linewidth=2, color='red')
    if 'teacher_live_val_loss' in history and len(history['teacher_live_val_loss']) == len(epochs) and any(history['teacher_live_val_loss']):
        ax.plot(epochs, history['teacher_live_val_loss'], label='Teacher Live', linestyle='--', color='orange')
    if 'teacher_ema_val_loss' in history and len(history['teacher_ema_val_loss']) == len(epochs) and any(history['teacher_ema_val_loss']):
        ax.plot(epochs, history['teacher_ema_val_loss'], label='Teacher EMA', linestyle='-.', color='purple')
    if 'teacher_swa_val_loss' in history and len(history['teacher_swa_val_loss']) == len(epochs) and any(history['teacher_swa_val_loss']):
        ax.plot(epochs, history['teacher_swa_val_loss'], label='Teacher SWA', linestyle=':', color='green')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Validation Loss')
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Student Performance Comparison
    ax = axes[1, 0]
    if 'student_a_val_loss' in history and len(history['student_a_val_loss']) == len(epochs) and len(history['student_a_val_loss']) > 0:
        ax.plot(epochs, history['student_a_val_loss'], label='Student A (U-Net)', marker='o', markersize=3)
    if 'student_b_val_loss' in history and len(history['student_b_val_loss']) == len(epochs) and len(history['student_b_val_loss']) > 0:
        ax.plot(epochs, history['student_b_val_loss'], label='Student B (Swin-UNet)', marker='s', markersize=3)
    if 'student_c_val_loss' in history and len(history['student_c_val_loss']) == len(epochs) and len(history['student_c_val_loss']) > 0:
        ax.plot(epochs, history['student_c_val_loss'], label='Student C (Geom-Aware)', marker='^', markersize=3)
    if 'teacher_val_loss' in history and len(history['teacher_val_loss']) == len(epochs) and len(history['teacher_val_loss']) > 0:
        ax.plot(epochs, history['teacher_val_loss'], label='Teacher', linewidth=2, marker='*', markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Model Comparison - Validation Loss')
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Quality Scores (if available)
    ax = axes[1, 1]
    if 'avg_quality_score' in history and len(history['avg_quality_score']) == len(epochs):
        ax.plot(epochs, history['avg_quality_score'], label='Avg Quality Score', linewidth=2, color='green')
    if 'best_quality_score' in history and len(history['best_quality_score']) == len(epochs):
        ax.plot(epochs, history['best_quality_score'], label='Best Quality Score', linestyle='--', color='darkgreen')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Quality Score')
    ax.set_title('Prediction Quality Scores')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning curves saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_history(history, save_path):
    """
    Save training history to JSON file
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the JSON file
    """
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {save_path}")


def load_history(load_path):
    """
    Load training history from JSON file
    
    Args:
        load_path: Path to load the JSON file from
    
    Returns:
        dict: Training history
    """
    with open(load_path, 'r') as f:
        history = json.load(f)
    return history

