"""
Script to plot learning curves from saved training history
"""

import argparse
import os
from utils.visualization import load_history, plot_learning_curves


def main():
    parser = argparse.ArgumentParser(description='Plot Learning Curves from Training History')
    parser.add_argument('--history_file', type=str, 
                       default='checkpoints/training_history.json',
                       help='Path to training history JSON file')
    parser.add_argument('--save_path', type=str, 
                       default=None,
                       help='Path to save the plot (default: same directory as history file)')
    
    args = parser.parse_args()
    
    # Load history
    if not os.path.exists(args.history_file):
        print(f"Error: History file not found: {args.history_file}")
        return
    
    history = load_history(args.history_file)
    
    # Determine save path
    if args.save_path is None:
        save_path = args.history_file.replace('.json', '.png')
    else:
        save_path = args.save_path
    
    # Plot
    print(f"Plotting learning curves from {args.history_file}")
    plot_learning_curves(history, save_path=save_path)
    print(f"Learning curves saved to {save_path}")


if __name__ == '__main__':
    main()

