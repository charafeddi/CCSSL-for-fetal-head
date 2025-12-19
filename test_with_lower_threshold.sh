#!/bin/bash
# Test teacher with progressively lower thresholds to find optimal

echo "Testing teacher with different thresholds..."
echo "="*60

for threshold in 0.5 0.3 0.25 0.2 0.15; do
    echo ""
    echo "Testing with threshold: $threshold"
    echo "-----------------------------------"
    python test.py \
        --checkpoint checkpoints/checkpoint_latest.pth \
        --test_image_dir dataset/testing/images \
        --test_mask_dir dataset/testing/filled_masks \
        --threshold $threshold \
        --num_visualizations 1 \
        --save_dir "test_results_thresh_${threshold}"
done

echo ""
echo "Compare results in test_results_thresh_*/ directories"
echo "Look for best Dice AND best visual quality"

