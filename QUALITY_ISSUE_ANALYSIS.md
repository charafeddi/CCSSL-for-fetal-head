# 🔍 Quality Score Issue Analysis

## Problem: High Dice (0.96) but Low Quality (0.40)

### What Quality Measures (vs Dice)

**Dice Score (0.96)**: Measures **overlap** between prediction and ground truth
- High Dice = Right size, right overlap
- But doesn't care about **shape** or **location**

**Quality Score (0.40)**: Measures **boundary alignment** and **shape regularity**
1. **Boundary Consistency (50%)**: Alignment with image edges (Sobel-based)
2. **Contour Regularity (50%)**: 
   - Smoothness (70%): Laplacian variance (smoother = better)
   - Compactness (30%): Area/Perimeter ratio (circle = 1.0)

### Why Quality is Low Despite High Dice

**Possible Causes:**

1. **Blob-like predictions** (not aligned with image edges)
   - Model predicts smooth blobs instead of precise boundaries
   - Boundaries don't align with image structure

2. **Multiple disconnected regions**
   - Model predicts several small regions instead of one compact shape
   - Low compactness score

3. **Wrong location, right size**
   - Model predicts correct size but wrong position
   - High Dice (overlap) but low boundary consistency

4. **Over-segmentation or under-segmentation**
   - Model predicts too many/few regions
   - Low compactness

5. **Filled masks vs quality metric mismatch**
   - Quality metric expects precise boundaries
   - Filled masks might have smoother boundaries → lower quality

---

## 🔧 Solutions

### Solution 1: Add Boundary Loss (HIGH PRIORITY)

**Why**: Forces model to align predictions with image edges

**How**: Re-enable boundary loss with moderate weight

```yaml
loss:
  boundary_weight: 0.5  # Moderate weight to improve boundary alignment
```

**Expected**: Quality should improve to 0.50-0.60

---

### Solution 2: Add Shape Regularity Loss (MEDIUM PRIORITY)

**Why**: Forces model to predict compact, smooth shapes

**How**: Re-enable shape loss

```yaml
loss:
  shape_weight: 0.3  # Encourage compact, smooth shapes
```

**Expected**: Quality should improve to 0.45-0.55

---

### Solution 3: Visual Inspection (CRITICAL)

**Check**: Are predictions visually correct?

1. **Run test script** to visualize predictions:
   ```bash
   python test.py --checkpoint checkpoints/checkpoint_best.pth
   ```

2. **Look for**:
   - Are predictions in the right location?
   - Are boundaries aligned with image edges?
   - Are there multiple disconnected regions?
   - Are predictions too smooth/blob-like?

3. **If visually correct**: Quality metric might be too strict for filled masks

---

### Solution 4: Adjust Quality Metric Weights (LOW PRIORITY)

**If predictions are visually correct but quality is low**:

The quality metric might be too strict. You can:
1. Reduce contour weight (focus more on boundary alignment)
2. Adjust smoothness/compactness balance

```yaml
judge:
  boundary_weight: 0.7  # Increase boundary importance
  contour_weight: 0.3   # Decrease contour importance
```

---

## 🎯 Immediate Action Plan

### Step 1: Visual Inspection (DO THIS FIRST)
```bash
python test.py --checkpoint checkpoints/checkpoint_best.pth
```

**Check**:
- Are predictions visually correct?
- Are boundaries aligned with image edges?
- Are there multiple disconnected regions?

### Step 2: If Predictions Look Wrong

**Add boundary loss**:
```yaml
loss:
  boundary_weight: 0.5
```

**Restart training** (or continue from checkpoint):
```bash
python train_cc_ssl.py \
    --resume checkpoints/checkpoint_best.pth \
    --boundary_weight 0.5
```

### Step 3: If Predictions Look Correct

**Quality metric might be too strict** for filled masks. Options:
1. Accept lower quality (if Dice is high, model is working)
2. Adjust quality metric weights (see Solution 4)
3. Switch to thin boundaries for final model (quality metric works better)

---

## 📊 Expected Results After Fixes

### With Boundary Loss (boundary_weight=0.5):
- **Quality**: 0.40 → 0.50-0.60
- **Dice**: 0.96 (maintained)
- **Boundaries**: More aligned with image edges

### With Shape Loss (shape_weight=0.3):
- **Quality**: 0.40 → 0.45-0.55
- **Dice**: 0.96 (maintained)
- **Shape**: More compact, smoother

### Combined (boundary_weight=0.5 + shape_weight=0.3):
- **Quality**: 0.40 → 0.55-0.65
- **Dice**: 0.95-0.96 (slight decrease possible)
- **Overall**: Better shape and boundary alignment

---

## ⚠️ Important Notes

1. **Dice is still excellent (0.96)** - model is learning correctly
2. **Quality is a shape metric** - not a correctness metric
3. **Filled masks** might naturally have lower quality (smoother boundaries)
4. **Visual inspection is critical** - check if predictions look correct

---

## 🚨 If Quality Continues to Decline

If quality drops below 0.35:
1. **Reduce KD/consistency weights** (might be causing shape degradation)
2. **Increase boundary loss weight** to 1.0
3. **Check for overfitting** (validation Dice vs training Dice)

---

## Summary

**Current State**: 
- ✅ Dice: 0.96 (excellent)
- ⚠️ Quality: 0.40 (low, but might be acceptable for filled masks)

**Action**: 
1. **Visual inspection first** (most important)
2. **Add boundary loss** if predictions look wrong
3. **Accept lower quality** if predictions look correct (filled masks have smoother boundaries)

