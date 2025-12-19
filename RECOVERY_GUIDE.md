# 🚀 Recovery Mode Guide: Filled vs Thin Masks

## ✅ **RECOMMENDATION: Use Filled Masks for Recovery**

### Why Filled Masks?

1. **Easier Target**: 15-30% foreground vs <1% for thin boundaries
2. **Faster Recovery**: Stronger gradient signal to pull logits from -5.0 → -1.0
3. **Higher Success Rate**: Model can actually learn the target
4. **Proven**: Your collapse happened with filled masks, so use the easier target to recover

### Why NOT Thin Boundaries Now?

- **Extremely sparse**: <1% foreground pixels
- **Unstable gradients**: Dice/Boundary loss too sparse
- **Hard to recover**: Model needs dense signal to escape collapse
- **Can switch later**: Once stable with filled masks, you can fine-tune on thin boundaries

---

## 📝 How to Run Recovery with Filled Masks

### Option 1: Update Config File (Recommended)

Edit `config.yaml`:
```yaml
data:
  labeled_mask_dir: "dataset/training/labeled/filled_masks"  # Changed from "masks"
```

Then run:
```bash
python train_cc_ssl.py \
    --resume checkpoints/checkpoint_best.pth \
    --recovery_mode \
    --recovery_epochs 8 \
    --recovery_bce_weight 0.15 \
    --recovery_teacher_lr 1e-4
```

### Option 2: Override via CLI

Keep config as-is, override via command line:
```bash
python train_cc_ssl.py \
    --resume checkpoints/checkpoint_best.pth \
    --labeled_mask_dir "dataset/training/labeled/filled_masks" \
    --recovery_mode \
    --recovery_epochs 8 \
    --recovery_bce_weight 0.15 \
    --recovery_teacher_lr 1e-4
```

---

## 📊 Expected Results with Filled Masks

### Recovery Progress:
- **Epoch 1-2**: p50: -5.0 → -4.0, Dice: 0.20 → 0.30
- **Epoch 4-6**: p50: -4.0 → -2.0, Dice: 0.30 → 0.45
- **Epoch 8**: p50: > -1.0, Dice: >= 0.50 ✅

### After Recovery (Normal Training):
- **Epoch 10-20**: p50: -1.0 → -0.5, Dice: 0.50 → 0.65
- **Epoch 30-50**: p50: -0.5 → 0.0, Dice: 0.65 → 0.75
- **Final**: Dice: 0.70-0.85 (with filled masks)

---

## 🔄 Switching to Thin Boundaries Later

Once you have a **stable model** with filled masks (Dice > 0.60, p50 > -0.5):

1. **Fine-tune on thin boundaries**:
   ```bash
   python train_cc_ssl.py \
       --resume checkpoints/checkpoint_best.pth \
       --labeled_mask_dir "dataset/training/labeled/masks" \
       --learning_rate 5e-5 \
       --teacher_learning_rate 5e-5
   ```

2. **Use boundary-aware loss** (already configured):
   - Tversky Loss handles thin boundaries
   - Boundary loss can be re-enabled if needed

3. **Expected performance**:
   - Dice: 0.40-0.60 (thin boundaries are harder)
   - Still much better than collapse!

---

## ⚠️ Important Notes

1. **Test masks**: If you converted test masks to filled, update:
   ```yaml
   test_mask_dir: "dataset/testing/filled_masks"
   ```

2. **Consistency**: Use same mask type for training and validation during recovery

3. **Evaluation**: You can evaluate on thin boundaries even if trained on filled masks (for comparison)

---

## 🎯 Summary

**For Recovery**: ✅ **Use Filled Masks**
- Faster recovery
- Higher success rate
- Easier target

**For Final Model**: 🔄 **Switch to Thin Boundaries** (optional)
- After stable recovery
- Fine-tune on thin boundaries
- Lower Dice but more accurate boundaries

---

## Quick Command (Copy-Paste)

```bash
# Recovery with filled masks
python train_cc_ssl.py \
    --resume checkpoints/checkpoint_best.pth \
    --labeled_mask_dir "dataset/training/labeled/filled_masks" \
    --recovery_mode \
    --recovery_epochs 8 \
    --recovery_bce_weight 0.15 \
    --recovery_teacher_lr 1e-4
```

**Monitor**: Watch `p50` and `Dice` each epoch. Should see improvement within 2-3 epochs!

