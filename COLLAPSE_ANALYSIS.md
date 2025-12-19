# 🔍 Deep Analysis: Why the Model Keeps Failing

## Executive Summary

The model is collapsing due to **5 critical issues** working together. The primary culprit is **logit regularization that's counterproductive** - it's penalizing large negative logits, which makes the collapse worse, not better.

---

## 📊 Evidence from Logs

### Collapse Progression
- **Epoch 13**: p50 = -3.435, Dice = 0.2188, Logit Reg = 0.001369
- **Epoch 28**: p50 = -4.755, Dice = 0.2413, Logit Reg = 0.023101 ⚠️
- **Epoch 37**: p50 = -5.002, Dice = ~0.20, Logit Reg = 0.026196 🚨

### Key Observations
1. **Logit regularization is EXPLODING**: 0.001 → 0.023 → 0.026 (20× increase!)
2. **Fusion Block 2 is DEAD**: mean=0.000, std=0.002 (completely suppressed)
3. **BCE stabilization is TOO WEAK**: 0.05 is not enough anchor
4. **KD is still active**: 0.0687-0.1447 weight contributing to collapse
5. **Teacher LR is TOO LOW**: 5e-5 prevents recovery

---

## 🚨 Root Cause #1: Logit Regularization is Counterproductive

### The Problem

```python
logit_reg = effective_reg_weight * (teacher_logits ** 2).mean()
```

**What's happening:**
- Weight is 0.001 (correct after epoch 20)
- But actual penalty is 0.026 (26× larger!)
- This means: `(logits^2).mean() = 0.026 / 0.001 = 26`
- So logits have magnitude `sqrt(26) ≈ 5.1` → matches p50 = -5.0!

**Why this is catastrophic:**
1. Model learns: "Predict all background" → logits go to -5.0
2. Logit reg penalizes `(-5.0)^2 = 25` → huge penalty
3. Model tries to reduce penalty → makes logits less negative
4. But "less negative" still means all background (sigmoid(-3) ≈ 0.05)
5. **Result**: Model is stuck in "moderately negative" regime → all background

**The regularization is fighting the wrong battle:**
- It's supposed to prevent extreme logits
- But it's actually preventing recovery from collapse
- When logits are -5.0, regularization says "make them smaller"
- But smaller negative logits still = all background!

---

## 🚨 Root Cause #2: BCE Stabilization is Too Weak

**Current**: `bce_stabilization_weight = 0.05`

**Problem**: 
- Tversky Loss alone isn't providing enough gradient signal
- BCE at 0.05 is 20× weaker than Tversky (0.6-0.8)
- Model can ignore BCE and still minimize Tversky by predicting background

**Evidence**:
- Supervised loss: 0.600-0.840 (Tversky dominates)
- BCE contribution: 0.05 × BCE_loss ≈ 0.01-0.02 (negligible)
- Model optimizes Tversky → predicts background → collapse

---

## 🚨 Root Cause #3: Tversky Loss Alone Isn't Working

**Current**: Tversky only (alpha=0.6, beta=0.4, gamma=1.0)

**Problem**:
- Tversky is designed for class imbalance, but it's not preventing collapse
- With filled masks, Tversky should work, but model is still collapsing
- The issue: **Tversky gradients are too sparse** for the model to learn FG

**Why Tversky fails here**:
1. Model starts with negative logits (background bias)
2. Tversky loss is low when predicting all background (TP=0, FP=0, FN=small)
3. Model finds local minimum: "predict background everywhere" → Tversky ≈ 0.6
4. No strong gradient to push logits positive → stuck

---

## 🚨 Root Cause #4: KD is Still Active During Collapse

**Current**: KD weight = 0.0687-0.1447 (epochs 13-37)

**Problem**:
- KD is trying to match student predictions
- But students might also be collapsing or producing weak signals
- KD adds noise to teacher gradients → prevents recovery

**Evidence**:
- KD Loss: 0.010-0.021 (small but non-zero)
- KD Weight: 0.07-0.14 (should be 0 during collapse)
- Teacher is trying to match students while also learning segmentation → conflict

---

## 🚨 Root Cause #5: Fusion is Completely Dead

**Epoch 37**: Block 2 attention: mean=0.000, std=0.002

**Problem**:
- Fusion is completely suppressed
- Teacher is essentially a weak UNet (no student features)
- No cross-attention learning → no SSL benefit

**Why fusion died**:
1. Attention clamping to [-2, 2] is too aggressive
2. Residual scale 0.4 is too low
3. Model learned: "fusion is risky, ignore it" → all zeros

---

## 🚨 Root Cause #6: Teacher LR is Too Low

**Current**: Teacher LR = 5e-5

**Problem**:
- Too low to recover from collapse
- Model needs larger updates to push logits from -5.0 → -1.0
- With LR=5e-5, recovery would take 100+ epochs

**Math**:
- To move logit from -5.0 → -1.0, need gradient × LR × steps
- With LR=5e-5, need gradient ≈ 80,000 → impossible
- With LR=2.5e-4, need gradient ≈ 16,000 → still hard but possible

---

## 💡 Why This Pattern Repeats

1. **Epochs 1-20**: Model learns slowly, logits drift negative
2. **Epoch 20+**: Logit reg reduces to 0.001, but model already collapsed
3. **Epoch 28**: Collapse detected, but auto-mitigation doesn't trigger (thresholds too strict)
4. **Epoch 37**: Severe collapse (p50 < -5.0), but too late to recover

**The cycle**:
- Model starts collapsing → logits go negative
- Logit reg penalizes negative logits → makes them less negative
- But "less negative" still = all background
- Model stuck in local minimum → can't recover

---

## ✅ The Fix (Priority Order)

### 1. **Remove Logit Regularization** (CRITICAL)
- It's making collapse worse, not better
- Replace with **asymmetric regularization**: only penalize large positive logits
- Or remove entirely and rely on gradient clipping

### 2. **Increase BCE Stabilization** (CRITICAL)
- From 0.05 → 0.15-0.20
- This provides strong anchor to prevent collapse
- Remove after p50 > -1.0 AND Dice > 0.35

### 3. **Disable KD During Collapse** (HIGH)
- Auto-disable when p50 < -3.0
- Re-enable when p50 > -1.0 AND Dice > 0.35

### 4. **Increase Teacher LR** (HIGH)
- From 5e-5 → 1e-4 (or 2.5e-4 during recovery)
- Allows faster recovery from collapse

### 5. **Fix Fusion** (MEDIUM)
- Increase residual scale: 0.4 → 0.6
- Loosen attention clamp: [-2, 2] → [-3, 3]
- But only after model is stable (p50 > -1.0)

---

## 🎯 Expected Outcome After Fixes

**Before** (current):
- p50: -5.0 → -4.5 → -5.0 (oscillating collapse)
- Dice: 0.20 → 0.24 → 0.20 (stuck)

**After** (with fixes):
- p50: -5.0 → -3.0 → -1.0 → -0.5 (recovery)
- Dice: 0.20 → 0.30 → 0.40 → 0.50 (improving)

---

## 📝 Action Items

1. ✅ Remove symmetric logit regularization
2. ✅ Increase BCE stabilization to 0.15-0.20
3. ✅ Auto-disable KD when p50 < -3.0
4. ✅ Increase teacher LR to 1e-4 (or 2.5e-4 during recovery)
5. ✅ Add recovery mode with stronger BCE anchor
6. ✅ Monitor p50 and Dice every epoch
7. ✅ Auto-trigger recovery when p50 < -4.0 OR Dice < 0.20

