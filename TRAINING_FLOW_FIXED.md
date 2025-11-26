# CC-SSL Training Flow (After Bug Fixes)

## 🔄 Complete Training Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         EPOCH TRAINING LOOP                                 │
└─────────────────────────────────────────────────────────────────────────────┘

For each batch:
│
├─┐ [1] SUPERVISED LEARNING (Labeled Data)
│ │
│ ├─→ All Students (A, B, C) predict on labeled images
│ ├─→ Compute SupervisedLoss (Dice + BCE) for each student
│ ├─→ Backpropagate on students
│ └─→ Update student optimizers
│
├─┐ [2] ENSEMBLE DISTILLATION (Unlabeled Data - Teacher Learning)
│ │
│ ├─→ All Students predict on unlabeled images
│ ├─→ Judge evaluates predictions → quality scores per student
│ │
│ ├─→ [Quality Gating - Bug 1 Fix]
│ │   ├─→ Filter samples: quality >= threshold (0.05)
│ │   ├─→ If all below threshold: use all with reduced weight (soft gating)
│ │   └─→ Ensures teacher always gets KD learning
│ │
│ ├─→ [Ensemble Creation - Bug 4 Fix]
│ │   ├─→ Use UNsharpened predictions (removed double temperature)
│ │   ├─→ Weighted ensemble: P_target = Σ(w_i * P_i)
│ │   └─→ Temperature scaling applied ONCE in KD loss
│ │
│ ├─→ [Teacher KD Loss - Bug 3 Fix]
│ │   ├─→ Teacher predicts on unlabeled images
│ │   ├─→ KD loss: MSE(teacher_soft, P_target_soft) * T²
│ │   ├─→ Weight: 1.5 → 2.5 (ramps up, ensures KD > supervised influence)
│ │   └─→ Teacher learns primarily from ensemble (60-70% KD, 30-40% supervised)
│ │
│ ├─→ [Teacher Supervised Loss - Always Computed]
│ │   ├─→ Teacher predicts on labeled images
│ │   ├─→ SupervisedLoss (Dice + BCE)
│ │   └─→ Weight: 1.0
│ │
│ ├─→ [Teacher Update - Bug 6 Fix]
│ │   ├─→ Combine: teacher_total_loss = sup_weight * sup_loss + pl_weight * pl_loss
│ │   ├─→ Backpropagate on teacher
│ │   ├─→ Update teacher optimizer
│ │   └─→ Update EMA teacher: θ_ema = 0.999 * θ_ema + 0.001 * θ
│ │
│ └─→ [Update Order]
│     └─→ Students update FIRST, teacher updates AFTER (prevents learning from immature predictions)
│
├─┐ [3] CONSISTENCY LEARNING (Unlabeled Data - Student Learning)
│ │
│ ├─→ [Teacher Strength Check - Bug 2 & Bug 5 Fix]
│ │   ├─→ Compare: teacher_val_loss vs best_student_val_loss
│ │   ├─→ If teacher STRONG: Competitive mode (only losers learn)
│ │   └─→ If teacher WEAK: Skip consistency learning (prevents losers from getting worse)
│ │
│ ├─→ [Competitive Mode - Teacher Strong]
│ │   ├─→ Use EMA teacher for stable predictions (Bug 6 Fix)
│ │   ├─→ For each sample:
│ │   │   ├─→ Find best student (highest judge score)
│ │   │   └─→ Losers (other students) learn from EMA teacher
│ │   ├─→ Consistency loss: MSE(student_pred, teacher_ema_pred)
│ │   └─→ Backpropagate on loser students
│ │
│ └─→ [Skip Mode - Teacher Weak]
│     └─→ No consistency learning (students only learn from supervised data)
│
└─→ [4] VALIDATION
    ├─→ Use EMA teacher for evaluation (Bug 6 Fix)
    ├─→ Compute SupervisedLoss for all models
    └─→ Track validation losses for adaptive competitive learning
```

---

## 🔧 Key Bug Fixes Applied

### Bug 1: Quality Gating Blocking Teacher KD
**Fix:** Soft gating - if all samples below threshold, use all with reduced weight
- **Before:** Teacher gets NO KD learning if quality < threshold
- **After:** Teacher always gets KD learning (reduced weight if quality low)

### Bug 2: Competitive Consistency Blocks Learning
**Fix:** Adaptive competitive learning based on teacher strength
- **Before:** Only losers learn (even when teacher weak)
- **After:** Skip consistency learning when teacher weak

### Bug 3: Teacher KD Loss Weight Too Small
**Fix:** Increased KD weight from 0.5-0.75 to 1.5-2.5
- **Before:** Teacher learns 90-95% from labeled data
- **After:** Teacher learns 60-70% from KD, 30-40% from labeled data

### Bug 4: Double Temperature Application
**Fix:** Removed pre-sharpening, apply temperature scaling once
- **Before:** Sharpened (T=0.2) → ensemble → temperature scaled (T=5.0) → double sharpening
- **After:** Unsharpened → ensemble → temperature scaled once (T=5.0)

### Bug 5: Losers Learn From Weak Teacher
**Fix:** Skip consistency learning when teacher weak
- **Before:** Losers learn from weak teacher → get worse
- **After:** Skip consistency learning → students only learn from supervised data

### Bug 6: No EMA for Teacher
**Fix:** Added EMA teacher with decay rate 0.999
- **Before:** Teacher updated via gradients only → unstable
- **After:** Regular teacher (gradients) + EMA teacher (stable predictions)

---

## 📊 Training Flow Comparison

### Before (Buggy System):
```
Labeled Data → Students → Supervised Loss → Update Students
Unlabeled Data → Students → Judge → Ensemble → Teacher KD (if quality > threshold)
                                                      ↓
                                              Teacher Update (gradients only)
                                                      ↓
                                              Students learn from teacher (always)
                                                      ↓
                                              Competition degenerates
```

### After (Fixed System):
```
Labeled Data → Students → Supervised Loss → Update Students
                                              ↓
Unlabeled Data → Students → Judge → Ensemble (unsharpened) → Teacher KD (always, soft gating)
                                              ↓
                                    Teacher Update (gradients) → EMA Update
                                              ↓
                                    Check Teacher Strength
                                              ↓
                          ┌───────────────────┴───────────────────┐
                          │                                       │
                    Teacher STRONG                          Teacher WEAK
                          │                                       │
                    Competitive Mode                      Skip Consistency
                          │                                       │
                    Losers learn from                    Students only learn
                    EMA teacher                          from supervised data
```

---

## 🎯 Key Improvements

1. **Teacher Always Learns**: Soft quality gating ensures teacher always gets KD learning
2. **Stable Teacher**: EMA teacher provides stable predictions for consistency learning
3. **Proper KD Weight**: Teacher learns primarily from ensemble (60-70% KD)
4. **No Double Sharpening**: Single temperature scaling prevents gradient vanishing
5. **Adaptive Competition**: Skips consistency learning when teacher weak (prevents degradation)
6. **Update Order**: Students update first, teacher updates after (prevents learning from immature predictions)

---

## 📈 Expected Results

- **Teacher improves consistently** (always gets KD learning, proper weight)
- **Students improve** (learn from strong teacher, skip when teacher weak)
- **Stable training** (EMA teacher, no double sharpening)
- **Competition preserved** (adaptive learning prevents degeneration)
- **SSL loop functional** (all components work together)

