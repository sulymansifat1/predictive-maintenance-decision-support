# STEP 6.1 — Nested Leave-One-Bearing-Out Validation Protocol

## 1. Audit Finding: Original STEP 6 LSTM Validation
In original STEP 6, the LSTM regressor in `src/models/lstm_rul.py` performed an early stopping split using `permutation(n)` over the concatenated training sequences from all 5 training bearings.
- **Leakage / Confounding**: While the outer test bearing was strictly held out, the early-stopping validation set contained random temporal windows from the **same bearings** used in training. Overlapping sequences ($[t-w+1..t]$ in train and $[t-w+2..t+1]$ in val) caused temporal leakage inside the training fold.

## 2. Corrected Nested LOBO Strategy
To eliminate any within-fold sequence leakage, STEP 6.1 implements **deterministic bearing-independent inner validation**:

### Outer Level (Evaluation Split)
- **Outer Test Bearing**: 1 bearing held out completely ($n=1$).
- **Outer Train Pool**: 5 remaining bearings ($n=5$).

### Inner Level (Early Stopping Split)
- **Inner Validation Bearing**: Exactly 1 bearing chosen deterministically from the outer training pool:
  $$\text{val\_idx} = (i - 1) \pmod 5$$
  where $i \in \{1, \dots, 6\}$ is the outer fold ID.
- **Inner Train Bearings**: The remaining 4 bearings in the outer training pool ($n=4$).

### Nested Folds Matrix:
| Outer Fold | Outer Test (Hold-out) | Inner Validation | Inner Training Bearings |
| :---: | :---: | :---: | :---: |
| Fold 1 | **Bearing1_1** | **Bearing1_2** | Bearing2_1, Bearing2_2, Bearing3_1, Bearing3_2 |
| Fold 2 | **Bearing1_2** | **Bearing2_1** | Bearing1_1, Bearing2_2, Bearing3_1, Bearing3_2 |
| Fold 3 | **Bearing2_1** | **Bearing2_2** | Bearing1_1, Bearing1_2, Bearing3_1, Bearing3_2 |
| Fold 4 | **Bearing2_2** | **Bearing3_1** | Bearing1_1, Bearing1_2, Bearing2_1, Bearing3_2 |
| Fold 5 | **Bearing3_1** | **Bearing3_2** | Bearing1_1, Bearing1_2, Bearing2_1, Bearing2_2 |
| Fold 6 | **Bearing3_2** | **Bearing1_1** | Bearing1_2, Bearing2_1, Bearing2_2, Bearing3_1 |

### Preprocessing & Scaling Rules
1. **Scaler fitting**: `BearingFeatureScaler` (RobustScaler) is fitted **strictly on the 4 inner training bearings**.
2. **HI construction**: Monotonicity weights and percentile normalizations for `candidate_HI_B` are fitted **strictly on the 4 inner training bearings**.
3. **Sequence generation**: Sequences are built bearing-by-bearing and never mix rows across bearing boundaries.
4. **Early stopping**: Model weights at the minimum loss on the unseen inner validation bearing are restored before predicting the outer test bearing.
