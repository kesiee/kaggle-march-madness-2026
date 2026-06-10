# NB3 Changes — v2

## Problem: Poor Calibration in Mid-Range (0.15–0.55)

The OOF calibration curve shows the model is unreliable between predicted probabilities of 0.15–0.55.
The curve oscillates wildly instead of tracking the diagonal.

**Root cause:** The current feature set uses only **difference features** (t1 stat − t2 stat).
This loses information about absolute team quality — two matchups with the same stat diff
can be very different games (e.g. 80% vs 60% win rate ≠ 65% vs 45% win rate even though diff=0.20).

---

## Change 1 — Add Absolute + Sum Features

### What
For every stat feature, add three variants alongside the existing `diff_X`:

| New feature | Formula | What it captures |
|------------|---------|-----------------|
| `t1_X` | `feature_t1` | Absolute quality of team 1 |
| `t2_X` | `feature_t2` | Absolute quality of team 2 |
| `sum_X` | `feature_t1 + feature_t2` | Overall matchup quality / game pace |

### Why the `sum` matters
A `diff_win_pct = +0.20` from `0.80 vs 0.60` is a different game than `0.65 vs 0.45`.
The first is a high-quality matchup (both teams good), the second involves a weaker field.
High-quality matchups tend to be closer and less predictable — the sum captures this.

### Files changed
- `notebooks/03_ml_pipeline.ipynb` — Cell 7 (`build_matchup_dataset`) and Cell 10 (2026 prediction)

### Feature count impact
- Before: 11 diff stats + elo_diff + elo_pred + seed_diff + 6 massey_diff = **21 features**
- After: 11×3 (diff+t1+t2) + sum_pts (pace proxy) + elo features + seed + massey = **~57 features**

---

## Change 2 — Post-hoc Isotonic Calibration

### What
After training the LGB model, fit an isotonic regression calibrator on a held-out set
to map raw LGB probabilities to better-calibrated outputs.

```python
from sklearn.calibration import CalibratedClassifierCV

# Use last 3 years as calibration set, train on the rest
cal_years = [2023, 2024, 2025]
train_data = men_train_df[~men_train_df['Season'].isin(cal_years)]
cal_data = men_train_df[men_train_df['Season'].isin(cal_years)]

base_model = train_lgb_model(train_data, men_feat_cols)
men_model_cal = CalibratedClassifierCV(base_model, method='isotonic', cv='prefit')
men_model_cal.fit(cal_data[men_feat_cols].fillna(0), cal_data['target'])
```

### Why isotonic over Platt scaling
- Platt scaling fits a sigmoid (assumes S-shaped miscalibration)
- Isotonic regression is non-parametric — better for irregular curves like ours

### Expected improvement
A calibrated model directly lowers Brier score in the 0.15–0.55 range where we currently oscillate.

---

## Implementation Plan

1. Update Cell 7 in NB3: add `t1_X`, `t2_X`, `sum_X` features to `build_matchup_dataset()`
2. Update Cell 8: retrain men's model with expanded feature set
3. Update Cell 9: retrain women's model with expanded feature set
4. Add Cell between 8 and 9 (or after 9): isotonic calibration
5. Update Cell 10: use calibrated models for 2026 predictions
6. Re-run calibration curve in Cell 11 to verify improvement

---

## What We Are NOT Changing

- Elo engine (working well)
- 65/35 blend ratio (can be tuned later)
- Clip range [0.05, 0.95]
- Women's model exclusion of Massey features (men's-only data)
- LGB hyperparameters (can tune later if calibration is fixed)
