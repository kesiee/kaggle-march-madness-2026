# March Machine Learning Mania 2026

Solution for the Kaggle **[March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)** competition. Predicts the probability that the lower-`TeamID` team wins, for **all 132,133 possible 2026 NCAA tournament matchups** (men's + women's).

- **Metric:** Brier score (lower is better)
- **Submission format:** `ID = "2026_lowerTeamID_higherTeamID", Pred ∈ [0,1]`

## Approach

Three-stage pipeline in `notebooks_final/`:

1. **`01_dynamic_ratings.ipynb`** — Per-season dynamic Elo / ranking system computed game-by-game from regular-season results (men's from 1985, women's from 1998). Outputs `data/dynamic_ratings_*.csv`.
2. **`02_soft_clustering.ipynb`** — Soft-cluster teams in feature space (offensive efficiency, defensive efficiency, tempo, rebound margin, etc.) using GMMs. Cluster-membership probabilities become features describing each team's "style."
3. **`03_final_model.ipynb`** — Builds matchup-level feature vectors (difference + absolute + sum stats, Massey ordinals, seed diffs, dynamic-rating gap), trains a **LightGBM** classifier per gender with leave-one-year-out CV, then blends with the dynamic-rating-derived Elo prediction and applies **isotonic calibration** to fix mid-range over-confidence.

```
final = 0.65 × LGBM_pred + 0.35 × Elo_pred   (clipped to [0.05, 0.95], isotonic-calibrated)
```

Earlier exploration notebooks live in `notebooks/`. Project notes and the v1→v2 calibration fix write-up are in `docs/`.

## Repository layout

```
basketball/
├── notebooks_final/        # Final 3-notebook pipeline
│   ├── 01_dynamic_ratings.ipynb
│   ├── 02_soft_clustering.ipynb
│   └── 03_final_model.ipynb
├── notebooks/              # Earlier baselines + ML pipeline iterations
├── submissions/            # Submission CSVs for each iteration
├── docs/
│   ├── project_summary.md  # End-to-end project writeup
│   └── changes_v2.md       # Calibration fix notes
├── data/                   # Raw Kaggle CSVs (gitignored) + dynamic_ratings_*.csv (kept)
└── CLAUDE.md               # Claude Code configuration used during development
```

## Data

Raw CSVs are not committed — download from Kaggle:

```bash
kaggle competitions download -c march-machine-learning-mania-2026
unzip march-machine-learning-mania-2026.zip -d data/
```

The derived **dynamic-ratings CSVs** (`dynamic_ratings_men.csv`, `dynamic_ratings_women.csv`, and `*_post.csv`) are committed because they are slow to recompute and feed every downstream notebook.

## Running

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook notebooks_final/01_dynamic_ratings.ipynb
```

Run the three `notebooks_final` notebooks in order — `03_final_model.ipynb` writes `submissions/submission_final_v3.csv`.

## Results

Validated by leave-one-year-out CV on 2010–2025 tournament games:

- **Women's:** mean Brier ≈ 0.115 across years
- **Men's:** post-calibration the mid-range (0.15–0.55) calibration curve tracks the diagonal far better than the v1 model.

See `docs/project_summary.md` for full feature details and `docs/changes_v2.md` for the calibration analysis.

## License

Personal Kaggle work — no warranty.
