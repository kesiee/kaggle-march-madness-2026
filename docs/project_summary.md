# March Machine Learning Mania 2026 — Project Summary

## Competition Goal

Predict `P(lower TeamID wins)` for **all 132,133 possible 2026 NCAA tournament matchups** (men's + women's).

- **Submission format:** `ID, Pred` where ID = `2026_lowerTeamID_higherTeamID`
- **Evaluation metric:** Brier Score (MSE) — lower is better (~0.20 is decent)
- **Data:** 35 CSVs in `data/`, covering men's data from 1985 and women's from 1998

---

## Data Overview

| File | Description |
|------|-------------|
| `MTeams / WTeams` | Team IDs and names. Men's IDs: 1101–1999, Women's: 3000+ |
| `MRegularSeasonCompactResults` | Game-by-game results (1985–2026), no box score |
| `MRegularSeasonDetailedResults` | With box score stats (FGM, FGA, OR, DR, Ast, TO, Stl, Blk, etc.) from 2003 |
| `WRegularSeasonDetailedResults` | Women's box score from 2010 |
| `MNCAATourneySeeds / WNCAATourneySeeds` | Seeds per team per season (format: `W01`, `X05a`, etc.) |
| `MNCAATourneyCompactResults` | Historical tourney outcomes |
| `MMasseyOrdinals` | Third-party ranking systems (SAG, POM, MOR, KPI, BPI, ESPN) by day |
| `SampleSubmissionStage2` | 132,133 rows with all 2026 matchup IDs |

---

## Notebook 1: Data Exploration (`01_data_exploration.ipynb`)

**Purpose:** Understand the data before modeling.

**Key findings:**
- Men's: ~363 active 2026 teams, Women's: ~363 active 2026 teams
- Regular season games grew from ~2,000/year (1985) to ~5,000/year (2026)
- Average win margin: men's ~12 pts, women's ~16 pts
- Seed 1 wins ~87% of tourney games; seed 16 wins ~3%
- Upsets most common in Round of 64, rarer in later rounds
- FG% and rebound margin are most correlated with winning margin
- Massey systems available in 2026: POM, MOR (SAG/KPI/BPI/ESPN partially available)

---

## Notebook 2: Baseline Model (`02_baseline_model.ipynb`)

**Output:** `submissions/submission_baseline.csv`

### Model A — Historical Seed Table
- Parse seed string → integer (e.g. `W01` → 1, `X05a` → 5)
- Count historical wins/losses for every (seed1, seed2) matchup pair
- Returns `P(lower seed num wins)` from historical rates
- Unseen matchups default to 0.5

### Model B — Elo Ratings
- Start every team at 1500; update after every game using standard Elo formula
- K=20 for regular season games, K=40 for tournament games
- Each new season: regress 1/3 toward 1500 (accounts for roster turnover)
- Run from 1985 (men's) and 1998 (women's) through 2026

### Final Blend
- If both teams seeded in 2026: **50% seed table + 50% Elo**
- Otherwise: **100% Elo**
- All predictions clipped to [0.05, 0.95]

### Validation (2022–2025 tourney games)
Approximate Brier scores around 0.21–0.23.

---

## Notebook 3: ML Pipeline (`03_ml_pipeline.ipynb`)

**Output:** `submissions/submission_ml_pipeline.csv`

### Features Built Per Team Per Season

**From detailed box score results:**

| Feature | Description |
|---------|-------------|
| `win_pct` | Win percentage |
| `pts_per_game` | Avg points scored |
| `opp_pts_per_game` | Avg points allowed |
| `fg_pct` | FGM/FGA |
| `fg3_pct` | FGM3/FGA3 |
| `ft_pct` | FTM/FTA |
| `reb_margin` | (OR+DR) − (opp OR+DR) per game |
| `ast_to_ratio` | Ast / max(TO, 1) |
| `stl`, `blk` | Per-game steals and blocks |
| `num_games` | Games played (strength of schedule proxy) |

**Massey ranking features:** SAG, POM, MOR, KPI, BPI, ESPN (at RankingDayNum ≤ 133, i.e. pre-tournament). Missing systems filled with median rank 351.

**Elo:** Pre-tournament Elo rating per team per season (same engine as NB2).

**Seed:** Integer seed 1–16.

### Matchup Feature Vector (Difference-Based)
For matchup (t1, t2) where t1 < t2:
- `diff_X = feature_t1 - feature_t2` for all stat features
- `elo_diff = elo_t1 - elo_t2`
- `elo_pred = 1 / (1 + 10^((elo2-elo1)/400))`
- `seed_diff = seed_t2 - seed_t1` (positive = t1 is better seed)
- `massey_diff_X = rank_t2 - rank_t1` (positive = t1 ranked higher/better)

**No data leakage:** Features for year Y use stats from season Y−1.

### Model Training

- **Men's:** LightGBM, trained on 2003–2025 tourney games (1,449 samples)
- **Women's:** LightGBM, trained on 2010–2025 (961 samples), no Massey (men's-only data)
- Leave-one-year-out cross-validation
- LGB params: `n_estimators=500, lr=0.05, num_leaves=31, min_child_samples=10, subsample=0.8, colsample_bytree=0.8`

### Final Prediction
```
final = 0.65 × LGB_pred + 0.35 × Elo_pred
```
Clipped to [0.05, 0.95].

### Women's CV Results (Brier Score by Year)
Average ~0.1156 across 2010–2025.

---

## Calibration Curve Analysis (Men's LGB, OOF)

**Status: Poor calibration — see `docs/changes_v2.md` for fix.**

- **Low probs (0.0–0.2):** Slight underconfidence — model predicts ~0 but actuals ~0.10
- **Mid-range (0.15–0.55):** Wild oscillations — very unreliable, model swings between 0.45 and 0.20
- **High probs (0.6–1.0):** Reasonably tracks the diagonal

Root causes: small training set (1,449 games), 500 trees may be overfitting, difference-only features lose information about absolute team quality.

---

## File Structure

```
basketball/
├── data/               ← 35 CSVs (read-only)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   └── 03_ml_pipeline.ipynb
├── submissions/
│   ├── submission_baseline.csv       ← 132,133 rows
│   └── submission_ml_pipeline.csv   ← 132,133 rows
└── docs/
    ├── project_summary.md            ← this file
    └── changes_v2.md                 ← v2 improvements
```
