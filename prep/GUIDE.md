# Preprocessing guide

These scripts clean the Paris 2024 data for two models:

1. **Match winner** (logistic regression) for team sports.
2. **Athlete segmentation** (K-Means) and brand sponsorship recommendation.

They prepare data only. The final models are not included.

## What each file does

| File | What it does |
|---|---|
| `common.py` | Shared cleaning used by both scripts |
| `prep_matches.py` | Builds the match winner data |
| `prep_athletes.py` | Builds the segmentation and recommendation data |
| `brands.csv` | Five **fictional** brands, to replace or extend |
| `requirements.txt` | Python libraries to install |
| `README.md` | Short run notes and modelling notes |

### `common.py`
- Keeps athletes (not alternates) and removes duplicates.
- Treats a height of 0 as missing.
- Computes age on 26 July 2024 and each country's delegation size.
- Maps Olympic country codes to continents.
- Reads list columns, including badly formatted rows.

### `prep_matches.py`
- Covers Basketball, Handball, Volleyball, Football and Water Polo.
- Computes each team's average height and age, delegation size, coaches and continent.
- Finds each winner from `result_WLT`, or from the score if that is missing. Draws are dropped.
- Randomly picks which side is team A (fixed seed).
- Creates `diff_*` columns (team A minus team B).

### `prep_athletes.py`
- Removes under-18s.
- Groups sports into 8 families.
- Counts events and medals (points: gold 3, silver 2, bronze 1) and flags finalists.
- Turns hobby text into yes/no interests.
- Builds the scaled K-Means table. Height, gender and country are left out.
- Converts the brands into yes/no columns.

## How to run

### 1. Add the data
Download the [Kaggle dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) and place it in a `data/` folder next to the scripts:

```
preprocessing/
├── common.py
├── prep_matches.py
├── prep_athletes.py
├── brands.csv
├── requirements.txt
└── data/
    ├── athletes.csv, teams.csv, medallists.csv, ...
    └── results/
```

### 2. Install and run
From inside `preprocessing/`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

python prep_matches.py
python prep_athletes.py
```

Do not run `common.py` directly. Expect about 307 matches and 10,719 athletes (tested on a public GitHub copy of the data).

## Outputs (in `processed/`)

| File | Use |
|---|---|
| `matches.csv` | Train the logistic regression: `diff_*` inputs, `a_won` target |
| `team_features.csv` | "Pick two teams" demo |
| `athlete_kmeans_matrix.csv` | Train K-Means (drop `code` first) |
| `athlete_profiles.csv` | Describe clusters and show athletes |
| `brands_encoded.csv` | Score athletes against brands |
| `athlete_scaler.joblib` | Saved scaler for the numeric athlete columns |

## Notes for training
- In the logistic regression, scale with `StandardScaler(with_mean=False)` and set `fit_intercept=False`, so swapping teams mirrors the probability.
- Split with `GroupKFold` by sport, or by date.
- Do not add medals to the match features, because they leak the outcome.
- Add `data/`, `processed/` and `.venv/` to `.gitignore`.
