# Paris 2024 Olympics Analytics & AI Lab

## Overview
Multi-tab **Gradio 6** application exploring the **Paris 2024 Summer Olympics** dataset (`piterfm/paris-2024-olympic-summer-games`), built for data exploration, interactive filtering, and classical tabular ML inference with Weights & Biases lineage and production monitoring.

- **Audience:** Sports analysts, students, and Olympics fans comparing delegation standings, athlete demographics, venue schedules, and model-driven predictions.
- **Analytic Views:** Global sidebar filters (`NOC / Country`, `Sport`, `Medal Type`) driving four interactive tabs (`Overview`, `Global`, `Athletes`, `Arena`).
- **AI Lab:** Two lazily loaded tabular models (`Match Winner` and `Athlete Sponsor Match`) with feature explanations and live W&B inference/feedback monitoring.

## Live app link
https://paris-olympics-2024.onrender.com/

## W&B project link
- **Project:** https://forge.coreweave.com/wandb/seds-project-26/seds-project-26
- **Model Registry:** https://forge.coreweave.com/wandb/seds-project-26/seds-project-26/artifacts/

## Workflow
- Every teammate works on a feature branch and opens a Pull Request (PR) targeting `main`.
- **M1** reviews and merges PRs into `main`.
- Pushes/merges to `main` auto-deploy to Render.

## Setup
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env   # fill in WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
python scripts/fetch_artifacts.py
python app.py
```

Run locally without sending test clicks to W&B:
```bash
WANDB_MODE=disabled python app.py
```

## Project layout
- `prep/`: Data cleaning modules transforming raw CSVs into canonical `data.py` tables and model-ready datasets (`prep_matches.py`, `prep_athletes.py`).
- `tabs/`: Gradio analytic tabs (`Overview`, `Global`, `Athletes`, `Arena`) and global sidebar filters.
- `ai_lab/`: Gradio AI Lab sub-tabs (`m1`, `m2`) with lazy model loading and shared feedback/explanation helpers (`common.py`).
- `training/`: Feature pipelines and W&B training, sweep, and registry scripts for `m1` and `m2`.
- `scripts/`: One-off dataset upload (`upload_dataset.py`) and artifact cache/build downloader (`fetch_artifacts.py`).
- `assets/`: Static committed reference files (`venues_geo.csv`, Olympic Sans/Headline fonts, hero/sidebar artwork).

## Models
| Model | Problem | Data | Metrics | W&B run link |
| --- | --- | --- | --- | --- |
| `m1` | Team-sport match winner (SGD logistic regression, 5 sports) | `dataset` (`matches.csv`, 307 matches) | Test: 67.9% acc / 0.6309 log loss (56 matches) | https://forge.coreweave.com/wandb/seds-project-26/seds-project-26/runs/g2xh24uu |
| `m2` | Athlete segmentation & fictional sponsor match (K-Means `k=6` + rule-based scoring) | `dataset` (`athlete_profiles.csv`, 10,719 adult athletes; `brands_encoded.csv`, 5 fictional brands) | Silhouette: 0.3493 / Davies-Bouldin: 1.0898 (inertia 16,029.7) | https://forge.coreweave.com/wandb/seds-project-26/seds-project-26/runs/ldmaocy3 |

## Deploy on Render
- **Service type:** Render Free Web Service (512 MB RAM, ephemeral disk, sleeps when idle)
- **Build command:** `pip install -r requirements.txt && python scripts/fetch_artifacts.py`
- **Start command:** `python app.py`
- **Environment variables:** `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` (and optionally `WANDB_MODE`)

## Data sources and credits
- **Kaggle Dataset:** `piterfm/paris-2024-olympic-summer-games`
- **Competition Venues:** Paris 2024 competition sites, published via **data.gouv.fr** under **Licence Ouverte 2.0** (attribution required).

## Team
- **M1:** App shell, design system, global filters, W&B setup & monitoring, Model 1 (Match Winner)
- **M2:** Training helpers, feature pipelines, AI Lab shared helpers, athlete prep.
- **M3:** Medals & continents preprocessing, Overview & Global analytic tabs
- **M4:** Athletes & schedule preprocessing, Athletes & Arena analytic tabs, static assets, Model 2 (Athlete Sponsor Match)
