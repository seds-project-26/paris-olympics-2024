# Paris 2024 Olympics Analytics & AI Lab

## Overview
TODO: Describe the project goals, target audience, and key insights from the Paris 2024 Summer Olympics dataset.

## Live app link
TODO: Add the deployed Render web service URL.

## W&B project link
TODO: Add the Weights & Biases team project and Model Registry URLs.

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

## Project layout
- `prep/`: Data cleaning modules transforming raw CSVs into the canonical `data.py` tables.
- `tabs/`: Gradio analytic tabs (`Overview`, `Global`, `Athletes`, `Arena`) and global sidebar filters.
- `ai_lab/`: Gradio AI Lab sub-tabs (`m1`–`m4`) with lazy model loading and shared feedback/explanation helpers.
- `training/`: Feature engineering stubs and W&B training/registry scripts for `m1`–`m4`.
- `scripts/`: One-off dataset upload (`upload_dataset.py`) and artifact cache/build downloader (`fetch_artifacts.py`).
- `assets/`: Static committed reference files (e.g., `venues_geo.csv` and Paris 2024 competition sites CSV).

## Models
| Model | Problem | Data | Metrics | W&B run link |
| --- | --- | --- | --- | --- |
| `m1` | Team-sport match winner (SGD logistic regression, 5 sports) | `dataset` (`matches.csv`, 307 matches) | Test: 67.9% acc / 0.6309 log loss (56 matches) | https://forge.coreweave.com/wandb/seds-project-26/seds-project-26/runs/g2xh24uu |
| `m2` | TODO | TODO | TODO | TODO |
| `m3` | TODO | TODO | TODO | TODO |
| `m4` | TODO | TODO | TODO | TODO |

## Deploy on Render
- **Service type:** Render Free Web Service (512 MB RAM, ephemeral disk, sleeps when idle)
- **Build command:** `pip install -r requirements.txt && python scripts/fetch_artifacts.py`
- **Start command:** `python app.py`
- **Environment variables:** `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` (and optionally `WANDB_MODE`)

## Data sources and credits
- **Kaggle Dataset:** `piterfm/paris-2024-olympic-summer-games`
- **Competition Venues:** Paris 2024 competition sites, published via **data.gouv.fr** under **Licence Ouverte 2.0** (attribution required).

## Team
- **M1:** App shell, filters, monitoring, W&B setup, Model 1 (Match Winner)
- **M2:** TODO (Training helpers, feature pipelines, AI Lab UI helpers, Model 2)
- **M3:** TODO (Medals & continents prep, Overview & Global tabs, Model 3)
- **M4:** TODO (Athletes & schedule prep, Athletes & Arena tabs, Model 4)
