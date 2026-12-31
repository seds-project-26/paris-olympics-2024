# AGENTS.md

## 1. Project
- 4-student university project (14 days: Sat 19 Dec 2026 -> Sat 2 Jan 2027) building a multi-tab **Gradio 6** (`gradio==6.34.0`) app on the **Paris 2024 Olympics** Kaggle dataset (`piterfm/paris-2024-olympic-summer-games`).
- Layout: global sidebar filters + 4 analytic tabs (`Overview`, `Global`, `Athletes`, `Arena`) + `AI Lab` tab with 2 tabular ML sub-tabs (`m1`, `m2`).
- **Weights & Biases** (`wandb==0.32.0`) handles dataset/model artifacts, registry lineage, and inference logging; deployed on the **Render free tier** (see [README.md](README.md)).

## 2. Hard Constraints
- **Zero cost:** Free tools only (except W&B academic plan); never add a payment method, paid service, or Docker.
- **Minimal:** No CI, pre-commit, linters, test suites, packaging (`pyproject.toml`), notebooks, contribution guides, or new top-level folders.
- **Classical tabular ML only:** Linear/logistic regression, trees, forests, gradient boosting, clustering; **no NLP, text models, deep learning, PyTorch, or transformers**.
- **Render free tier = 512 MB RAM**, ephemeral disk, sleeps after 15 idle minutes (no keep-alive pings); lazy-load models, aggregate before plotting, check RAM before adding dependencies.
- **Do not assume:** Verify APIs against installed packages or official docs.

## 3. Team Workflow
- 4 members (`M1`–`M4`); work on a feature branch and open a PR to `main` (`M1` merges; `main` auto-deploys to Render; nobody pushes directly to `main` after `M1`'s initial commit).
- Before opening a PR: run `git pull --rebase origin main` on your branch and verify `python app.py` boots.
- `requirements.txt`: append new pinned dependencies only; do not bump existing pins.
- Never commit `.env`, `artifacts/`, `wandb/`, `assets/dataset/`, API keys, or dataset CSVs (all ignored in `.gitignore`).

## 4. Ownership Map
| Owner | Files |
| --- | --- |
| **M1** | `app.py`, `monitoring.py`, `tabs/filters.py`, `scripts/upload_dataset.py`, `scripts/fetch_artifacts.py`, `ai_lab/m1.py`, `training/m1_train.py`, `prep/prep_matches.py`, `config.py`, `data.py`, `README.md`, Render/W&B setup |
| **M2** | `training/common.py`, `training/features_m1.py`, `training/features_m2.py`, `ai_lab/common.py`, `ai_lab/m2.py`, `training/m2_train.py`, `prep/prep_athletes.py`, `prep/common.py`, `prep/brands.csv` |
| **M3** | `tabs/tab1_overview.py`, `tabs/tab2_global.py`, `prep/medals.py`, `prep/continents.py` |
| **M4** | `tabs/tab3_athletes.py`, `tabs/tab4_arena.py`, `prep/athletes.py`, `prep/schedule.py`, `assets/` |

## 5. Interfaces That Must Not Break
- `data.py` (`MEDAL_TYPES = ["Gold Medal", "Silver Medal", "Bronze Medal"]`):
  - `get_data() -> dict[str, pd.DataFrame]` (`lru_cache`): keys `athletes`, `athlete_disc`, `medals`, `medals_total`, `nocs`, `events`, `schedule`.
  - `apply_filters(data: dict[str, pd.DataFrame], nocs: list[str] | None, sports: list[str] | None, medal_types: list[str] | None) -> dict[str, pd.DataFrame]` — `"Sport"` = `discipline`; `medal_types` filters ONLY `'medals'`.
  - `filter_options(data: dict[str, pd.DataFrame]) -> tuple[list[str], list[str]]` -> `(noc_choices, sport_choices)`.
- `prep/*.py`: `clean_athletes(raw_athletes: pd.DataFrame) -> pd.DataFrame`, `dedupe_medals(medallists: pd.DataFrame) -> pd.DataFrame`, `add_continent(nocs: pd.DataFrame) -> pd.DataFrame`, `clean_schedule(schedules: pd.DataFrame, venues: pd.DataFrame | None = None) -> pd.DataFrame`.
- `tabs/`: `filters.build_filters() -> dict` returns `{"noc", "sport", "medal"}`; each `tab*.py` exposes `build(filters: dict) -> None`.
- `ai_lab/`: `ai_lab/__init__.py` sets `MODULES = [m1, m2]`; each `mX.py` defines `TITLE`, `load()` (cached, returns `None` if `MODELS_DIR / "mX"` missing/empty), `build_tab()`.
- `ai_lab/common.py`: `model_dir_if_ready(key: str) -> Path | None`, `not_trained_card(title: str, key: str) -> str`, `confidence_label(p: float | None) -> str`, `explanation_bar(names: list[str], values: list[float], as_percent: bool = False) -> go.Figure`, `feedback_row(model_name: str, inference_id) -> tuple[gr.Button, gr.Button, gr.Markdown]`.
- `monitoring.py`: `log_inference(model: str, inputs: dict[str, Any], prediction: Any, confidence: float | None, latency_ms: float) -> str` and `log_feedback(model: str, inference_id: str, thumbs_up: bool) -> None` — lazy single W&B run, thread-safe, flushes Table + Histograms every 20 rows and on `atexit`, must **never raise**, no-op without `WANDB_API_KEY` or when `WANDB_MODE=disabled`.
- `training/common.py` & `config.py`: `start_run(job_type: str, config: dict[str, Any] | None = None)` and `log_model(run, key: str, local_dir: str | Path, metrics: dict[str, Any], reference_stats: dict[str, Any]) -> None` using `DATASET_ARTIFACT` (`"dataset"`), `DATASET_ALIAS` (`"latest"`), `MODEL_ARTIFACTS`, `MODEL_ALIAS` (`"production"`), `MODEL_REGISTRY_TARGETS`, `require_wandb_env()`.

## 6. Commands (verified in repo)
- Setup: `python -m venv .venv` -> activate -> `pip install -r requirements.txt` -> `cp .env.example .env`
- Fetch artifacts (local cache / Render build): `python scripts/fetch_artifacts.py` (`--force` to re-download)
- Run app: `python app.py` (use `WANDB_MODE=disabled python app.py` for local testing)
- Upload dataset once (M1 only): `python scripts/upload_dataset.py <local_dataset_dir>`
- Train a model: `python -m training.m1_train` or `python -m training.m2_train`
- Render build/start: build `pip install -r requirements.txt && python scripts/fetch_artifacts.py`; start `python app.py`

## 7. Data Facts & Quirks
- `athletes.csv`: 11,113 rows; `disciplines` is a string like `"['Swimming']"` with 2 malformed values (`[Athletics]`, `[Equestrian]` without quotes); 32 athletes have 2+ disciplines.
- `height`/`weight` use `0` as missing (weight usable ~321, height ~5,081): convert `0` -> `NaN`.
- `medallists.csv` (2,315 rows) is per person: dedupe key `(discipline, event, medal_type, code_team if present else code_athlete)` -> 1,044 medals vs `medals_total.csv` 1,043 (only `INA` differs); use `medals_total.csv` for official country totals.
- `nocs.csv` has 224 IOC codes (incl. historical); 206 appear in `athletes.csv`. Use `country_converter` (`src="IOC"`, `to="Continent_7"`) + manual override dict (e.g. `AIN`, `EOR`).
- `schedules.csv` (3,895 rows, 47 raw `discipline` values) includes Opening/Closing Ceremony rows (exclude them -> 45 sports). `events.csv` (329 rows) uses `sport`, not `discipline`.
- Venue locations are mapped statically via `assets/venues_geo.csv` in `prep/schedule.py`; **never geocode at runtime**.

## 8. Platform Notes
- **Gradio 6 (`6.34.0`):** `theme`, `css`, `js`, `head`, `allowed_paths`, `footer_links` are `launch()` args (not `gr.Blocks()`); `gr.Sidebar` and `gr.set_static_paths` are verified present in `6.34.0`; `px.scatter_map` is verified working in `tabs/tab4_arena.py`.
- **Render:** `app.py` binds `HOST` (default `0.0.0.0`) and `PORT` (default `7860`; Render sets `10000`). `.python-version` is `3.12`.
- **W&B (`0.32.0`):** Runs use the **team entity** to link artifacts (`wandb-registry-{REGISTRY_NAME}/{COLLECTION_NAME}`).

## 9. Agent Conduct
- Prefer editing existing files over adding files; keep functions small; comment only interfaces.
- Do not run network/credentialed commands (W&B, Render, GitHub) unless explicitly asked; never print or commit keys.
- Before finishing any change, verify `python app.py` boots (or state why you could not run it).
