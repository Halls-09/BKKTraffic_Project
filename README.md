# BKK Traffic

**Predict which Bangkok road segments will be congested one hour from now, and identify what drives congestion.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/deps-uv-DE5FE9)
![DuckDB](https://img.shields.io/badge/warehouse-DuckDB-FFF000?logo=duckdb&logoColor=black)
![Airflow](https://img.shields.io/badge/orchestration-Airflow%203.1-017CEE?logo=apacheairflow&logoColor=white)
![LightGBM](https://img.shields.io/badge/model-LightGBM%20%2B%20XGBoost-2A78D6)
![MLflow](https://img.shields.io/badge/registry-MLflow-0194E2?logo=mlflow&logoColor=white)

Course project for **CSS 342 Data Science and Data Engineering** (academic year 2569). The repo has three parts:

- **Data pipeline:** turns 202M raw iTIC probe records into a leakage-safe feature table.
- **Forecasting model:** benchmarked against strong baselines with day-level statistical testing.
- **Online MLOps system:** re-scores every road every 15 minutes, monitors drift and promotes models through a champion/challenger gate.

---

## Table of contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Methodology](#methodology)
- [Limitations](#limitations)
- [Development](#development)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

---

## Results at a glance

Evaluated on a held-out test period (7–30 Sep 2022, target times 06:00–22:00, 2.74M rows). The test period was never used for model selection.

| Model | PR-AUC | F1 | Precision@50 |
|---|---:|---:|---:|
| **LightGBM + XGBoost (ensemble)** | **0.683** | **0.636** | **85%** |
| LightGBM | 0.671 | 0.630 | 84% |
| Logistic regression | 0.658 | 0.621 | 83% |
| Historical average *(baseline)* | 0.647 | 0.615 | 82% |
| Persistence, "same as now" *(baseline)* | 0.495 | 0.529 | 59% |
| Random *(baseline = jam rate)* | 0.295 | 0.455 | 41% |

- **2.3× better than random.** 85% of the 50 roads flagged as highest-risk in each 15-minute round actually jam.
- **Beats the historical average on every one of the 24 test days.** The PR-AUC gain is +0.033 (95% CI +0.028 to +0.038, paired day-block bootstrap).
- **Recurring patterns drive most of the predictions.** "How often does this road usually jam at this time" accounts for 47% of SHAP attribution. Rain (4%) and citizen reports (1%) matter little.
- **Statistical tests (fixed effects, permutation):**
  - Holidays cut evening congestion by about 16 points, and the day before a holiday adds about 8 points.
  - Payday has no effect (p = 0.64).
  - Rain slows traffic by only about 1% of free-flow speed.

The full write-up is in [`reports/BKK_Traffic_Report.docx`](reports/BKK_Traffic_Report.docx).

---

## How it works

```mermaid
flowchart LR
    subgraph Sources
        A[iTIC probe speeds<br/>every 10 min]
        B[Open-Meteo rain]
        C[TMC location table<br/>+ 50 districts]
        D[Calendar · Traffy Fondue]
    end
    subgraph Lakehouse
        R[(Raw<br/>CSV · SHA-256)]
        BR[(Bronze<br/>Parquet)]
        S[(Silver<br/>16 quality rules<br/>segment × 15 min)]
        G[(Gold<br/>78 features + labels)]
    end
    subgraph ML
        M[LightGBM + XGBoost]
        O[Online system<br/>tick every 15 min<br/>nightly drift + retrain]
        REG[MLflow registry<br/>champion / challenger]
    end
    A & B & C & D --> R --> BR --> S --> G --> M
    G --> O <--> REG
```

| Stage | What happens | Code |
|---|---|---|
| **Ingest** | Schema gate, SHA-256 manifest, lineage columns, idempotent atomic writes | [`src/bkk_traffic/ingest/`](src/bkk_traffic/ingest/) |
| **Validate** | 16 row rules (SQL) with quarantine, day-level gates, `pandera` contract | [`src/bkk_traffic/validate/`](src/bkk_traffic/validate/) |
| **Transform** | 10-min snapshots → 15-min buckets, time-overlap weighted, plus a road-graph of downstream segments | [`src/bkk_traffic/transform/`](src/bkk_traffic/transform/) |
| **Features** | 78 features in 8 groups, all known at forecast time; out-of-fold historical profiles | [`src/bkk_traffic/features/`](src/bkk_traffic/features/) |
| **Model** | Baselines → logistic → LightGBM → LightGBM + XGBoost ensemble | [`experiments/`](experiments/) |
| **Serve & monitor** | 15-min scoring, PSI / label / performance drift, gated promotion | [`src/bkk_traffic/online/`](src/bkk_traffic/online/) |

Each stage runs as an Airflow DAG ([`dags/`](dags/)). Every stage can also be run by hand from the CLI.

---

## Quickstart

**Prerequisites:** [uv](https://docs.astral.sh/uv/) ≥ 0.11 and Git. Docker Desktop is optional and only needed for Airflow. Python 3.12 is installed by `uv` automatically.

```bash
git clone https://github.com/Halls-09/BKKTraffic_Project.git
cd BKKTraffic_Project

uv sync                                   # create .venv from uv.lock (includes dev tools)
uv run pre-commit install                 # ruff + file checks on every commit
uv run python -m ipykernel install --user --name bkk-traffic --display-name "BKK Traffic (3.12)"
```

Verify the install:

```bash
uv run python -c "import bkk_traffic, lightgbm, duckdb, polars; print('ok')"
uv run pytest
```

> **Note:** raw data is not in the repo (about 35 GB). Put the files in `data/raw/real/` (see [Data](#data)) before you run the pipeline.

---

## Usage

All commands run from the repo root.

### 1. Build the data pipeline

```bash
uv run python -m bkk_traffic.ingest.itic 2022-06-01 2022-09-30          # raw → bronze
uv run python -m bkk_traffic.ingest.reference                            # weather, locations, calendar, Traffy
uv run python -m bkk_traffic.validate.itic 2022-06-01 2022-09-30         # bronze → silver (+ quarantine)
uv run python -m bkk_traffic.transform.itic_15min 2022-06-01 2022-09-30  # 10-min → 15-min buckets
uv run python -m bkk_traffic.transform.segments                          # segment dimension + road graph
uv run python -m bkk_traffic.features.gold 2022-06-01 2022-09-30         # gold feature table
```

Or run the same steps through Airflow:

```bash
docker compose --env-file .env.airflow up airflow-init
docker compose --env-file .env.airflow up -d            # UI at http://localhost:8080
```

### 2. Train and evaluate

| Experiment | What it answers |
|---|---|
| [`06_congestion_1h`](experiments/06_congestion_1h/) | Main classifier vs. baselines, precision@K, per-segment accuracy |
| [`07_benchmark`](experiments/07_benchmark/) | Every model on the same test rows, with bootstrap CIs vs. the historical average |
| [`hypotheses/`](experiments/hypotheses/) | H0–H5: noise ceiling, feature value, rain, downstream roads, flood districts, calendar |
| [`notebooks/`](experiments/notebooks/) | End-to-end series: EDA → baselines → LightGBM → SHAP → rolling CV + ensemble |

```bash
uv run jupyter lab experiments/
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # experiment tracking
```

### 3. Predict

```bash
uv run python scripts/predict.py --ts "2022-09-22 16:00" --top 20 --explain 3
```

This ranks every segment by its probability of congestion one hour after `--ts`. `--explain N` adds SHAP reasons for the top N segments.

### 4. Run the online system

```bash
uv run python -m bkk_traffic.online.replay --reset          # replay 24 Aug – 30 Sep 2022, tick by tick
uv run streamlit run src/bkk_traffic/online/dashboard.py   # live monitor
```

In production the same logic runs as three DAGs:

| DAG | Schedule | Purpose |
|---|---|---|
| `bkk_online_tick` | every 15 min | Score all segments and update the SGD learner |
| `bkk_online_nightly` | 01:30 | Compute metrics, check drift, run the shadow gate, retrain |
| `bkk_online_bootstrap` | once | Initial setup |

Design notes: [`docs/online_ml.md`](docs/online_ml.md).

### 5. Demos

| Demo | Command |
|---|---|
| Online learning replay | `uv run streamlit run experiments/08_online_demo/app.py` |
| Drift lab (PSI, Page-Hinkley, champion vs. challenger) | `uv run streamlit run experiments/09_drift_lab/app.py` |
| Forecast any future date with rain scenarios | `uv run streamlit run experiments/11_future_forecast/app.py` |

---

## Repository layout

```
.
├── configs/config.yaml        # single source of truth: splits, thresholds, gates, with rationale
├── dags/                      # Airflow DAGs (pipeline + online system)
├── src/bkk_traffic/
│   ├── ingest/                # raw → bronze
│   ├── validate/              # quality rules, quarantine, data contract
│   ├── transform/             # 15-min buckets, segment dimension, road graph
│   ├── features/              # gold feature table
│   ├── models/                # shared training / evaluation runner
│   └── online/                # online scoring, monitoring, registry
├── experiments/               # numbered experiments, each with README + params
├── scripts/                   # CLI tools (predict, DuckDB inspector)
├── tests/                     # unit + leakage (as-of cutoff) tests
├── docs/                      # data dictionaries, online ML design
├── reports/                   # report, figures, saved metrics
└── data/                      # git-ignored: raw / bronze / silver / gold / duck
```

`src/{ingest,transform,quality,warehouse}`, `run_pipeline.py` and `docker-compose.de-phase.yaml` come from the `DE-Phase` branch (DuckDB medallion pipeline). They are due to move under `src/bkk_traffic/`. See [`docs/README_DE-Phase.md`](docs/README_DE-Phase.md).

---

## Data

| Source | Content | Size | Licence |
|---|---|---|---|
| [iTIC Foundation](https://www.iticfoundation.org/) | Probe speeds per road segment, every 10 min, 1 Jun – 30 Sep 2022 | 202M rows · 35 GB | CC BY 4.0 |
| iTIC TMC Location Table (Thailand Table 19 v3.2) | Coordinates, road names, segment topology | 23,239 points | CC BY-SA 4.0 |
| [Open-Meteo](https://open-meteo.com/) Historical Weather API | Hourly rain and temperature at 3 points | 8,784 rows | CC BY 4.0 |
| [OCHA / HDX](https://data.humdata.org/) | Boundaries of Bangkok's 50 districts | 50 polygons | CC BY-IGO |
| Bank of Thailand + team calendar | Public holidays, paydays | 122 days | — |
| [Traffy Fondue](https://www.traffy.in.th/) | Citizen flood / traffic reports, aggregated per district (train period only) | 50 districts | — |

**Privacy:** the repo holds only segment-level aggregates. It has no vehicle-level data, and no individual Traffy reports or report text. Data dictionaries: [`docs/data_dictionary_raw_real.md`](docs/data_dictionary_raw_real.md) and [`docs/data_dictionary.md`](docs/data_dictionary.md).

---

## Methodology

- **Unit of analysis:** one road segment (one direction) × one 15-minute bucket. 4,067 target segments.
- **Label:**
  - `target_ratio` = speed in the bucket one hour ahead ÷ free-flow speed of that segment.
  - Free-flow speed = P90 of the segment's speeds in the train period.
  - Congested = `target_ratio < 0.5`.
- **Time-based split:**

  | Split | Dates |
  |---|---|
  | Train | 1 Jun – 23 Aug |
  | Validation | 24 Aug – 6 Sep |
  | Test | 7 – 30 Sep |

  Rows whose target crosses a split boundary are purged.
- **Leakage controls (each one has a test in [`tests/`](tests/)):**
  - A feature may only use buckets whose `available_time` ≤ forecast time.
  - Rain uses completed hours only.
  - Free-flow speed and historical profiles are computed from train data only. For train rows they are out-of-fold (7-day blocks × 5 folds).
- **Primary metric: PR-AUC.** The data is imbalanced (≈ 30% congested), so PR-AUC is threshold-free and its chance level equals the jam rate.
- **Secondary metrics:** F1 at the threshold chosen on validation, onset recall, precision@K, Brier score and ECE.
- **Inference:**
  - Paired day-block bootstrap over the 24 test days, with Holm correction.
  - Fixed-effects regression with clustered standard errors for factor effects.
  - Day-level permutation tests for calendar effects.

---

## Limitations

- **Four months of one rainy season.** Stability across seasons and years is untested.
- **Noisy labels.** 22% of adjacent 15-min buckets flip state. Even an oracle that knows the true state 15 minutes before the target only reaches F1 ≈ 0.64.
- **Non-recurring jams.** Jams that happen where a road is usually clear are rarely caught (~3%). These need incident or event data that this project does not have.
- **Coarse weather.** Rain comes from only 3 points across the city, so rain effects are likely underestimated.
- **Online system not yet evaluated.** It is fully implemented, but the replay has not run the full period.

---

## Development

```bash
uv run pytest                     # all tests
uv run ruff check . --fix         # lint
uv run ruff format .              # format
uv add <package>                  # add a dependency (commit pyproject.toml + uv.lock together)
```

**Conventions:**
- Branch off `main` (`de/…`, `ds/…`, `mle/…`) and open a pull request.
- Never commit raw data, `.env*` or MLflow stores.
- Every threshold and decision lives in `configs/config.yaml` with its rationale.
- New features need an as-of (leakage) test.
- Code reused by notebooks goes in `src/bkk_traffic/`.

---

## Team

| Name | Role | Focus |
|---|---|---|
| Thanakorn Kandee | Data Engineer | Ingestion, data contract, quality gates, DuckDB warehouse |
| Aphichet Chaisat | Data Scientist | EDA, hypotheses H0–H5, baselines, LightGBM / ensemble, SHAP |
| Sarit Sridit | ML Engineer | Orchestration, model registry, monitoring, dashboard |

---

## Acknowledgements

Traffic data © [iTIC Foundation](https://www.iticfoundation.org/). Weather data by [Open-Meteo](https://open-meteo.com/). District boundaries from OCHA / HDX. Citizen reports from [Traffy Fondue](https://www.traffy.in.th/).

This is an academic project and is not affiliated with any of the data providers.
