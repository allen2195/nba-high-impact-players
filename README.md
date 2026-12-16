# Rule-Based Classification of High-Impact NBA Players

Student: Allen Nyombayire Mukundwa
Student ID: 481359
Course: Python and SQL

## Project Overview

This project uses a rule-based analytical approach to identify "high-impact" NBA players. Instead of using "black-box" machine learning, I engineered a custom Impact Score to categorise players based on scoring, playmaking, rebounding, minutes, usage and shooting efficiency. Each metric is standardised before being combined, so no single large-scale metric dominates the score. Players in the top 25% (75th percentile) are classified as High Impact.

The project demonstrates a full data pipeline: cleaning data in Python with Pandas and NumPy, custom functions, exploratory analysis with 7 Seaborn/Matplotlib plots, SQL JOINs and aggregations in SQLite, and an interactive Streamlit dashboard.

## Dataset

Source: https://www.kaggle.com/datasets/double0x2/nba-analytics-dataset-players-teams-and-context?select=players_master.csv

File: `players_master.csv` (497 players, kept with its original filename for reproducibility)

## Tech Stack

- Language: Python 3.11
- Libraries: Pandas, NumPy, Matplotlib, Seaborn, Streamlit
- Database: SQLite (`nba_high_impact.db`, rebuilt by the notebook if missing)

## Files

- `high_impact_players.ipynb` - main notebook, run top to bottom
- `analysis.py` - same code as a plain script, for headless running
- `app.py` - Streamlit dashboard
- `players_master.csv` - dataset
- `nba_high_impact.db` - SQLite database with `players`, `teams` and `categories` tables
- `NBA presentation.pdf` - project presentation/report
- `requirements.txt` - dependencies

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Notebook: open `high_impact_players.ipynb` in Jupyter and run all cells from top to bottom. All paths are relative, so keep the notebook in the same folder as `players_master.csv`.

Script version:

```bash
python analysis.py
```

Dashboard:

```bash
streamlit run app.py
```

## Key Features

- Custom functions: `load_players`, `clean_players`, `add_impact_score`, `build_team_summary`, `save_to_sqlite`, `run_query`
- Feature engineering: standardised composite Impact Score, top-quartile rule
- 7 plots: count, histogram, box, violin, correlation heatmap, scatter, top 10 bar
- SQL: three tables (`players`, `teams`, `categories`), JOINs between them, GROUP BY aggregations, HAVING, ORDER BY and LIMIT ranking
- Streamlit dashboard with category and team filters, reading through a SQL JOIN

## Streamlit Dashboard

Live app: https://nba-high-impact-players.streamlit.app/
