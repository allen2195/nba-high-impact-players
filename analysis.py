"""Headless version of high_impact_players.ipynb."""
import matplotlib
matplotlib.use("Agg")
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
DATA_PATH = Path("players_master.csv")
DB_PATH = Path("nba_high_impact.db")
IMPACT_COLS = ["BASE_PTS", "BASE_AST", "BASE_REB", "BASE_MIN", "ADV_USG_PCT", "ADV_EFG_PCT"]


def load_players(path=DATA_PATH):
    """Load the real Kaggle NBA dataset and strip column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_players(df, impact_cols=IMPACT_COLS):
    """Remove duplicates, coerce impact metrics to numeric, drop incomplete rows."""
    df = df.drop_duplicates(subset="PLAYER_ID").copy()
    for col in impact_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=impact_cols).reset_index(drop=True)


def add_impact_score(df, impact_cols=IMPACT_COLS, quantile=0.75):
    """Standardise each metric with NumPy/Pandas, sum to an Impact Score, label top quartile."""
    df = df.copy()
    z_scores = (df[impact_cols] - df[impact_cols].mean()) / df[impact_cols].std(ddof=0)
    df["impact_score"] = np.round(z_scores.sum(axis=1), 3)
    threshold = df["impact_score"].quantile(quantile)
    df["high_impact"] = np.where(df["impact_score"] >= threshold, 1, 0)
    return df, threshold


def build_team_summary(df):
    """Aggregate player results to one row per team, for the SQL JOIN."""
    return (
        df.groupby("BASE_TEAM_ABBREVIATION", as_index=False)
        .agg(
            team_players=("PLAYER_ID", "count"),
            team_high_impact_players=("high_impact", "sum"),
            team_avg_impact_score=("impact_score", "mean"),
            team_avg_points=("BASE_PTS", "mean"),
        )
        .rename(columns={"BASE_TEAM_ABBREVIATION": "team_abbreviation"})
        .round(3)
    )


def save_to_sqlite(players, teams, db_path=DB_PATH):
    """Save players, teams and category lookup tables to SQLite."""
    categories = pd.DataFrame({
        "high_impact": [0, 1],
        "category_label": ["Non-High Impact", "High Impact"],
        "category_rule": ["Impact Score below 75th percentile", "Impact Score at or above 75th percentile"],
    })
    with sqlite3.connect(db_path) as conn:
        players.to_sql("players", conn, if_exists="replace", index=False)
        teams.to_sql("teams", conn, if_exists="replace", index=False)
        categories.to_sql("categories", conn, if_exists="replace", index=False)
    return db_path


def run_query(sql, db_path=DB_PATH):
    """Run one SQL query and return a DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


players_raw = load_players()
print("Raw shape:", players_raw.shape)
players = clean_players(players_raw)
print("Clean shape:", players.shape)
print(players[["PLAYER_ID", "PLAYER_NAME", "BASE_TEAM_ABBREVIATION"] + IMPACT_COLS].head())
print("Missing values in impact columns:")
print(players[IMPACT_COLS].isna().sum())
players[IMPACT_COLS].describe().round(2)


players, impact_threshold = add_impact_score(players)
print(f"75th percentile threshold: {impact_threshold:.3f}")
print(players["high_impact"].value_counts().rename({1: "High Impact", 0: "Non-High Impact"}))
players.sort_values("impact_score", ascending=False)[
    ["PLAYER_NAME", "BASE_TEAM_ABBREVIATION", "BASE_PTS", "BASE_AST", "BASE_REB", "impact_score", "high_impact"]
].head(10)


# Plot 1: category counts
plt.figure(figsize=(7, 4))
sns.countplot(x="high_impact", data=players)
plt.title("High-Impact vs Non-High-Impact NBA Players")
plt.xlabel("High Impact (1 = Yes, 0 = No)")
plt.ylabel("Number of Players")
plt.tight_layout(); plt.show()


# Plot 2: distribution
plt.figure(figsize=(8, 5))
sns.histplot(players["impact_score"], kde=True)
plt.axvline(impact_threshold, color="red", linestyle="--", label="75th percentile")
plt.title("Distribution of Player Impact Scores")
plt.legend(); plt.tight_layout(); plt.show()


# Plot 3: box plot
plt.figure(figsize=(8, 5))
sns.boxplot(x="high_impact", y="impact_score", data=players)
plt.title("Impact Score by Player Category")
plt.tight_layout(); plt.show()


# Plot 4: violin plot
plt.figure(figsize=(8, 5))
sns.violinplot(x="high_impact", y="impact_score", data=players)
plt.title("Impact Score Distribution by Category")
plt.tight_layout(); plt.show()


# Plot 5: correlation heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(players[IMPACT_COLS + ["impact_score"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation of Impact Score with Performance Metrics")
plt.tight_layout(); plt.show()


# Plot 6: scoring vs impact
plt.figure(figsize=(8, 5))
sns.scatterplot(x="BASE_PTS", y="impact_score", hue="high_impact", data=players)
plt.title("Points per Game vs Impact Score")
plt.tight_layout(); plt.show()


# Plot 7: top 10 players
top10 = players.nlargest(10, "impact_score").sort_values("impact_score")
plt.figure(figsize=(9, 6))
sns.barplot(x="impact_score", y="PLAYER_NAME", data=top10)
plt.title("Top 10 Players by Impact Score")
plt.tight_layout(); plt.show()


teams = build_team_summary(players)
save_to_sqlite(players, teams)
print("Saved players, teams and categories tables to", DB_PATH)
teams.sort_values("team_high_impact_players", ascending=False).head(10)


# Aggregation: count and average impact by category, with category label from a JOIN
run_query("""
SELECT c.category_label,
       COUNT(p.PLAYER_ID) AS player_count,
       ROUND(AVG(p.impact_score), 3) AS avg_impact_score,
       ROUND(AVG(p.BASE_PTS), 2) AS avg_points
FROM players p
JOIN categories c ON c.high_impact = p.high_impact
GROUP BY c.category_label
ORDER BY avg_impact_score DESC;
""")


# JOIN players to team summary: top high-impact players with their team context
run_query("""
SELECT p.PLAYER_NAME, p.BASE_TEAM_ABBREVIATION AS team,
       p.BASE_PTS, p.BASE_AST, p.BASE_REB, p.impact_score,
       t.team_high_impact_players, t.team_avg_impact_score
FROM players p
JOIN teams t ON t.team_abbreviation = p.BASE_TEAM_ABBREVIATION
WHERE p.high_impact = 1
ORDER BY p.impact_score DESC
LIMIT 10;
""")


# Aggregation with JOIN: teams ranked by share of high-impact players
run_query("""
SELECT t.team_abbreviation,
       COUNT(p.PLAYER_ID) AS players,
       SUM(p.high_impact) AS high_impact_players,
       ROUND(100.0 * SUM(p.high_impact) / COUNT(p.PLAYER_ID), 1) AS high_impact_share_pct,
       ROUND(AVG(p.impact_score), 3) AS avg_impact_score
FROM players p
JOIN teams t ON t.team_abbreviation = p.BASE_TEAM_ABBREVIATION
GROUP BY t.team_abbreviation
HAVING COUNT(p.PLAYER_ID) >= 10
ORDER BY high_impact_share_pct DESC, avg_impact_score DESC
LIMIT 10;
""")


# Data quality check in SQL
run_query("""
SELECT COUNT(DISTINCT PLAYER_ID) AS unique_players,
       COUNT(*) AS total_rows,
       SUM(high_impact) AS high_impact_players
FROM players;
""")

print('Analysis complete:', len(players), 'players,', int(players.high_impact.sum()), 'high impact')
