"""Streamlit dashboard for the NBA high-impact player project.

Run from this folder:  streamlit run app.py
If the SQLite database is missing, it is rebuilt from players_master.csv
using the same functions as the notebook (analysis.py).
"""
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nba_high_impact.db"
CSV_PATH = BASE_DIR / "players_master.csv"


def ensure_database():
    if DB_PATH.exists():
        return
    from analysis import add_impact_score, build_team_summary, clean_players, load_players, save_to_sqlite

    players, _ = add_impact_score(clean_players(load_players(CSV_PATH)))
    save_to_sqlite(players, build_team_summary(players), DB_PATH)


@st.cache_data
def load_data():
    ensure_database()
    query = """
        SELECT p.PLAYER_ID, p.PLAYER_NAME, p.BASE_TEAM_ABBREVIATION AS team,
               p.BASE_PTS, p.BASE_AST, p.BASE_REB, p.BASE_MIN,
               p.impact_score, p.high_impact, c.category_label,
               t.team_high_impact_players, t.team_avg_impact_score
        FROM players p
        JOIN categories c ON c.high_impact = p.high_impact
        JOIN teams t ON t.team_abbreviation = p.BASE_TEAM_ABBREVIATION
        ORDER BY p.impact_score DESC
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


st.set_page_config(page_title="NBA Impact Dashboard", layout="wide")
st.title("NBA Player Impact Dashboard")
st.markdown("### Rule-Based Classification of High-Impact Players")

df = load_data()

st.sidebar.header("Filter Results")
categories = st.sidebar.multiselect(
    "Impact category", options=sorted(df["category_label"].unique()),
    default=sorted(df["category_label"].unique()),
)
teams = st.sidebar.multiselect(
    "Team", options=sorted(df["team"].dropna().unique()),
    default=sorted(df["team"].dropna().unique()),
)
filtered = df[df["category_label"].isin(categories) & df["team"].isin(teams)]

if filtered.empty:
    st.error("No players match the selected filters.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Players shown", len(filtered))
col2.metric("High-impact players", int(filtered["high_impact"].sum()))
col3.metric("High Impact threshold", round(df["impact_score"].quantile(0.75), 2))

st.subheader(f"Player Analysis (Showing {len(filtered)} players)")
st.dataframe(filtered, use_container_width=True)

st.markdown("### Impact Score Distribution")
fig, ax = plt.subplots()
sns.histplot(filtered["impact_score"], kde=True, ax=ax)
ax.set_xlabel("Impact Score")
ax.set_ylabel("Number of Players")
st.pyplot(fig)

st.markdown("### Top 10 Players by Impact Score")
st.dataframe(
    filtered.nlargest(10, "impact_score")[["PLAYER_NAME", "team", "impact_score", "category_label"]],
    use_container_width=True,
)

st.markdown("### Comparison Between Player Categories")
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots()
    sns.boxplot(x="category_label", y="impact_score", data=filtered, ax=ax)
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots()
    sns.violinplot(x="category_label", y="impact_score", data=filtered, ax=ax)
    st.pyplot(fig)

st.markdown("### Average Impact Score by Category")
avg_scores = filtered.groupby("category_label", as_index=False)["impact_score"].mean()
fig, ax = plt.subplots()
sns.barplot(x="category_label", y="impact_score", data=avg_scores, ax=ax)
st.pyplot(fig)

st.markdown("### Points per Game vs Impact Score")
fig, ax = plt.subplots()
sns.scatterplot(x="BASE_PTS", y="impact_score", hue="category_label", data=filtered, ax=ax)
st.pyplot(fig)
