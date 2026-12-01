from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="NBA Breakout Radar | Eclipse Analytics", layout="wide")
st.caption("ECLIPSE ANALYTICS   /   GROUP D")
st.title("NBA Breakout Radar")
st.write("Which NBA players could add at least five points per game in 2026–27? Explore the model’s rankings using their 2025–26 stats.")

@st.cache_data
def load_predictions():
    data = pd.read_csv(ROOT / "data/processed/predictions_2026_27.csv")
    data = data.sort_values(["breakout_score", "player"], ascending=[False, True]).reset_index(drop=True)
    data["Rank"] = data.index + 1
    return data

data = load_predictions()
board, method = st.tabs(["Candidate leaderboard", "Model performance"])
with board:
    left, right = st.columns([2, 1])
    query = left.text_input("Search players", placeholder="Enter a player name")
    pool = right.selectbox("Candidate pool", ["Historical eligibility", "All scored players"])
    rows = data
    if pool == "Historical eligibility":
        rows = rows[(rows.age <= 27) & (rows.g >= 40)]
    rows = rows[rows.player.str.contains(query.strip(), case=False, regex=False, na=False)]
    st.caption(f"{len(rows)} players shown · Rank is among all {len(data)} scored players. Higher scores indicate stronger model signals.")
    if rows.empty:
        st.info("No players match. Try another name or change the candidate pool.")
    else:
        fields = {"Rank":"Rank", "player":"Player", "breakout_score":"Model score", "age":"Age", "g":"Games", "pts_per_game":"PPG", "mp_per_game":"MPG"}
        table = rows[list(fields)].rename(columns=fields)
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={"Model score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)})
        st.subheader("Player profile")
        player_id = st.selectbox("Player", rows.player_id.tolist(), format_func=rows.set_index("player_id").player.to_dict().get)
        player = rows[rows.player_id == player_id].iloc[0]
        for col, label, value in zip(st.columns(4), ["Model score", "Points per game", "Minutes per game", "True shooting"], [f"{player.breakout_score:.3f}", f"{player.pts_per_game:.1f}", f"{player.mp_per_game:.1f}", f"{player.ts_percent:.1%}"]):
            col.metric(label, value)
with method:
    st.subheader("What counts as a breakout?")
    st.write("The project labels a player as a breakout if scoring rises by at least 5 PPG the following season. Historical evaluation requires age 27 or younger in the starting season and at least 40 games in each season. The leaderboard’s historical eligibility filter applies the starting-season criteria.")
    st.subheader("How did the model perform?")
    result = pd.read_csv(ROOT / "reports/week_08/final_test_metrics.csv").iloc[0]
    st.write(f"The team selected a class-balanced logistic regression using earlier seasons for training and later seasons for validation. The held-out test included {int(result.actual_breakouts)} breakouts in {int(result.n_test)} player-seasons.")
    for col, key, label in zip(st.columns(3), ["precision", "recall", "average_precision"], ["Precision", "Recall", "Average precision"]):
        col.metric(label, f"{result[key]:.1%}")
    st.caption("Precision measures how many flagged players broke out. Recall measures how many actual breakouts the model flagged. Use scores to rank candidates. A score of 0.90 does not establish a 90% chance of a breakout.")
