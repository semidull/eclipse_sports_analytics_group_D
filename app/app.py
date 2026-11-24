from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NBA Breakout Radar", layout="wide")
st.title("NBA Breakout Radar")
st.write("Which player characteristics predict scoring breakouts?")
st.caption("Scores are model estimates, not guaranteed real-world probabilities.")

path = Path("data/processed/predictions_2026_27.csv")
if not path.exists():
    st.info("Predictions are in progress. Run src/finalize_model.py first.")
    st.stop()

predictions = pd.read_csv(path)
needed = {"player", "breakout_score"}
if not needed.issubset(predictions.columns):
    st.error("Prediction file is missing required columns.")
    st.stop()

leaderboard = predictions.sort_values("breakout_score", ascending=False)
leaderboard = leaderboard[["player", "breakout_score"]].head(20)

st.subheader("2026–27 Breakout Candidate Leaderboard")
st.dataframe(leaderboard, hide_index=True, use_container_width=True)

st.subheader("Top 10 Model Scores")
st.bar_chart(leaderboard.head(10).set_index("player")["breakout_score"])

st.caption("Trained on completed historical NBA seasons; future outcomes are unknown.")
