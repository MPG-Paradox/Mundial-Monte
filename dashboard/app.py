"""Streamlit dashboard for the World Cup 2026 predictions.

Reads the snapshot written by `python -m src.pipeline` (data/processed/latest.json)
and renders title odds, round-by-round probabilities, next-round match predictions,
the groups, and model-health notes.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ROUND_COLS = ["Round of 32", "Round of 16", "Quarter-final",
              "Semi-final", "Final", "Champion"]

st.set_page_config(page_title="Mundial Monte", page_icon="🏆", layout="wide")


@st.cache_data
def load_latest():
    p = PROCESSED / "latest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


@st.cache_data
def load_history():
    """Champion probabilities across all saved snapshots (for the trend chart)."""
    rows = []
    for f in sorted(PROCESSED.glob("snapshot_*.json")):
        snap = json.loads(f.read_text())
        date = snap["generated_at"][:10]
        for r in snap["probabilities"]:
            rows.append({"date": date, "team": r["team"], "Champion": r["Champion"]})
    return pd.DataFrame(rows)


snap = load_latest()
if snap is None:
    st.title("🏆 Mundial Monte")
    st.caption("The World Cup, simulated · 2026 edition")
    st.warning("No snapshot found. Run the pipeline first:\n\n"
               "```\npython -m src.pipeline\n```")
    st.stop()

probs = pd.DataFrame(snap["probabilities"])
upcoming = pd.DataFrame(snap["upcoming"])

st.title("🏆 Mundial Monte")
st.caption("The World Cup, simulated · 2026 edition")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Stage", snap["stage"])
c2.metric("Matches played", f"{snap['matches_played']} / {snap['total_matches']}")
c3.metric("Simulations", f"{snap['n_sims']:,}")
c4.metric("Updated", snap["generated_at"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Title odds", "Round-by-round", "Next matches", "Groups", "Model health"])

# ---- Tab 1: title odds ----
with tab1:
    st.subheader("Probability of winning the World Cup")
    top = probs.head(20).copy()
    top["pct"] = (top["Champion"] * 100).round(1)
    fig = px.bar(top.sort_values("Champion"), x="pct", y="team", orientation="h",
                 labels={"pct": "Win probability (%)", "team": ""},
                 text="pct", height=600)
    fig.update_traces(texttemplate="%{text}%", marker_color="#2563eb")
    st.plotly_chart(fig, width="stretch")

    if "champion_delta" in probs.columns and probs["champion_delta"].abs().sum() > 0:
        st.subheader("Biggest movers since last update")
        movers = probs.reindex(probs["champion_delta"].abs().sort_values(ascending=False).index)
        movers = movers.head(8)[["team", "Champion", "champion_delta"]].copy()
        movers["Champion"] = (movers["Champion"] * 100).round(1)
        movers["champion_delta"] = (movers["champion_delta"] * 100).round(2)
        st.dataframe(movers.rename(columns={"Champion": "Win %", "champion_delta": "Δ (pts)"}),
                     hide_index=True, width="stretch")

# ---- Tab 2: round-by-round ----
with tab2:
    st.subheader("Probability of reaching each round")
    n_show = st.slider("Teams to show", 8, 48, 24, step=4)
    show = probs.head(n_show).set_index("team")[ROUND_COLS]
    pct = (show * 100).round(1)
    fig = px.imshow(pct, color_continuous_scale="Blues", aspect="auto",
                    labels={"x": "", "y": "", "color": "%"},
                    text_auto=".1f", height=max(400, 22 * n_show))
    fig.update_xaxes(side="top")
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(fig, width="stretch")

# ---- Tab 3: next matches ----
with tab3:
    st.subheader("Upcoming match predictions")
    if upcoming.empty:
        st.info("No upcoming fixtures are currently determined.")
    else:
        stages = ["All"] + list(dict.fromkeys(upcoming["stage"].tolist()))
        pick = st.selectbox("Filter by stage", stages)
        view = upcoming if pick == "All" else upcoming[upcoming["stage"] == pick]
        disp = view.copy()
        for c in ["p_home", "p_draw", "p_away"]:
            disp[c] = (disp[c] * 100).round(0).astype(int).astype(str) + "%"
        disp = disp[["date", "stage", "home", "away", "p_home", "p_draw", "p_away",
                     "exp_home", "exp_away", "likely_score"]]
        disp.columns = ["Date", "Stage", "Home", "Away", "Home win", "Draw",
                        "Away win", "xG home", "xG away", "Likely score"]
        st.dataframe(disp, hide_index=True, width="stretch", height=600)

# ---- Tab 4: groups ----
with tab4:
    st.subheader("Groups & qualification odds")
    st.caption("Probability each team reaches the Round of 32 (qualifies from its group).")
    groups = sorted(probs["group"].unique())
    cols = st.columns(3)
    for i, g in enumerate(groups):
        with cols[i % 3]:
            gdf = probs[probs["group"] == g].sort_values("Round of 32", ascending=False)
            gdf = gdf[["team", "Round of 32"]].copy()
            gdf["Round of 32"] = (gdf["Round of 32"] * 100).round(0).astype(int).astype(str) + "%"
            st.markdown(f"**Group {g}**")
            st.dataframe(gdf.rename(columns={"Round of 32": "Qualify"}),
                         hide_index=True, width="stretch")

# ---- Tab 5: model health ----
with tab5:
    st.subheader("How the model is built")
    st.markdown(
        "- **Ratings**: rolling Elo over 49k+ international matches since 1872.\n"
        "- **Match model**: a LightGBM classifier + Poisson goal regressors + a "
        "Dixon-Coles scoreline model + an analytic Elo term, blended and "
        "isotonic-calibrated.\n"
        "- **Tournament**: the exact 2026 format (12 groups → top 2 + 8 best thirds "
        "→ Round of 32 → Final) simulated tens of thousands of times.\n"
    )
    bt = PROCESSED / "backtest_results.csv"
    if bt.exists():
        st.subheader("Backtest vs Elo baseline (past World Cups)")
        st.dataframe(pd.read_csv(bt), hide_index=True, width="stretch")
    st.info(
        "Honest caveat: on match-outcome accuracy the ensemble matches the strong "
        "Elo baseline (the known ceiling on ~64-match samples). Pure-strength "
        "simulation also tends to be **over-confident on the top-rated team** "
        "relative to bookmakers — read the favourite's number as 'clear favourite', "
        "not gospel. Relative ordering is the reliable signal."
    )

st.caption("Refresh the numbers any game week with:  python -m src.pipeline")
