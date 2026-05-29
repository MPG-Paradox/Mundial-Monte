# Mundial Monte 🏆

*The World Cup, simulated.* Predicts **who will win the 2026 FIFA World Cup**, refreshed every game week. For
every team it gives the probability of reaching each round (Round of 32 → Final →
Champion), and for every upcoming match it gives win/draw/loss odds and the most
likely scoreline.

## How it works

1. **Ratings** — a rolling Elo rating is computed over 49,000+ international
   matches since 1872.
2. **Match model** — an ensemble predicts each match: a LightGBM classifier +
   LightGBM Poisson goal regressors + a Dixon-Coles bivariate-Poisson scoreline
   model + an analytic Elo term, blended and isotonic-calibrated.
3. **Tournament simulation** — the exact 2026 format (12 groups of 4 → top 2 +
   8 best third-placed teams → Round of 32 → Final) is Monte-Carlo simulated
   ~50,000 times. The share of simulations in which a team reaches a round *is*
   its probability for that round.
4. **Weekly loop** — each game week, real results replace simulated ones and only
   the remaining matches are re-simulated, so the numbers shift as reality unfolds.

All data is **free** (no paid API required): historical + live 2026 results from
[martj42/international_results](https://github.com/martj42/international_results),
and the 2026 schedule/bracket from
[openfootball/worldcup.json](https://github.com/openfootball/worldcup.json).

## Setup (one time)

```powershell
# from the project folder
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# train the model (downloads data, ~10s)
.\.venv\Scripts\python -m src.models.train
```

## Run it every game week

```powershell
# 1. refresh data + re-simulate the rest of the tournament
.\.venv\Scripts\python -m src.pipeline --sims 50000

# 2. view the interactive dashboard
.\.venv\Scripts\streamlit run dashboard/app.py
```

`src.pipeline` writes a snapshot to `data/processed/latest.json` (and a dated
copy), so the dashboard always shows the latest numbers and can chart how title
odds move week to week. That's the whole weekly routine — one command, then open
the dashboard.

### Other commands

```powershell
# validate the model against past World Cups (2014/2018/2022)
.\.venv\Scripts\python -m src.models.backtest

# run the test suite
.\.venv\Scripts\python -m pytest -q
```

## Dashboard tabs

- **Title odds** — each team's probability of winning the Cup, plus biggest movers.
- **Round-by-round** — heatmap of every team's probability of reaching each round.
- **Next matches** — upcoming fixtures with win/draw/loss %, expected goals, likely score.
- **Groups** — the 12 groups and each team's qualification probability.
- **Model health** — the backtest table and modelling caveats.

## Project layout

```
config.yaml              all tunable settings (data URLs, Elo, simulation)
src/
  ingest/                fetch_history / fetch_schedule / fetch_live
  features/              elo.py, build_features.py
  models/                ensemble, scoreline (Dixon-Coles), calibrate, train, backtest, metrics
  simulate/              bracket.py, resolve.py, monte_carlo.py
  pipeline.py            the weekly orchestrator
dashboard/app.py         Streamlit UI
tests/                   pytest suite
```

## Honest caveats

- **Outcome accuracy ≈ Elo.** On match-outcome metrics the ensemble matches a
  strong Elo-only baseline — the well-documented ceiling on ~64-match World Cup
  samples. Its added value is the calibrated *scoreline* distribution the simulator
  needs (exact scores drive group goal-difference tiebreakers).
- **Top-team over-confidence.** Pure-strength simulation tends to give the highest-
  rated team a larger title probability than bookmakers do (it has no uncertainty
  about team strength). Read the favourite's number as "clear favourite", and trust
  the *relative ordering* more than the absolute percentage. Tempering this (rating
  shrinkage / strength uncertainty) is the natural next improvement.
- **Group tiebreakers** use points → goal difference → goals scored → drawing of
  lots; head-to-head is not modelled (it rarely changes qualification *probabilities*
  materially across thousands of sims).
- **Group/bracket structure** comes from openfootball; if their file updates, re-run
  the pipeline to pick it up automatically.
- **Bookmaker odds** are wired in as an optional feature (`BALLDONTLIE_API_KEY`),
  but the model trains and runs fully without them.

## License

MIT — see [LICENSE](LICENSE).
