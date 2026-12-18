# Champions League Predictor

This project predicts UEFA Champions League matches (win/draw/loss probabilities) and simulates the whole 2026-27 tournament: league phase, knockout playoffs, round of 16, quarter-finals, semi-finals, and the final. From that it estimates each club's chance of reaching every round and of winning the trophy.

The models are logistic regression, random forest, gradient boosting, XGBoost, and a Poisson goals model. The Poisson model is there because simulating scorelines, aggregates, extra time, and penalties needs goals, not just outcomes. Everything is scored on seasons the models never saw during training, using log loss, Brier score, Ranked Probability Score, accuracy, and calibration.

## Results

`python -m src.train` writes `outputs/results.csv` (log loss, Brier score, RPS, and accuracy for every model and both baselines) and puts charts in `outputs/figures/`. `python -m src.predict` writes the tournament probabilities and the projected bracket to `outputs/`.

## Quick start

```bash
git clone <repo-url>
cd champions-league-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_loader     # download results + schedule (OpenLigaDB) and ratings (ClubElo)
python -m src.train           # train + evaluate on held-out seasons
python -m src.predict         # next matchday, full-tournament simulation, projected bracket
python -m pytest              # tests (offline)
```

No internet? `python -m src.train --demo` and `python -m src.predict --demo` run everything on synthetic data. That's only for checking that the code runs. Don't report results from it.

### First-run checklist (important)

1. **Team names.** Open `data/processed/clubelo_name_matches.csv`. Any club with `method = none` (or a wrong `fuzzy` match) should be fixed in `data/team_aliases.csv` (columns: `team,clubelo`), then re-run. Unmatched clubs just lose their ClubElo feature, and nothing crashes.
2. **Competitions.** OpenLigaDB is community-edited, so it has hobby leagues, other sports, and duplicate copies of seasons in it. The loader keeps one competition per season (the right match count for the format, and real UEFA clubs) and prints which ones it picked. Check that list.
3. **Stages.** `python -m src.data_loader` prints match counts per stage (league, playoff, r16, qf, sf, final). If a stage is missing, or everything shows up as `league`, change `stage_from_group()` in `src/data_loader.py` to match the round names OpenLigaDB uses.
4. **Fixtures.** Predicting upcoming matches and running the simulation both need the remaining schedule from OpenLigaDB. If it can't find one, the script tells you.

## Troubleshooting

- **`CERTIFICATE_VERIFY_FAILED` (Mac):** run `pip install certifi`, then `export SSL_CERT_FILE=$(python -m certifi)` before running anything.
- **`XGBoost ... libomp.dylib could not be loaded` (Mac):** run `brew install libomp`. Until you do, the project runs without XGBoost.
- **ClubElo times out or is down:** add `--no-clubelo` to any command, e.g. `python -m src.train --no-clubelo`.
- **Wrong or duplicate competitions picked:** look at `data/processed/competitions_used.csv`, and override a season with `FORCE_COMPETITIONS` in `src/config.py`.

## Data

- [OpenLigaDB](https://www.openligadb.de) (free, no key): Champions League results and schedule.
- [ClubElo](http://clubelo.com) (free CSV API): a strength rating for every club that's comparable across leagues.

These free sources don't have shots, possession, xG, or bookmaker odds for the Champions League, so the features are built from results, goals, Elo ratings, and context (see the roadmap).

## Features

Everything is computed from information available before kickoff.

- Rolling form over each team's last 5 and 10 Champions League matches: goals for and against, points per game, goal difference, rest days, and number of CL matches played (a rough measure of experience)
- A Champions League-only Elo rating (weighted by goal difference, with home advantage and regression toward the mean each summer)
- ClubElo rating as of the day before the match (covers domestic and European strength)
- Context: whether it's a knockout round, whether it's a second leg, and the final is treated as a neutral venue
- Home-minus-away differences of the above

On leakage: features are computed first and histories and Elo are updated afterwards. `tests/test_features.py` checks that a match's own result never changes its features.

## Validation

I train on every season before 2024-25 and test on 2024-25 onward (the new 36-team format). The first season in the data only builds up the form and Elo features, so it isn't used for training (`WARMUP_SEASONS`). XGBoost's early stopping uses 2023-24 to pick the number of trees, and the final model is refit on all the training seasons. The test seasons are never used for tuning.

The Champions League has far fewer matches than a domestic league (about 190 per season), so the test metrics are noisy. A difference of around 0.01 in log loss between two models doesn't mean much. The fair benchmark to compare against is the ClubElo-only baseline.

## Tournament simulation (`src/tournament.py`)

It runs 20,000 Monte Carlo simulations. Each one plays out the remaining league-phase games (Poisson goals), ranks the 36 teams (points, goal difference, goals scored), and then plays the whole knockout stage:

- The top 8 go straight to the round of 16. Teams 9th to 24th play two-legged playoffs (9/10 vs 23/24, 11/12 vs 21/22, 13/14 vs 19/20, 15/16 vs 17/18). The winners then meet seeds 7/8, 5/6, 3/4, and 1/2.
- The round of 16, quarter-finals, and semi-finals are two legs, and the better league-phase finisher hosts leg 2. It goes to aggregate score, then extra time, then a 50/50 penalty shootout (no away-goals rule).
- The final is a single match at a neutral venue.

The outputs are each team's probability of reaching every round and of winning (`outputs/tournament_probabilities.csv`), plus a readable projected bracket where the favourite advances in every tie (`outputs/projected_bracket.csv`).

### Simplifications

- UEFA's real draw has extra rules (for example, clubs from the same country can't meet early) and is made after each round. Here, pairings are drawn randomly within each seeded pair.
- Team strength is frozen at today's values.
- Goals are independent Poisson draws.
- Expected goals for every leg use the knockout flag but not the second-leg flag, and rest days are fixed at 7.
- The simulation always starts from the league phase, so once the playoffs begin it doesn't lock in the real pairings yet.

## Project structure

```
src/
  config.py        seasons, split dates, format constants
  data_loader.py   OpenLigaDB download + cleaning
  clubelo.py       ClubElo ratings + team-name matching
  team_names.py    name normalisation and aliases
  features.py      leak-free rolling features + Elo
  models.py        logistic regression, random forest, gradient boosting, XGBoost, Poisson goals
  evaluate.py      metrics and plots
  train.py         time-based evaluation
  tournament.py    Monte Carlo tournament + projected bracket
  predict.py       next matches + tournament + figures
  synthetic.py     offline demo data
tests/             leakage, tournament-format, metric, model and data-cleaning tests
```

## Roadmap

- [ ] Domestic-league shots/xG features (football-data.co.uk, FBref)
- [ ] Squad market value (Transfermarkt) and injuries
- [ ] Lock in real playoff/round-of-16 pairings once they're drawn
- [ ] Bootstrap confidence intervals on the metrics
- [ ] Calibration (isotonic) and walk-forward validation
- [ ] Streamlit app with a bracket diagram

## License

MIT
