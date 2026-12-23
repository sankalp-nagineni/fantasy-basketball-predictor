# Fantasy Basketball Predictor

**Can a machine learning model beat the 10-game average that most fantasy managers use? Yes, but only by 1%.**

![Model average compared with actual average for ten top players](assets/predicted_vs_actual.png)

I play in a Yahoo head-to-head points league, and I wanted to know if a trained model could do better than the rolling average everyone checks. This project takes four seasons of NBA game logs, builds features from them, and tests a LightGBM model on a season it never saw.

## Results

Trained on 2021–22 through 2023–24, tested on 25,332 player-games from 2024–25:

| Method | Average error (fantasy points per game) |
|---|---|
| 10-game rolling average | 10.19 |
| LightGBM | **10.09** |

The model's R² is 0.426. On the first 2,661 player-games of 2026–27, its average error was 10.54. I haven't calculated the baseline for that period yet, so I can't say whether the model still wins there.

The small gap is the main thing I learned here. Most of what a box score can tell you about a player's next game is already in their recent average.

## How it works

| Notebook | What it does |
|---|---|
| `module_1_data_audit` | Checks 104,641 rows and 925 players for duplicates, gaps and odd values |
| `module_2_feature_engineering` | Builds nine features, including recent form, minutes, rest and opponent defense |
| `module_3_modeling` | Trains LightGBM and compares it with the baseline |
| `module_4_projections` | Averages predictions by player |
| `module_5_predict_current_season` | Retrains on five seasons and ranks players by current form |

## Decisions I'd defend

- **Split by date, never randomly.** A random split would let the model learn from future games.
- **Only use the past.** Every rolling feature skips the current game before averaging.
- **Check by hand.** I compared one player's first games with the values I expected and found averages leaking from one player into the next. Moving the whole calculation inside a single `transform` fixed it.
- **Always compare with something simple.** An error of 10.09 means nothing until you know the easy method gets 10.19.

## What this doesn't show

- **It isn't a draft forecast.** Module 4 reports rank correlations of 0.994 for the baseline and 0.990 for LightGBM. Those predictions update during the season using games from that same season, so high numbers are expected. A real draft test would only use data from before opening night.
- **One full test season.** I need more before trusting a 1% difference.
- **Stars are underrated.** The model had Jokić at 58.3 points per game. He averaged 69.7.
- **Box scores only.** It knows nothing about injuries or starting lineups.
- **No tuning.** I used one reasonable set of model settings.

## Run it

```bash
git clone https://github.com/sankalp-nagineni/fantasy-basketball-predictor.git
cd fantasy-basketball-predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
jupyter lab
```

Run the notebooks in order, 1 through 5. The data comes from `nba_api` and isn't stored in this repository.

## Next

1. A preseason forecast that only uses earlier seasons
2. Several test seasons instead of one
3. Removing features one at a time to see which ones matter

I wrote most of this project myself, with AI tools helping on some of the code and debugging.
