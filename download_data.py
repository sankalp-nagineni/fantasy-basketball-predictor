"""Download the raw game logs that Modules 1 and 2 read from data/raw/."""
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
OUT = Path("data/raw")


def download(kind):
    """kind is "P" for player games or "T" for team games."""
    frames = []
    for season in SEASONS:
        df = leaguegamelog.LeagueGameLog(
            season=season, player_or_team_abbreviation=kind,
            season_type_all_star="Regular Season",
        ).get_data_frames()[0]
        df["SEASON"] = season
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        frames.append(df)
        time.sleep(1)  # be polite to the API
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, name in (("P", "player_games"), ("T", "team_games")):
        df = download(kind)
        df.to_parquet(OUT / f"{name}_2021_2024.parquet", index=False)
        print(f"{name}: {len(df):,} rows")
