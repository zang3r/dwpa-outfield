"""Paths, seasons, and a download helper with retries."""
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SEASONS = range(2016, 2026)  # savant range data starts in 2016

session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0"


def get(url, params=None, tries=5):
    """GET with retries (backs off 1s, 2s, 4s, ...)."""
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {url} {params}")


SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


def schedule(season):
    """game_pk, date, home and away team name for every game in a season (cached in data/raw/schedule)."""
    import json
    path = RAW / "schedule" / f"{season}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        params = {"sportId": 1, "season": season, "gameType": "R,F,D,L,W", "hydrate": "team"}
        path.write_text(get(SCHEDULE_URL, params).text)
    return [{"game_pk": g["gamePk"], "date": g["officialDate"],
             "home": g["teams"]["home"]["team"]["teamName"],
             "away": g["teams"]["away"]["team"]["teamName"]}
            for day in json.loads(path.read_text())["dates"] for g in day["games"]]


def games():
    """One row per game, every season: game_pk, date, home, away."""
    import pandas as pd
    return pd.DataFrame([g for s in SEASONS for g in schedule(s)]).drop_duplicates("game_pk")


def fielding_team(plays, games_df=None):
    """Fielding team per play (needs game_pk and Top/Bot): the home team fields in the top half.
    Uses the game's schedule entry, not the Savant leaderboard (which shows '---' for traded players)."""
    g = (games() if games_df is None else games_df).set_index("game_pk")
    home, away = plays.game_pk.map(g.home), plays.game_pk.map(g.away)
    return home.where(plays["Top/Bot"] == "Top", away)
