"""Player dWPA rankings, all-time and by season -> data/rankings_all_time.csv, data/rankings_by_season.csv.

dWPA per play comes from 11 (data/dwpa.csv, wins vs an average fielder, re-centered by
season); a player's dWPA is the sum over his plays. OAA (Statcast outs above average, from
01) is included for comparison: OAA counts every out as 1, dWPA weights it by game situation.

Team(s) come from the games themselves (common.fielding_team), not the Savant leaderboard
(which shows "---" for traded players): the fielding team is the home team in the top of an
inning and the away team in the bottom. One MLB schedule request per season gives each
game's teams (cached in data/raw/schedule). Teams are listed in the order the player first
played for them.

Uncertainty: a player's dWPA is a sum over n plays, so its standard error is the
bootstrap SE of a sum, se = sqrt(n * var(play dWPA)) -- what resampling his plays with
replacement would give, without assuming catch_prob is exact. ci_low/ci_high is the 95%
interval (dwpa +/- 1.96 se). rank_low/rank_high is a 95% interval on his rank: every
player's total is redrawn from Normal(dwpa, se) SIMS times and re-ranked (within each
season for the season table). Overlapping rank intervals = the order between those
players isn't settled by the data.
"""
import numpy as np
import pandas as pd

from common import DATA, fielding_team, games

TOP_N = 10
Z = 1.96      # 95% intervals
SIMS = 2000   # draws for the rank intervals


def teams_in_order(df):
    """'Dodgers, Red Sox' -- each team once, in order of first game."""
    return ", ".join(df.sort_values("date").team.drop_duplicates())


def rank_interval(dwpa, se, rng):
    """95% interval on each player's rank (1 = best) from SIMS normal redraws of every total."""
    draws = dwpa[:, None] + se[:, None] * rng.standard_normal((len(dwpa), SIMS))
    ranks = (-draws).argsort(axis=0).argsort(axis=0) + 1
    return np.percentile(ranks, 2.5, axis=1), np.percentile(ranks, 97.5, axis=1)


def ranked(df, by, seed=0):
    """Sum plays and dWPA per group, with team(s) in order, a 95% CI, ranked by dWPA."""
    keys = by + ["player_id"]
    g = df.groupby(keys)
    out = g.agg(name=("name", "last"), plays=("dwpa", "size"), dwpa=("dwpa", "sum"))
    out["teams"] = g[["date", "team"]].apply(teams_in_order)
    out["se"] = np.sqrt(g.dwpa.var(ddof=1) * out.plays).fillna(0)  # bootstrap SE of a sum; 1 play -> 0
    out["ci_low"], out["ci_high"] = out.dwpa - Z * out.se, out.dwpa + Z * out.se
    out = out.reset_index().sort_values(by + ["dwpa"], ascending=[True] * len(by) + [False])
    out["rank"] = out.groupby(by).cumcount() + 1 if by else range(1, len(out) + 1)

    rng = np.random.default_rng(seed)
    out["rank_low"], out["rank_high"] = np.nan, np.nan
    groups = out.groupby(by[0] if len(by) == 1 else by).groups.items() if by else [(None, out.index)]
    for _, idx in groups:
        lo, hi = rank_interval(out.loc[idx, "dwpa"].to_numpy(), out.loc[idx, "se"].to_numpy(), rng)
        out.loc[idx, "rank_low"], out.loc[idx, "rank_high"] = lo, hi
    out[["rank_low", "rank_high"]] = out[["rank_low", "rank_high"]].round().astype(int)
    return out


if __name__ == "__main__":
    game_df = games()

    plays = pd.read_parquet(DATA / "plays.parquet")[["play_id", "player_id", "name", "season",
                                                     "game_pk", "Top/Bot"]]
    df = plays.merge(pd.read_csv(DATA / "dwpa.csv")[["play_id", "dwpa"]], on="play_id")
    df["team"] = fielding_team(df, game_df)
    df = df.merge(game_df[["game_pk", "date"]], on="game_pk", how="left")
    missing = df.team.isna().sum()

    oaa = pd.read_parquet(DATA / "players.parquet")[["player_id", "season", "oaa"]]

    by_season = ranked(df, ["season"]).merge(oaa, on=["player_id", "season"], how="left")
    ci = ["se", "ci_low", "ci_high", "rank_low", "rank_high"]
    by_season = by_season[["season", "rank", "name", "teams", "plays", "dwpa", *ci, "oaa", "player_id"]]
    by_season.to_csv(DATA / "rankings_by_season.csv", index=False)

    all_time = ranked(df, []).merge(oaa.groupby("player_id").oaa.sum().reset_index(), on="player_id", how="left")
    seasons = df.groupby("player_id").season.agg(lambda s: f"{s.min()}-{s.max()}" if s.nunique() > 1 else str(s.min()))
    all_time["seasons"] = all_time.player_id.map(seasons)
    all_time = all_time[["rank", "name", "teams", "seasons", "plays", "dwpa", *ci, "oaa", "player_id"]]
    all_time.to_csv(DATA / "rankings_all_time.csv", index=False)

    print(f"{len(df)} plays, {df.player_id.nunique()} players ({missing} plays without a team)")
    print(f"-> {DATA / 'rankings_all_time.csv'}\n-> {DATA / 'rankings_by_season.csv'}")
    pos, neg = (all_time.ci_low > 0).sum(), (all_time.ci_high < 0).sum()
    print(f"all-time: {pos} players' 95% CI is above 0, {neg} below 0, {len(all_time) - pos - neg} include 0")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 45)
    show = ["rank", "name", "teams", "seasons", "plays", "dwpa", "ci_low", "ci_high", "rank_low", "rank_high", "oaa"]
    print(f"\nall-time top {TOP_N}:")
    print(all_time.head(TOP_N)[show].round(2).to_string(index=False))
    print(f"\nall-time bottom {TOP_N}:")
    print(all_time.tail(TOP_N)[show].round(2).to_string(index=False))
    season_show = ["rank", "name", "teams", "plays", "dwpa", "ci_low", "ci_high", "rank_low", "rank_high", "oaa"]
    for season, s in by_season.groupby("season"):
        print(f"\n{season} top 3:")
        print(s.head(3)[season_show].round(2).to_string(index=False))
