# dwpa-outfield

Scripts for pulling outfield play data (2016-2025) from Baseball Savant and win probability from the MLB Stats API.

    uv sync            # or: pip install pandas pyarrow requests tqdm
    cd scripts
    python 01_outfielders.py
    python 02_plays.py
    python 05_tangotable.py    # downloads tangotiger.net/we.html
    python 06_gamestate.py
    python 07_winexp.py
    python 08_add_gamestate.py
    python 04_join.py
    python 10_foul_descriptions.py
    python 09_counterfactual.py
    python 11_calc.py
    python 12_player_rankings.py
    python 13_counterfactual_opportunity.py
    python 14_war.py

Output goes in data/. events.parquet is the main table (one row per play). Downloads are cached in data/raw so you can rerun if something stops. Steps 2 and 6 take about 10 min each.

- 06: pre/post game state (inning, outs, runners, home score diff) for each play -> gamestate.parquet
- 07: win probability before/after each play from the win expectancy table -> winprob.parquet
- 08: adds the game state columns to plays.parquet (re-run it if you re-run 02)
- 04: joins plays and winprob -> events.parquet.
- 10: flags catches made in foul territory, from the MLB play description -> foul.parquet. Run it before 09.
- 09: counterfactual win probability (if the play had gone the other way) and wp_swing = WP if caught - WP if missed, from the fielding team's side on a 0-1 scale -> counterfactual.parquet. Also prints a leave-one-out ranking of which play features matter (forward selection from outs + runners; takes about a minute).
- 11: dWPA per play = (1 - catch_prob) * wp_swing if caught, -catch_prob * wp_swing if missed, in wins vs an average fielder, re-centered so each season sums to 0 -> dwpa.csv. Also fetches video links for the best and worst plays -> dwpa_videos.csv (`python 11_calc.py 10` for 10 of each, 0 to skip)
- 12: player dWPA rankings, all-time and by season, with team(s), 95% confidence intervals on dWPA and on rank, and OAA for comparison -> rankings_all_time.csv, rankings_by_season.csv
- 13: counterfactual opportunity model. One Gaussian mixture per position sorts every ball into types (landing spot, hang time, where the fielder had to go); skill = shrunk catches above expected per type, opportunity = a team-season's win-expectancy swing per type; a player's expected dWPA on any team's chances = skill . opportunity. Writes the ball types, skill and opportunity vectors, context-neutral dWPA per player-season with bootstrap intervals, the case studies, a 2025 free-agent backtest, a team-fit table and late-game replacement values (see the script's docstring for files). The GMM fit is cached in opportunity_memberships.parquet; `python 13_counterfactual_opportunity.py --refit` redoes it. About 2.5 min (1 more with --refit); figures/gmm_fit.png checks the fit.
- 14: bWAR per player-season from Baseball-Reference's public WAR file (plus its fielding runs and defensive WAR), joined to the season rankings -> war.parquet, rankings_by_season_war.csv, with a comparison of dWPA, OAA and DRS. fWAR needs a manual FanGraphs export saved in data/raw/war/fangraphs/ (FanGraphs blocks automated downloads; see the script's docstring).

03_winprob.py (win probability straight from the MLB API) is no longer part of the pipeline; 07 replaces its output.

Win probability columns are from the home team's point of view, in percentage points.
