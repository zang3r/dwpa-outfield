"""Counterfactual opportunity model: split each outfielder's dWPA into skill and opportunity,
and replay any player on any team's chances.

Ball types. One Gaussian mixture per position (LF, CF, RF), fit league-wide on where the
ball landed relative to home and to the fielder, and how long it hung:
    land_x, land_y, hang time, dx = land_x - start_x, dy = land_y - start_y
(coordinates are rounded to 10 ft and hang time to 0.1 s, so each gets uniform jitter of
half a step before fitting; wall and back are 0/1 flags a Gaussian can't model, and dx/dy
already say which way and how far the fielder went). K = 4..20 is tried on a 50k sample per
position and the lowest BIC kept. r_ik = ball i's membership in type k (rows sum to 1).

Skill of player j on type k, in catch-probability points (c = caught, p = catch_prob):
    beta_jk = sum_i r_ik (c_i - p_i - ebar_sk) / (n_jk + m),   n_jk = sum_i r_ik
ebar_sk = league average of c - p in season s and type k, so 0 = an average fielder that
season (as in 11). m shrinks small samples toward 0; it is chosen by split-half (beta from
odd game_pks, scored on predicting c - p on even ones).

Opportunity of context c (a team-season at one position) on type k, in wins:
    L_ck = sum_i r_ik dWE_i = N_c * pi_ck * wbar_ck
(dWE = wp_swing from 09: volume x ball mix x average stakes in that type)

The swap: D(j, c) = beta_j . L_c, player j's expected dWPA on context c's chances.
    own      D on the player's own chances (his expected dWPA, catch luck removed)
    neutral  his own number of chances, but league-average ball mix and stakes
    fulltime a full-time regular's league-average chances at his position

Intervals: 200 Poisson-bootstrap redraws of the plays (every play gets a Poisson(1)
weight, which resamples within each player and each team-season at once).

Outputs (data/):
    opportunity_components.csv   ball types per position
    opportunity_memberships.parquet  r_ik per play (cache; --refit to redo the GMMs)
    skill_vectors.parquet        beta per player-season-position and career-position
    team_opportunity.parquet     L per team-season-position, with N, pi, wbar
    context_neutral_dwpa.csv     per player-season: actual, own, neutral, fulltime, intervals
    case_studies.csv             the case-study and front-office tables
figures/gmm_fit.png            BIC by K and real vs simulated landing spots

    python 13_counterfactual_opportunity.py           # uses cached memberships if present
    python 13_counterfactual_opportunity.py --refit   # refit the GMMs (~a few minutes)
"""
import sys
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from common import DATA, ROOT, fielding_team

POS = {7: "LF", 8: "CF", 9: "RF"}
FEATURES = ["land_x", "land_y", "hang", "dx", "dy"]
K_RANGE = range(4, 21)
FIT_SAMPLE = 50_000
M_GRID = [0, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200, 300]
M_FALLBACK = 30
BOOT = 200
REGULAR = 200        # plays per season for the stability test
SEED = 0
REFIT = "--refit" in sys.argv
FIG = ROOT / "figures"
MEMB = DATA / "opportunity_memberships.parquet"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


# ---------------------------------------------------------------- data

def load():
    plays = pd.read_parquet(DATA / "plays.parquet")
    cf = pd.read_parquet(DATA / "counterfactual.parquet")[["play_id", "wp_swing", "foul"]]
    dw = pd.read_csv(DATA / "dwpa.csv")[["play_id", "dwpa"]]
    df = plays.merge(cf, on="play_id").merge(dw, on="play_id")
    df["team"] = fielding_team(df)
    df = df.dropna(subset=["team"]).reset_index(drop=True)
    df["position"] = df.pos.map(POS)
    df["e"] = df.caught - df.catch_prob
    rng = np.random.default_rng(SEED)
    j = lambda n, half: rng.uniform(-half, half, n)  # undo rounding before fitting densities
    df["land_x"] = df.land_x_ft + j(len(df), 5)
    df["land_y"] = df.land_y_ft + j(len(df), 5)
    df["dx"] = df.land_x - (df.start_x_ft + j(len(df), 5))
    df["dy"] = df.land_y - (df.start_y_ft + j(len(df), 5))
    df["hang"] = df.opp_time_s + j(len(df), 0.05)
    df["late_close"] = (df.inning >= 7) & (df.pre_score_diff.abs() <= 1)
    return df


# ---------------------------------------------------------------- ball types

def fit_gmms(df):
    """Fit one GMM per position; return memberships (play_id, position, r_0..r_K-1), BIC table, models."""
    rng = np.random.default_rng(SEED)
    out, bics, models = [], [], {}
    for pos in POS.values():
        d = df[df.position == pos]
        x = d[FEATURES].to_numpy()
        mu, sd = x.mean(0), x.std(0)
        z = (x - mu) / sd
        sample = z[rng.choice(len(z), min(FIT_SAMPLE, len(z)), replace=False)]
        fits = {}
        for k in K_RANGE:
            g = GaussianMixture(k, covariance_type="full", reg_covar=1e-4, n_init=2,
                                max_iter=500, random_state=SEED).fit(sample)
            fits[k] = g
            bics.append({"position": pos, "K": k, "bic": g.bic(sample)})
            print(f"  {pos} K={k:2d} BIC={bics[-1]['bic']:.0f}", flush=True)
        best = min(fits, key=lambda k: fits[k].bic(sample))
        g = fits[best]
        models[pos] = (g, mu, sd)
        r = g.predict_proba(z)
        # order types by average catch probability, most routine first, so labels are stable
        order = np.argsort(-(r * d.catch_prob.to_numpy()[:, None]).sum(0) / r.sum(0))
        r = r[:, order]
        m = pd.DataFrame(r, columns=[f"r{k}" for k in range(best)])
        m.insert(0, "play_id", d.play_id.to_numpy())
        m.insert(1, "position", pos)
        out.append(m)
    return pd.concat(out, ignore_index=True), pd.DataFrame(bics), models


def gmm_figure(df, bics, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), dpi=140)
    rng = np.random.default_rng(SEED)
    for c, pos in enumerate(POS.values()):
        b = bics[bics.position == pos]
        ax = axes[0, c]
        ax.plot(b.K, b.bic / 1e3, color="#1f2328", lw=2, marker="o", ms=4)
        kbest = b.loc[b.bic.idxmin(), "K"]
        ax.axvline(kbest, color="#2a6fdb", lw=1, ls="--")
        ax.set_title(f"{pos}: BIC by K (best K = {kbest})", loc="left", fontsize=11)
        ax.set_xlabel("K"); ax.set_ylabel("BIC (thousands)")
        g, mu, sd = models[pos]
        sim = g.sample(5000)[0] * sd + mu
        real = df[df.position == pos][["land_x", "land_y"]].sample(5000, random_state=SEED).to_numpy()
        ax = axes[1, c]
        ax.scatter(real[:, 0], real[:, 1], s=2, alpha=0.25, color="#9ca3af", label="real")
        ax.scatter(sim[:, 0], sim[:, 1], s=2, alpha=0.25, color="#2a6fdb", label="simulated")
        ax.set_title(f"{pos}: landing spots, real vs simulated", loc="left", fontsize=11)
        ax.set_xlabel("land x (ft)"); ax.set_ylabel("land y (ft)")
        ax.set_xlim(-330, 330); ax.set_ylim(100, 450)
        ax.legend(markerscale=6, frameon=False, fontsize=8, loc="lower left")
    for ax in axes.flat:
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "gmm_fit.png")


def name_type(row, pos):
    depth = "shallow" if row.dy < -25 else "deep" if row.dy > 25 else "at depth"
    toward = "toward the gap" if (pos == "LF" and row.dx > 20) or (pos == "RF" and row.dx < -20) \
        else "toward the line" if (pos == "LF" and row.dx < -20) or (pos == "RF" and row.dx > 20) \
        else "to his left" if row.dx < -20 else "to his right" if row.dx > 20 else "straight"
    hang = "liner" if row.hang < 4 else "fly" if row.hang < 5.5 else "high fly"
    run = "routine" if row.catch_prob > 0.95 else "medium" if row.catch_prob > 0.85 else "hard"
    return f"{run} {hang}, {depth}, {toward}"


# ---------------------------------------------------------------- estimation

class Position:
    """Everything one position's estimates need, as arrays."""

    def __init__(self, d, R):
        self.d = d.reset_index(drop=True)
        self.R = R
        self.K = R.shape[1]
        self.s = d.wp_swing.to_numpy()
        self.e = d.e.to_numpy()
        seasons = d.season.to_numpy()
        self.ps_keys, self.ps = self._codes(d, ["player_id", "season"])
        self.car_keys, self.car = self._codes(d, ["player_id"])
        self.ctx_keys, self.ctx = self._codes(d, ["team", "season"])
        # center c - p by season and type so 0 = average fielder that season
        self.C = np.zeros_like(R)
        self.ebar = {}
        for s in np.unique(seasons):
            m = seasons == s
            eb = (R[m] * self.e[m, None]).sum(0) / R[m].sum(0)
            self.ebar[s] = eb
            self.C[m] = R[m] * (self.e[m, None] - eb)
        self.late = d.late_close.to_numpy()
        self.season = seasons
        self.odd = (d.game_pk.to_numpy() % 2 == 1)

    @staticmethod
    def _codes(d, cols):
        keys = d[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
        codes = d[cols].merge(keys.reset_index(), on=cols, how="left")["index"].to_numpy()
        return keys, codes

    def gsum(self, M, codes, n):
        return np.stack([np.bincount(codes, M[:, k], n) for k in range(self.K)], 1)

    def estimate(self, w, m):
        """beta, opportunity and their parts for play weights w (1 = point estimate)."""
        rw, cw, ls = self.R * w[:, None], self.C * w[:, None], self.R * (w * self.s)[:, None]
        nps, ncar, nctx = len(self.ps_keys), len(self.car_keys), len(self.ctx_keys)
        E = {}
        E["n_ps"] = self.gsum(rw, self.ps, nps)
        E["beta_ps"] = self.gsum(cw, self.ps, nps) / (E["n_ps"] + m)
        E["n_car"] = self.gsum(rw, self.car, ncar)
        E["beta_car"] = self.gsum(cw, self.car, ncar) / (E["n_car"] + m)
        E["L_ctx"] = self.gsum(ls, self.ctx, nctx)
        E["n_ctx"] = self.gsum(rw, self.ctx, nctx)
        E["N_ctx"] = np.bincount(self.ctx, w, nctx)
        E["L_own"] = self.gsum(ls, self.ps, nps)
        E["N_own"] = np.bincount(self.ps, w, nps)
        E["wbar"] = ls.sum(0) / rw.sum(0)                   # league mean stakes per type
        E["pibar"] = rw.sum(0) / w.sum()                    # league ball mix
        E["ellbar"] = ls.sum(0) / w.sum()                   # league opportunity per chance
        full = self.ctx_keys.season.to_numpy() != 2020
        E["Lbar_full"] = E["L_ctx"][full].mean(0)          # a full-time regular's season
        E["L_late"] = self.gsum(ls * self.late[:, None], self.ctx, nctx)[full].mean(0)
        return E


def choose_m(P_all):
    """Split-half: beta from odd game_pks predicts c - p (centered) on even ones."""
    sse = {m: 0.0 for m in M_GRID}
    for P in P_all.values():
        odd = P.odd
        num = P.gsum(P.C * odd[:, None], P.ps, len(P.ps_keys))
        n = P.gsum(P.R * odd[:, None], P.ps, len(P.ps_keys))
        target = P.C[~odd].sum(1)                            # c - p minus its type-season mean
        Rev, codes = P.R[~odd], P.ps[~odd]
        for m in M_GRID:
            beta = np.divide(num, n + m, out=np.zeros_like(num), where=(n + m) > 0)
            pred = (Rev * beta[codes]).sum(1)
            sse[m] += ((target - pred) ** 2).sum()
    base = sum(((P.C[~P.odd].sum(1)) ** 2).sum() for P in P_all.values())
    table = pd.DataFrame({"m": M_GRID, "sse": [sse[m] for m in M_GRID]})
    table["vs_zero_pct"] = 100 * (1 - table.sse / base)
    return table


# ---------------------------------------------------------------- decomposition

def shapley3(f, a, b):
    """Shapley split of f(a) - f(b) over 3 factors; a, b are 3-tuples of arrays."""
    out = np.zeros(3)
    for order in permutations(range(3)):
        cur = list(b)
        for i in order:
            before = f(*cur)
            cur[i] = a[i]
            out[i] += f(*cur) - before
    return out / 6


def decompose(beta_a, parts_a, beta_b, parts_b):
    """D(a, ctx_a) - D(b, ctx_b) split into skill, volume, ball mix, stakes (Shapley / Oaxaca-Blinder).
    parts = (N, pi, wbar): L = N * pi * wbar."""
    L = lambda N, pi, wb: N * pi * wb
    La, Lb = L(*parts_a), L(*parts_b)
    skill = (beta_a - beta_b) @ (La + Lb) / 2
    bbar = (beta_a + beta_b) / 2
    vol, mix, stakes = shapley3(lambda N, pi, wb: bbar @ L(N, pi, wb), parts_a, parts_b)
    total = beta_a @ La - beta_b @ Lb
    return {"total": total, "skill": skill, "volume": vol, "ball_mix": mix, "stakes": stakes}


def ctx_parts(P, E, idx):
    """(N, pi, wbar) of one context row."""
    N = E["N_ctx"][idx]
    n = E["n_ctx"][idx]
    pi = n / N
    wb = np.divide(E["L_ctx"][idx], n, out=E["wbar"].copy(), where=n > 1e-9)
    return (np.array(N), pi, wb)


def own_parts(P, E, idx):
    N = E["N_own"][idx]
    n = E["n_ps"][idx]
    pi = n / N
    wb = np.divide(E["L_own"][idx], n, out=E["wbar"].copy(), where=n > 1e-9)
    return (np.array(N), pi, wb)


# ---------------------------------------------------------------- analysis

def row_of(keys, **kv):
    m = np.ones(len(keys), bool)
    for k, v in kv.items():
        m &= keys[k].to_numpy() == v
    idx = np.flatnonzero(m)
    return int(idx[0]) if len(idx) else None


def gap_parts(P, w):
    """Unshrunk (m = 0) split of each player-season-position's dWPA (centered as beta is):
        actual = skill + ball_mix + stakes + timing
    skill    = catches above expected x the position's average stakes (OAA-style)
    ball_mix = his above-expected catches came in ball types with higher/lower average stakes
    stakes   = within each type, his chances had higher/lower stakes than the league's
    timing   = within his own chances of a type, catches lined up with the bigger moments
               (the "clutch" leftover between D(j, own) and actual dWPA)."""
    nps = len(P.ps_keys)
    Cw, Rw = P.C * w[:, None], P.R * w[:, None]
    Cg = P.gsum(Cw, P.ps, nps)
    n = P.gsum(Rw, P.ps, nps)
    Ls = P.gsum(P.R * (w * P.s)[:, None], P.ps, nps)
    wg = np.divide(Ls, n, out=np.zeros_like(Ls), where=n > 1e-9)
    wbar = (P.R * (w * P.s)[:, None]).sum(0) / Rw.sum(0)
    sbar = (w * P.s).sum() / w.sum()
    actual = np.bincount(P.ps, (Cw * P.s[:, None]).sum(1), nps)
    skill = sbar * Cg.sum(1)
    mix = Cg @ (wbar - sbar)
    stakes = (Cg * (wg - wbar)).sum(1)
    return {"actual_c": actual, "skill": skill, "ball_mix": mix, "stakes": stakes,
            "timing": actual - skill - mix - stakes, "caa": Cg.sum(1)}


def ps_values(P, E, maps, prim, n):
    """own / neutral / fulltime per player-season (summed over positions; fulltime at his main one)."""
    own, neutral, full = np.zeros(n), np.zeros(n), np.zeros(n)
    for pos, p in P.items():
        e = E[pos]
        own += np.bincount(maps[pos], (e["beta_ps"] * e["L_own"]).sum(1), n)
        neutral += np.bincount(maps[pos], e["N_own"] * (e["beta_ps"] @ e["ellbar"]), n)
        ft = e["beta_ps"] @ e["Lbar_full"]
        sel = prim[pos]                       # (global row, row in this position) where it's his main one
        full[sel[0]] = ft[sel[1]]
    return own, neutral, full


def cases(P, E, G, cx):
    """Case-study numbers for one estimate (point or bootstrap) -> {label: value}."""
    out = {}
    L = lambda parts: parts[0] * parts[1] * parts[2]

    # 1. Braves LF <-> Royals LF
    p, e = P["LF"], E["LF"]
    ba, bb = e["beta_ps"][cx["lf_ia"]], e["beta_ps"][cx["lf_ib"]]
    pa, pb = ctx_parts(p, e, cx["lf_ca"]), ctx_parts(p, e, cx["lf_cb"])
    A, B, TA, TB = cx["lf_names"]
    out[f"LF swap | {A} on {TA} chances"] = ba @ L(pa)
    out[f"LF swap | {A} on {TB} chances"] = ba @ L(pb)
    out[f"LF swap | {B} on {TA} chances"] = bb @ L(pa)
    out[f"LF swap | {B} on {TB} chances"] = bb @ L(pb)
    for k, v in decompose(ba, pa, bb, pb).items():
        out[f"LF swap | gap ({A}/{TA} - {B}/{TB}): {k}"] = v

    # 2. Royals CF 2025: Bader on Isbel's chances
    p, e = P["CF"], E["CF"]
    Lown = e["L_own"][cx["isbel_ps"]]
    out["Royals CF 2025 | Isbel 2025 skill on his own 2025 chances"] = e["beta_ps"][cx["isbel_ps"]] @ Lown
    out["Royals CF 2025 | Isbel career skill on Isbel's 2025 chances"] = e["beta_car"][cx["isbel_car"]] @ Lown
    out["Royals CF 2025 | Bader career skill on Isbel's 2025 chances"] = e["beta_car"][cx["bader_car"]] @ Lown
    out["Royals CF 2025 | Bader minus Isbel (career skill, same chances)"] = \
        (e["beta_car"][cx["bader_car"]] - e["beta_car"][cx["isbel_car"]]) @ Lown

    # 3. Kiermaier on every team-season's CF chances
    bk = e["beta_car"][cx["kk_car"]]
    D = e["L_ctx"][cx["cf_full"]] @ bk
    out["Kiermaier everywhere | mean over team-seasons"] = D.mean()
    out["Kiermaier everywhere | sd over team-seasons"] = D.std()
    out[f"Kiermaier everywhere | best: {cx['kk_best_name']}"] = e["L_ctx"][cx["kk_best"]] @ bk
    out[f"Kiermaier everywhere | worst: {cx['kk_worst_name']}"] = e["L_ctx"][cx["kk_worst"]] @ bk
    for k, v in decompose(bk, ctx_parts(p, e, cx["kk_best"]), bk, ctx_parts(p, e, cx["kk_worst"])).items():
        if k != "skill":
            out[f"Kiermaier everywhere | best - worst: {k}"] = v

    # 4. dWPA-OAA outliers, career
    for name, rows in cx["outliers"].items():
        for part in ["actual_c", "skill", "ball_mix", "stakes", "timing"]:
            out[f"outlier | {name}: {part}"] = sum(G[pos][part][idx].sum() for pos, idx in rows.items())
    return out


def mover_preds(P, Epre, mv):
    """Predicted 2025 dWPA per mover (given his 2025 chances): new team's mix, old team's, league's."""
    out = np.zeros((len(mv), 3))
    for r, m in enumerate(mv.itertuples()):
        e = Epre[m.position]
        beta = e["beta_car"][m.car_idx]
        pihat = lambda idx: e["n_ctx"][idx].sum(0) / e["N_ctx"][idx].sum() if len(idx) else e["pibar"]
        out[r] = m.N25 * np.array([beta @ (pihat(m.new_ctx) * e["wbar"]),
                                   beta @ (pihat(m.old_ctx) * e["wbar"]),
                                   beta @ e["ellbar"]])
    return out


def yoy(tab, cols, min_plays):
    a = tab[tab.plays >= min_plays]
    j = a.merge(a.assign(season=a.season - 1), on=["player_id", "season"], suffixes=("", "_next"))
    return pd.Series({c: j[c].corr(j[c + "_next"]) for c in cols}), len(j)


def ci(arr, axis=0):
    return np.percentile(arr, 2.5, axis=axis), np.percentile(arr, 97.5, axis=axis)


def run(df, P, M, comp):
    rng = np.random.default_rng(SEED)
    ones = {pos: np.ones(len(p.d)) for pos, p in P.items()}
    pre = {pos: (p.season <= 2024).astype(float) for pos, p in P.items()}
    E = {pos: p.estimate(ones[pos], M) for pos, p in P.items()}
    Epre = {pos: p.estimate(pre[pos], M) for pos, p in P.items()}
    G = {pos: gap_parts(p, ones[pos]) for pos, p in P.items()}
    names = df.groupby("player_id").name.last()

    # ---- skill and opportunity vectors
    sv, to = [], []
    for pos, p in P.items():
        e = E[pos]
        for scope, keys, beta, n in [("season", p.ps_keys, e["beta_ps"], e["n_ps"]),
                                     ("career", p.car_keys, e["beta_car"], e["n_car"])]:
            k = keys.loc[keys.index.repeat(p.K)].reset_index(drop=True)
            if scope == "career":
                k.insert(1, "season", pd.array([pd.NA] * len(k), dtype="Int64"))
            k = k.assign(scope=scope, position=pos, type=np.tile(np.arange(p.K), len(keys)),
                         n=n.ravel(), beta=beta.ravel())
            sv.append(k)
        k = p.ctx_keys.loc[p.ctx_keys.index.repeat(p.K)].reset_index(drop=True)
        k = k.assign(position=pos, type=np.tile(np.arange(p.K), len(p.ctx_keys)),
                     N=np.repeat(e["N_ctx"], p.K), chances=e["n_ctx"].ravel(), L=e["L_ctx"].ravel())
        k["pi"] = k.chances / k.N
        k["wbar"] = np.where(k.chances > 1e-9, k.L / k.chances.clip(lower=1e-9), np.tile(e["wbar"], len(p.ctx_keys)))
        to.append(k)
    sv = pd.concat(sv, ignore_index=True)
    sv.insert(1, "name", sv.player_id.map(names))
    sv.to_parquet(DATA / "skill_vectors.parquet", index=False)
    pd.concat(to, ignore_index=True).to_parquet(DATA / "team_opportunity.parquet", index=False)

    # ---- player-season table
    keys = pd.concat([p.ps_keys for p in P.values()]).drop_duplicates() \
        .sort_values(["player_id", "season"]).reset_index(drop=True)
    n = len(keys)
    maps = {pos: p.ps_keys.merge(keys.reset_index(), on=["player_id", "season"], how="left")["index"].to_numpy()
            for pos, p in P.items()}
    N_by_pos = np.stack([np.bincount(maps[pos], E[pos]["N_own"], n) for pos in P], 1)
    main_pos = np.array(list(P))[N_by_pos.argmax(1)]
    prim = {pos: (maps[pos][main_pos[maps[pos]] == pos], np.flatnonzero(main_pos[maps[pos]] == pos)) for pos in P}
    own, neutral, full = ps_values(P, E, maps, prim, n)
    tab = keys.copy()
    tab.insert(1, "name", tab.player_id.map(names))
    tab["main_position"] = main_pos
    # like-for-like baselines for the stability test: beta is centered by season, position and
    # ball type, so also center dWPA and c - p by season and position (CFs beat catch_prob on
    # average and corner outfielders fall short, a stable position effect that isn't individual skill)
    sp = df.groupby(["season", "position"])
    df["e_season"] = df.e - df.groupby("season").e.transform("mean")
    df["dwpa_pos"] = df.dwpa - sp.dwpa.transform("mean")
    agg = df.groupby(["player_id", "season"]).agg(plays=("dwpa", "size"), dwpa=("dwpa", "sum"),
                                                  dwpa_pos=("dwpa_pos", "sum"), caa_season=("e_season", "sum"))
    tab = tab.merge(agg.reset_index(), on=["player_id", "season"], how="left")
    for part in ["actual_c", "skill", "ball_mix", "stakes", "timing", "caa"]:
        tab[part] = sum(np.bincount(maps[pos], G[pos][part], n) for pos in P)
    tab["own"], tab["neutral"], tab["fulltime"] = own, neutral, full
    oaa = pd.read_parquet(DATA / "players.parquet").groupby(["player_id", "season"]).oaa.sum()
    tab = tab.merge(oaa.reset_index(), on=["player_id", "season"], how="left")

    # ---- case-study setup (indices fixed from the point estimate)
    cx = {}
    pid = lambda nm: df.loc[df.name == nm, "player_id"].iloc[0]
    lf = P["LF"]
    lfp = lf.d.groupby(["season", "team", "player_id"]).size().rename("n").reset_index()
    reg = lfp.sort_values("n").groupby(["season", "team"]).tail(1)
    both = reg[reg.team.isin(["Braves", "Royals"]) & (reg.season != 2020)].pivot(index="season", columns="team", values="n")
    s = int(both.min(1).idxmax())
    a_id = reg[(reg.season == s) & (reg.team == "Braves")].player_id.iloc[0]
    b_id = reg[(reg.season == s) & (reg.team == "Royals")].player_id.iloc[0]
    cx.update(lf_ia=row_of(lf.ps_keys, player_id=a_id, season=s), lf_ib=row_of(lf.ps_keys, player_id=b_id, season=s),
              lf_ca=row_of(lf.ctx_keys, team="Braves", season=s), lf_cb=row_of(lf.ctx_keys, team="Royals", season=s),
              lf_names=(names[a_id], names[b_id], f"Braves {s}", f"Royals {s}"))
    cf = P["CF"]
    cx.update(isbel_ps=row_of(cf.ps_keys, player_id=pid("Kyle Isbel"), season=2025),
              isbel_car=row_of(cf.car_keys, player_id=pid("Kyle Isbel")),
              bader_car=row_of(cf.car_keys, player_id=pid("Harrison Bader")),
              kk_car=row_of(cf.car_keys, player_id=pid("Kevin Kiermaier")))
    cf_full = np.flatnonzero(cf.ctx_keys.season.to_numpy() != 2020)
    Dk = E["CF"]["L_ctx"][cf_full] @ E["CF"]["beta_car"][cx["kk_car"]]
    best, worst = cf_full[Dk.argmax()], cf_full[Dk.argmin()]
    lbl = lambda i: f"{cf.ctx_keys.team[i]} {cf.ctx_keys.season[i]}"
    cx.update(cf_full=cf_full, kk_best=best, kk_worst=worst, kk_best_name=lbl(best), kk_worst_name=lbl(worst))
    cx["outliers"] = {nm: {pos: np.flatnonzero(p.ps_keys.player_id.to_numpy() == pid(nm)) for pos, p in P.items()}
                      for nm in ["Julio Rodríguez", "Ender Inciarte", "Victor Robles"]}
    kk_all = pd.DataFrame({"context": [lbl(i) for i in cf_full], "D": Dk}).sort_values("D", ascending=False)

    # ---- movers into 2025
    pt = df.groupby(["player_id", "season", "team"]).size().rename("n").reset_index()
    main_team = pt.sort_values("n").groupby(["player_id", "season"]).tail(1).set_index(["player_id", "season"]).team
    rows = []
    for pid_ in set(df[df.season == 2024].player_id) & set(df[df.season == 2025].player_id):
        old, new = main_team[(pid_, 2024)], main_team[(pid_, 2025)]
        if old == new:
            continue
        d25 = df[(df.player_id == pid_) & (df.season == 2025) & (df.team == new)]
        pos = d25.position.mode().iloc[0]
        d25 = d25[d25.position == pos]
        pre_n = ((df.player_id == pid_) & (df.season <= 2024) & (df.position == pos)).sum()
        if len(d25) < 50 or pre_n < 100:
            continue
        p = P[pos]
        ck = p.ctx_keys
        win = ck.season.between(2022, 2024).to_numpy()
        d24 = df[(df.player_id == pid_) & (df.season == 2024)]
        rows.append({"player_id": pid_, "name": names[pid_], "position": pos, "old_team": old, "new_team": new,
                     "pre_plays": pre_n, "N25": len(d25), "actual_2025": d25.dwpa.sum(),
                     "last_year": len(d25) * d24.dwpa.sum() / len(d24),
                     "car_idx": row_of(p.car_keys, player_id=pid_),
                     "new_ctx": np.flatnonzero(win & (ck.team.to_numpy() == new)),
                     "old_ctx": np.flatnonzero(win & (ck.team.to_numpy() == old))})
    mv = pd.DataFrame(rows).sort_values("name").reset_index(drop=True)

    # ---- bootstrap
    print(f"\nbootstrap ({BOOT} redraws) ...", flush=True)
    b_ps, b_cases, b_mv = [], [], []
    for b in range(BOOT):
        w = {pos: rng.poisson(1.0, len(p.d)).astype(float) for pos, p in P.items()}
        Eb = {pos: p.estimate(w[pos], M) for pos, p in P.items()}
        Epb = {pos: p.estimate(w[pos] * pre[pos], M) for pos, p in P.items()}
        Gb = {pos: gap_parts(p, w[pos]) for pos, p in P.items()}
        b_ps.append(np.stack(ps_values(P, Eb, maps, prim, n)))
        b_cases.append(cases(P, Eb, Gb, cx))
        b_mv.append(mover_preds(P, Epb, mv))
    b_ps = np.stack(b_ps)                              # BOOT x 3 x n
    for j, c in enumerate(["own", "neutral", "fulltime"]):
        tab[f"{c}_low"], tab[f"{c}_high"] = ci(b_ps[:, j, :])
    tab.to_csv(DATA / "context_neutral_dwpa.csv", index=False)

    point = cases(P, E, G, cx)
    bc = pd.DataFrame(b_cases)
    cs = pd.DataFrame({"case": [k.split(" | ")[0] for k in point], "quantity": [k.split(" | ")[1] for k in point],
                       "value": list(point.values())})
    cs["low"], cs["high"] = ci(bc[list(point)].to_numpy())

    preds = mover_preds(P, Epre, mv)
    mlo, mhi = ci(np.stack(b_mv))
    mv["pred_new_team"], mv["pred_old_team"], mv["pred_league_mix"] = preds.T
    mv["pred_low"], mv["pred_high"] = mlo[:, 0], mhi[:, 0]

    report(df, P, E, Epre, M, tab, cs, mv, kk_all, cx)


def report(df, P, E, Epre, M, tab, cs, mv, kk_all, cx):
    names = df.groupby("player_id").name.last()
    print("\n==== checks ====")
    t = tab
    r_own = t.own.corr(t.dwpa)
    print(f"own-context consistency: corr(D(j, own), actual dWPA) = {r_own:.3f} over {len(t)} player-seasons "
          f"(slope {np.polyfit(t.dwpa, t.own, 1)[0]:.2f}, shrinkage pulls toward 0)")
    print(f"  centered actual vs dwpa.csv: corr {t.actual_c.corr(t.dwpa):.4f}, mean diff {(t.actual_c - t.dwpa).mean():+.4f}")
    print(f"  timing leftover (actual - unshrunk own): mean {t.timing.mean():+.4f}, sd {t.timing.std():.3f} wins per player-season")

    cols = ["dwpa", "oaa", "caa_season", "dwpa_pos", "caa", "skill", "own", "neutral", "fulltime", "ball_mix", "stakes", "timing"]
    r, npairs = yoy(t, cols, REGULAR)
    print(f"\nSTABILITY: year-to-year r, players with {REGULAR}+ plays in both seasons ({npairs} pairs)")
    print(r.round(3).to_string())
    print("  dwpa, oaa, caa_season are centered by season only; dwpa_pos and everything below it also by")
    print("  position, which removes a stable position effect (avg c - p by position: " +
          ", ".join(f"{pos} {P[pos].e.mean():+.4f}" for pos in P) + ")")

    car = t.groupby("player_id").agg(name=("name", "last"), plays=("plays", "sum"), dwpa=("dwpa", "sum"),
                                     oaa=("oaa", "sum"), neutral=("neutral", "sum"), own=("own", "sum"))
    big = car[car.plays >= 500]
    print(f"\nskill ranking: Spearman(career neutral, career OAA) = {big.neutral.corr(big.oaa, method='spearman'):.3f} "
          f"({len(big)} players, 500+ plays); Spearman(career dWPA, OAA) = {big.dwpa.corr(big.oaa, method='spearman'):.3f}")
    print(big.sort_values("neutral", ascending=False).head(10)[["name", "plays", "neutral", "dwpa", "oaa"]].round(2).to_string(index=False))

    # swap size: every regular on every other team-season's full chances, same season and position
    deltas = []
    for pos, p in P.items():
        e = E[pos]
        team_of = p.d.groupby(p.ps).team.agg(lambda s: s.value_counts().index[0])
        regs = np.flatnonzero(e["N_own"] >= REGULAR)
        for i in regs:
            s = p.ps_keys.season[i]
            if s == 2020:
                continue
            same = np.flatnonzero(p.ctx_keys.season.to_numpy() == s)
            ownc = row_of(p.ctx_keys, team=team_of[i], season=s)
            D = e["L_ctx"][same] @ e["beta_ps"][i]
            deltas.append(np.delete(D - D[same == ownc][0], np.flatnonzero(same == ownc)))
    dl = np.concatenate(deltas)
    print(f"\nswap size: D(j, other team) - D(j, own team), {len(dl)} swaps: "
          f"median |d| {np.median(np.abs(dl)):.3f}, 90th pct |d| {np.percentile(np.abs(dl), 90):.3f}, "
          f"{100 * (np.abs(dl) <= 0.5).mean():.1f}% within +/-0.5 wins, max |d| {np.abs(dl).max():.2f}")

    # ---- case studies
    print("\n==== case studies (wins; 95% bootstrap intervals) ====")
    for case, g in cs.groupby("case", sort=False):
        print(f"\n{case}")
        for x in g.itertuples():
            print(f"  {x.quantity:62s} {x.value:+.3f}  [{x.low:+.3f}, {x.high:+.3f}]")
    print("\nKiermaier's career CF skill: top and bottom 5 team-season contexts")
    print(pd.concat([kk_all.head(5), kk_all.tail(5)]).round(3).to_string(index=False))

    # career gap table
    car_g = tab.groupby("player_id").agg(name=("name", "last"), plays=("plays", "sum"),
                                         **{c: (c, "sum") for c in ["actual_c", "skill", "ball_mix", "stakes", "timing"]})
    car_g["gap"] = car_g.actual_c - car_g.skill
    car_g = car_g[car_g.plays >= 500].sort_values("gap")
    print("\ncareer dWPA beyond OAA-at-average-stakes (gap = ball_mix + stakes + timing), 500+ plays:")
    print(pd.concat([car_g.tail(5)[::-1], car_g.head(5)]).round(2).to_string(index=False))
    sh = (car_g[["ball_mix", "stakes", "timing"]] ** 2).sum() / (car_g.gap ** 2).sum()
    print("share of gap variance (sum of squares):", sh.round(2).to_dict())

    # ---- front office
    print("\n==== front office ====")
    to = pd.read_parquet(DATA / "team_opportunity.parquet")
    vol = to.groupby(["team", "season", "position"]).N.first().reset_index()
    vol = vol[vol.season != 2020]
    v2 = vol.merge(vol.assign(season=vol.season - 1), on=["team", "season", "position"], suffixes=("", "_next"))
    mix = to[to.season != 2020].copy()
    mix["dev"] = mix.pi - mix.groupby(["season", "position", "type"]).pi.transform("mean")
    m2 = mix.merge(mix.assign(season=mix.season - 1), on=["team", "season", "position", "type"], suffixes=("", "_next"))
    # one number per team-season: how much its mix raises or lowers an elite fielder's value
    print(f"team volume N, year-to-year r = {v2.N.corr(v2.N_next):.3f} ({len(v2)} pairs); "
          f"ball-mix deviation, pooled over types r = {m2.dev.corr(m2.dev_next):.3f}")

    mv["err_model"] = mv.pred_new_team - mv.actual_2025
    metrics = pd.DataFrame({c: {"rmse": np.sqrt(((mv[c] - mv.actual_2025) ** 2).mean()),
                                "corr": mv[c].corr(mv.actual_2025) if mv[c].std() > 0 else np.nan}
                            for c in ["pred_new_team", "pred_old_team", "pred_league_mix", "last_year"]}).T
    metrics.loc["league_average (0)"] = [np.sqrt((mv.actual_2025 ** 2).mean()), np.nan]
    print(f"\n2025 mover backtest: {len(mv)} outfielders whose main team changed, 50+ chances on the new team")
    print(metrics.round(3).to_string())
    show = ["name", "position", "old_team", "new_team", "N25", "actual_2025", "pred_new_team", "pred_low", "pred_high",
            "pred_old_team", "last_year"]
    print(mv[show].round(2).to_string(index=False))

    # team-fit: each mover against every team's 2024 incumbent at his position
    fits = []
    for m in mv.itertuples():
        p, e = P[m.position], Epre[m.position]
        d24 = p.d[p.d.season == 2024]
        inc = d24.groupby(["team", "player_id"]).size().rename("n").reset_index().sort_values("n").groupby("team").tail(1)
        for x in inc.itertuples():
            idx = np.flatnonzero(p.ctx_keys.season.between(2022, 2024).to_numpy() & (p.ctx_keys.team.to_numpy() == x.team))
            Lhat = e["N_ctx"][idx].mean() * (e["n_ctx"][idx].sum(0) / e["N_ctx"][idx].sum()) * e["wbar"]
            bi = e["beta_car"][row_of(p.car_keys, player_id=x.player_id)]
            fits.append({"mover": m.name, "position": m.position, "team": x.team,
                         "incumbent": df.loc[df.player_id == x.player_id, "name"].iloc[0],
                         "upgrade": (e["beta_car"][m.car_idx] - bi) @ Lhat,
                         "mover_value": e["beta_car"][m.car_idx] @ Lhat, "signed_with": x.team == m.new_team})
    fit = pd.DataFrame(fits)
    fit["rank"] = fit.groupby("mover").upgrade.rank(ascending=False).astype(int)
    fit.to_csv(DATA / "team_fit.csv", index=False)
    best = fit.sort_values("upgrade", ascending=False).groupby("mover").head(1).set_index("mover")
    act = fit[fit.signed_with].set_index("mover")
    tf = pd.DataFrame({"position": best.position, "best_team": best.team, "best_upgrade": best.upgrade,
                       "over": best.incumbent, "actual_team": act.team, "actual_upgrade": act.upgrade,
                       "actual_rank": act["rank"]}).sort_values("best_upgrade", ascending=False)
    print("\nteam fit (upgrade over each team's 2024 incumbent on its 2022-24 chances, league-average stakes):")
    print(tf.round(2).to_string())
    mv.drop(columns=["car_idx", "new_ctx", "old_ctx"]).to_csv(DATA / "mover_backtest.csv", index=False)

    # late-game defensive replacement
    lg = []
    for pos, p in P.items():
        e = E[pos]
        late_n = p.late[p.season != 2020].sum() / (p.ctx_keys.season != 2020).sum()
        cnt = p.d[p.d.season != 2020].groupby(["team", "season", "player_id"]).size().rename("n").reset_index()
        for (team, s), g in cnt.groupby(["team", "season"]):
            g = g.sort_values("n", ascending=False)
            st = g.iloc[0]
            bs = e["beta_car"][row_of(p.car_keys, player_id=st.player_id)]
            for sub in g.iloc[1:][g.iloc[1:].n >= 30].itertuples():
                bsub = e["beta_car"][row_of(p.car_keys, player_id=sub.player_id)]
                lg.append({"position": pos, "team": team, "season": s, "starter": names[st.player_id],
                           "sub": names[sub.player_id], "sub_plays": sub.n,
                           "value_per_season": (bsub - bs) @ e["L_late"],
                           "per_100_late_close_chances": 100 * (bsub - bs) @ e["L_late"] / late_n,
                           "late_close_chances_per_season": late_n})
    lg = pd.DataFrame(lg).sort_values("value_per_season", ascending=False)
    lg.to_csv(DATA / "late_game_replacements.csv", index=False)
    print("\nlate-game defensive replacement (7th inning+, within 1 run; career skill, league-average late chances):")
    print(lg.head(5).round(3).to_string(index=False))

    out = pd.concat([cs, mv.assign(case="2025 mover backtest", quantity=mv.name, value=mv.pred_new_team,
                                   low=mv.pred_low, high=mv.pred_high)[["case", "quantity", "value", "low", "high"]]])
    out.to_csv(DATA / "case_studies.csv", index=False)
    print(f"\n-> data/: opportunity_components.csv, skill_vectors.parquet, team_opportunity.parquet, "
          f"context_neutral_dwpa.csv, case_studies.csv, mover_backtest.csv, team_fit.csv, late_game_replacements.csv")


# ---------------------------------------------------------------- main

def build(df):
    if REFIT or not MEMB.exists():
        print("fitting GMMs ...")
        memb, bics, models = fit_gmms(df)
        memb.to_parquet(MEMB, index=False)
        bics.to_csv(DATA / "opportunity_bic.csv", index=False)
        gmm_figure(df, bics, models)
    memb = pd.read_parquet(MEMB)
    P = {}
    for pos in POS.values():
        mm = memb[memb.position == pos].dropna(axis=1, how="all").drop(columns="position")
        d = df[df.position == pos].merge(mm, on="play_id")
        P[pos] = Position(d, d[[c for c in mm.columns if c.startswith("r")]].to_numpy())
    return P


def components(P):
    rows = []
    for pos, p in P.items():
        d, R = p.d, p.R
        for k in range(p.K):
            w = R[:, k]
            avg = lambda col: np.average(d[col], weights=w)
            row = {"position": pos, "type": k, "share": w.mean(), "chances_per_team_season": w.sum() / len(p.ctx_keys),
                   **{f: avg(f) for f in FEATURES}, "catch_prob": avg("catch_prob"), "caught": avg("caught"),
                   "wall": avg("wall"), "back": avg("back"), "avg_dWE": avg("wp_swing")}
            rows.append(row)
    t = pd.DataFrame(rows)
    t["name"] = [name_type(r, r.position) for r in t.itertuples()]
    return t


if __name__ == "__main__":
    df = load()
    P = build(df)
    print(f"{len(df)} plays; K per position: " + ", ".join(f"{pos} {p.K}" for pos, p in P.items()))
    bic = pd.read_csv(DATA / "opportunity_bic.csv")
    print(bic.pivot(index="K", columns="position", values="bic").round(0).to_string())

    comp = components(P)
    comp.to_csv(DATA / "opportunity_components.csv", index=False)
    print("\nball types:")
    print(comp[["position", "type", "name", "share", "land_x", "land_y", "hang", "dx", "dy", "catch_prob", "avg_dWE"]].round(3).to_string(index=False))

    mt = choose_m(P)
    M = int(mt.loc[mt.sse.idxmin(), "m"])
    if M in (M_GRID[0], M_GRID[-1]):
        print(f"split-half picked the edge of the grid (m = {M}); falling back to m = {M_FALLBACK}")
        M = M_FALLBACK
    print("\nshrinkage by split-half (SSE on even games; % better than predicting 0):")
    print(mt.round(4).to_string(index=False))
    print(f"-> m = {M}")

    run(df, P, M, comp)
