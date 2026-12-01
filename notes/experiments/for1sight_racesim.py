"""
For1Sight race simulator (V3) - lap-by-lap Monte-Carlo race simulation driven by real race pace.

Pieces
  1. race_pace_table()     : each driver's clean-lap race pace in every past race, as % off the field median.
  2. pre_race_pace()       : a driver's expected pace for an upcoming race, from EARLIER races only
                             = team's recent car pace + driver's recent gap to his team-mate.
  3. simulate()            : lap-by-lap race from a given grid with lap-time noise, a first-lap shuffle,
                             circuit-specific overtaking difficulty and per-lap retirement risk.
  4. calibrate_overtaking(): per circuit, finds the overtaking difficulty that reproduces the real amount
                             of grid-to-finish position change seen in past races there.

Simplifications (documented as limitations): no pit-stop strategy, no safety cars, no weather,
no blue-flag/lapping effects, independent driver errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GREEN = "1"                    # track status code for clean green-flag laps
SLOW_LAP_CUTOFF = 1.07         # laps slower than 107% of the race median are discarded
MIN_LAPS = 5                   # minimum clean laps for a driver-race pace value
THETA_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0]   # candidate overtaking thresholds (seconds)

DEFAULTS = {
    "sigma_lap_pct": 0.35,     # lap-to-lap noise, % of lap time
    "sigma_day_pct": 0.35,     # whole-race form of a driver on the day, % of lap time
    "start_slot_s": 0.20,      # time lost per grid slot on lap 1 (seconds)
    "sigma_start_s": 0.60,     # first-lap randomness (seconds)
    "follow_gap_s": 0.20,      # gap kept when stuck behind another car (seconds)
    "dnf_prior_rate": 0.10,    # league-wide retirement rate used to shrink driver DNF rates
    "dnf_prior_weight": 5.0,   # equivalent races of prior
    "team_halflife": 3.0,      # races
    "delta_halflife": 5.0,     # races
    "delta_shrink": 2.0,       # equivalent races pulling driver-vs-team-mate gap towards 0
    "form_weight": 0.5,        # share of pace taken from recent race form; the rest is implied by the grid slot
    "grid_pace_intercept": 0.0,  # pace (%) implied by pole position  (fitted from history)
    "grid_pace_slope": 0.1,      # extra pace (%) per grid slot      (fitted from history)
}


def fit_grid_pace(pace: pd.DataFrame, results: pd.DataFrame, before_seq: int) -> tuple[float, float]:
    """Least-squares line: race pace (%) ~ starting grid slot, from races before `before_seq`."""
    m = pace.merge(results[["year", "round", "driver_code", "starting_grid"]], on=["year", "round", "driver_code"])
    m = m[(m["race_seq"] < before_seq) & m["pace_pct"].notna()]
    slope, intercept = np.polyfit(m["starting_grid"].astype(float), m["pace_pct"].astype(float), 1)
    return float(intercept), float(slope)


def blended_pace(form_pace: np.ndarray, params: dict = DEFAULTS) -> np.ndarray:
    """Drivers in grid order. Mix recent-form pace with the pace a car in that grid slot usually has."""
    grid_pace = params["grid_pace_intercept"] + params["grid_pace_slope"] * np.arange(len(form_pace))
    w = params["form_weight"]
    return w * np.asarray(form_pace, float) + (1 - w) * grid_pace


# ----------------------------------------------------------------------------- 1. pace table
def race_pace_table(laps: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """One row per driver per race: median clean-lap pace as % off the race's field median."""
    r = laps[(laps["session_type"] == "Race") & (laps["status"].astype(str) == GREEN)].copy()
    r = r[pd.to_numeric(r["lap"], errors="coerce") > 1]
    r["time"] = pd.to_numeric(r["time"], errors="coerce")
    r = r.dropna(subset=["time"])
    ref = r.groupby(["year", "event_name"])["time"].transform("median")
    r = r[r["time"] <= ref * SLOW_LAP_CUTOFF]
    ref = r.groupby(["year", "event_name"])["time"].transform("median")
    r["rel"] = r["time"] / ref - 1.0
    per = (r.groupby(["year", "event_name", "driver_code"])
             .agg(pace_pct=("rel", lambda s: 100 * s.median()), clean_laps=("rel", "size"))
             .reset_index())
    per = per[per["clean_laps"] >= MIN_LAPS]
    circuit = (r.groupby(["year", "event_name"]).agg(ref_lap_s=("time", "median")).reset_index())
    keys = results[["year", "round", "event_name", "event_norm", "driver_code", "constructor"]].drop_duplicates()
    out = keys.merge(per, on=["year", "event_name", "driver_code"], how="left").merge(circuit, on=["year", "event_name"], how="left")
    out["race_seq"] = out["year"] * 100 + out["round"]
    team_mean = out.groupby(["race_seq", "constructor"])["pace_pct"].transform("mean")
    out["team_pace_pct"] = team_mean
    out["delta_pct"] = out["pace_pct"] - team_mean
    return out.sort_values(["race_seq", "driver_code"]).reset_index(drop=True)


def _ewm_last(values: np.ndarray, halflife: float) -> tuple[float, float]:
    """Exponentially weighted mean of a history (oldest -> newest) and the sum of weights."""
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return np.nan, 0.0
    w = 0.5 ** (np.arange(len(v))[::-1] / halflife)
    return float((w * v).sum() / w.sum()), float(w.sum())


# ----------------------------------------------------------------------------- 2. pre-race pace
def pre_race_inputs(pace: pd.DataFrame, results: pd.DataFrame, race_seq: int, drivers: list, constructor_of: dict,
                    params: dict = DEFAULTS) -> pd.DataFrame:
    """Expected pace (%) and retirement probability for each driver, using only races before race_seq."""
    past = pace[pace["race_seq"] < race_seq]
    team_hist = past.drop_duplicates(["race_seq", "constructor"]).sort_values("race_seq")
    res_past = results[(results["year"] * 100 + results["round"]) < race_seq].sort_values(["year", "round"])
    field_slow = np.nanpercentile(past.groupby("constructor")["team_pace_pct"].last().to_numpy(), 85) if len(past) else 1.0
    rows = []
    for code in drivers:
        team = constructor_of[code]
        t_vals = team_hist.loc[team_hist["constructor"] == team, "team_pace_pct"].to_numpy()[-8:]
        team_pace, _ = _ewm_last(t_vals, params["team_halflife"])
        if np.isnan(team_pace):
            team_pace = field_slow                       # brand-new team: assume a back-of-field car
        d_vals = past.loc[past["driver_code"] == code, "delta_pct"].to_numpy()[-10:]
        delta, wsum = _ewm_last(d_vals, params["delta_halflife"])
        delta = 0.0 if np.isnan(delta) else delta * wsum / (wsum + params["delta_shrink"])
        st = res_past.loc[res_past["driver_code"] == code, "race_status"].tail(10)
        dnf = st.isin(["Retired", "Did not start", "Disqualified"]).sum()
        p_dnf = (dnf + params["dnf_prior_rate"] * params["dnf_prior_weight"]) / (len(st) + params["dnf_prior_weight"])
        rows.append({"driver_code": code, "constructor": team, "team_pace_pct": team_pace, "delta_pct": delta,
                     "pace_pct": team_pace + delta, "p_dnf": float(p_dnf), "races_in_history": int(len(st))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3. simulator
def simulate(pace_pct: np.ndarray, p_dnf: np.ndarray, laps: int, ref_lap_s: float, theta_s: float,
             n_sims: int = 2000, seed: int = 0, params: dict = DEFAULTS, keep_trace: bool = False) -> dict:
    """Drivers must be given in GRID ORDER (index 0 = pole). Returns finishing-rank matrix (sims x drivers)."""
    rng = np.random.default_rng(seed)
    n = len(pace_pct)
    base = ref_lap_s * (1 + np.asarray(pace_pct, float) / 100.0)
    day = rng.normal(0, params["sigma_day_pct"] / 100 * ref_lap_s, size=(n_sims, n))
    sig_lap = params["sigma_lap_pct"] / 100 * ref_lap_s
    hazard = -np.log(1 - np.clip(np.asarray(p_dnf, float), 0, 0.95)) / laps
    gap = params["follow_gap_s"]
    cum = np.zeros((n_sims, n)) + np.arange(n) * 1e-3                 # grid order on the line
    out_lap = np.full((n_sims, n), np.inf)                             # lap of retirement (inf = finished)
    trace = [] if keep_trace else None
    rows = np.arange(n_sims)[:, None]
    for lap in range(1, laps + 1):
        lt = base + day + rng.normal(0, sig_lap, size=(n_sims, n))
        if lap == 1:
            lt = lt + np.arange(n) * params["start_slot_s"] + rng.normal(0, params["sigma_start_s"], size=(n_sims, n))
        retire = (rng.random((n_sims, n)) < hazard) & np.isinf(out_lap)
        out_lap[retire] = lap
        alive = np.isinf(out_lap)
        order = np.argsort(np.where(alive, cum, np.inf), axis=1, kind="stable")
        new = (cum + lt)[rows, order]
        lap_o = lt[rows, order]
        alive_o = alive[rows, order]
        th = theta_s * (0.3 if lap == 1 else 1.0)
        for k in range(1, n):
            ahead, cand = new[:, k - 1], new[:, k]
            ok = alive_o[:, k] & alive_o[:, k - 1]
            passes = (lap_o[:, k - 1] - lap_o[:, k]) > th
            blocked = ok & (cand < ahead + gap) & ~passes
            new[:, k] = np.where(blocked, ahead + gap, cand)
        cum_new = np.empty_like(cum)
        cum_new[rows, order] = new
        cum = np.where(alive, cum_new, cum)
        if keep_trace:
            score = np.where(np.isinf(out_lap), cum, 1e9 - out_lap)
            trace.append(score.argsort(axis=1).argsort(axis=1) + 1)
    final = np.where(np.isinf(out_lap), cum, 1e9 - out_lap)          # finishers by time, then by laps done
    ranks = final.argsort(axis=1).argsort(axis=1) + 1
    res = {"ranks": ranks, "dnf": ~np.isinf(out_lap)}
    if keep_trace:
        res["trace"] = np.stack(trace, axis=1)                         # sims x laps x drivers (position)
    return res


def summarise(ranks: np.ndarray, dnf: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"expected_position": ranks.mean(0), "median_position": np.median(ranks, 0),
                         "win_probability": (ranks == 1).mean(0), "podium_probability": (ranks <= 3).mean(0),
                         "points_probability": (ranks <= 10).mean(0), "dnf_probability": dnf.mean(0)})


# ----------------------------------------------------------------------------- 4. calibration
def mean_abs_change(grid_pos: np.ndarray, finish_pos: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(grid_pos) - np.asarray(finish_pos))))


def calibrate_overtaking(races: list[dict], n_sims: int = 400, params: dict = DEFAULTS) -> dict:
    """races: dicts with keys event_norm, pace_pct, p_dnf, laps, ref_lap_s, real_change (mean |grid-finish| of
    classified finishers). Returns {event_norm: theta} plus '_global' for unseen circuits."""
    by_event: dict[str, list[dict]] = {}
    for r in races:
        by_event.setdefault(r["event_norm"], []).append(r)
    errors = {th: [] for th in THETA_GRID}
    theta = {}
    for ev, rs in by_event.items():
        err = []
        for th in THETA_GRID:
            e = 0.0
            for r in rs:
                sim = simulate(r["pace_pct"], r["p_dnf"], r["laps"], r["ref_lap_s"], th, n_sims=n_sims, seed=7, params=params)
                fin = ~sim["dnf"]
                grid = np.broadcast_to(np.arange(1, len(r["pace_pct"]) + 1), sim["ranks"].shape)
                sim_change = float(np.abs(grid - sim["ranks"])[fin].mean())
                e += (sim_change - r["real_change"]) ** 2
            err.append(e / len(rs))
            errors[th].append(e / len(rs))
        theta[ev] = THETA_GRID[int(np.argmin(err))]
    theta["_global"] = THETA_GRID[int(np.argmin([np.mean(errors[t]) for t in THETA_GRID]))]
    return theta
