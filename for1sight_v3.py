"""
For1Sight V3 - shared pre-race feature engineering, prediction and race simulation.

Used by:
  * build_prediction_training_v3.py  (builds the V3 warehouse table)
  * train_v3_models.py               (trains / evaluates / saves the models)
  * pages/4_Prediction_Analysis.py   (predicts a hypothetical race)

Because training and the dashboard call the SAME feature function, the model always
sees features computed in exactly the same way (no training / serving mismatch).

Leakage rule: every feature for a race is computed only from races that happened
before it (chronological order = year, round). Rolling windows run across seasons,
so a hypothetical 2027 race is described by the latest races in the warehouse.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "V3.0"
TARGET = "finishing_position"            # models are fitted on log(finishing_position)
DNF_STATUSES = {"Retired", "Did not start", "Disqualified"}

V3_FEATURES = [
    "starting_grid",          # scenario input
    "grid_vs_teammate",       # grid slot minus team-mate's grid slot (negative = ahead of team-mate)
    "d_avg_finish_5",         # driver's average finish, last 5 races
    "d_avg_points_10",        # driver's points per race, last 10 races
    "d_dnf_rate_10",          # share of the driver's last 10 races ending in DNF / DNS / DSQ
    "d_avg_gain_5",           # driver's average places gained (grid - finish), last 5 races
    "d_circuit_avg_finish",   # driver's average finish at this Grand Prix in earlier seasons
    "c_avg_finish_5",         # team's average finish (both cars), last 5 races
    "c_avg_points_10",        # team's points per race (both cars combined), last 10 races
    "d_form_rank",            # rank of d_avg_points_10 inside this race's field (1 = best recent form)
]

BASE_COLUMNS = ["year", "round", "event_id", "event_name", "event_norm", "driver_code", "driver_code_norm",
                "constructor", "starting_grid", "finishing_position", "race_points", "race_status"]

MODEL_FILES = {
    "Gradient Boosting": "gradient_boosting_v3.joblib",
    "Random Forest": "random_forest_v3.joblib",
    "Linear Regression": "linear_regression_v3.joblib",
}
LEAD_MODEL = "Gradient Boosting"


# ----------------------------------------------------------------------------- features
def _prior_rolling(frame: pd.DataFrame, key, col: str, window: int) -> pd.Series:
    """Mean of `col` over the previous `window` races of each key, excluding the current race."""
    return frame.groupby(key, sort=False)[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def build_v3_features(results: pd.DataFrame) -> pd.DataFrame:
    """Add the V3 feature columns to a driver-race results table (one row per driver per race)."""
    df = results.copy()
    for col in ("year", "round", "starting_grid", "finishing_position", "race_points"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["driver_code_norm"] = df["driver_code_norm"].astype(str).str.upper().str.strip()
    df["constructor"] = df["constructor"].fillna("Unknown").astype(str)
    df["event_norm"] = df["event_norm"].fillna("").astype(str)

    df["race_seq"] = df["year"] * 100 + df["round"]
    df = df.sort_values(["race_seq", "starting_grid"], kind="mergesort").reset_index(drop=True)
    df["is_dnf"] = np.where(df["race_status"].isna(), np.nan, df["race_status"].isin(DNF_STATUSES).astype(float))
    df["places_gained"] = df["starting_grid"] - df["finishing_position"]

    # driver history
    df["d_avg_finish_5"] = _prior_rolling(df, "driver_code_norm", "finishing_position", 5)
    df["d_avg_points_10"] = _prior_rolling(df, "driver_code_norm", "race_points", 10)
    df["d_dnf_rate_10"] = _prior_rolling(df, "driver_code_norm", "is_dnf", 10)
    df["d_avg_gain_5"] = _prior_rolling(df, "driver_code_norm", "places_gained", 5)
    df["d_circuit_avg_finish"] = df.groupby(["driver_code_norm", "event_norm"], sort=False)["finishing_position"].transform(
        lambda s: s.shift(1).expanding().mean())

    # team history: both cars aggregated per race, then rolled over earlier races
    team = (df.groupby(["constructor", "race_seq"], sort=True)
              .agg(team_avg_finish=("finishing_position", "mean"),
                   team_points=("race_points", lambda s: s.sum(min_count=1)))
              .reset_index())
    team["c_avg_finish_5"] = team.groupby("constructor")["team_avg_finish"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team["c_avg_points_10"] = team.groupby("constructor")["team_points"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df = df.merge(team[["constructor", "race_seq", "c_avg_finish_5", "c_avg_points_10"]],
                  on=["constructor", "race_seq"], how="left")

    # pre-race information from the grid itself
    mate_grid = df.groupby(["race_seq", "constructor"])["starting_grid"].transform("sum") - df["starting_grid"]
    n_cars = df.groupby(["race_seq", "constructor"])["starting_grid"].transform("size")
    df["grid_vs_teammate"] = np.where(n_cars == 2, df["starting_grid"] - mate_grid, 0.0)
    df["d_form_rank"] = df.groupby("race_seq")["d_avg_points_10"].rank(ascending=False, method="average", na_option="bottom")
    return df


def leakage_check(df: pd.DataFrame, n: int = 60, seed: int = 0) -> int:
    """Recompute a random sample of features from strictly earlier races; raise if any differ."""
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(df), min(n, len(df)), replace=False):
        r = df.iloc[i]
        hist = df[(df["driver_code_norm"] == r["driver_code_norm"]) & (df["race_seq"] < r["race_seq"])].sort_values("race_seq")
        checks = (
            (hist["finishing_position"].tail(5).mean() if len(hist) else np.nan, r["d_avg_finish_5"]),
            (hist["race_points"].tail(10).mean() if len(hist) else np.nan, r["d_avg_points_10"]),
            (hist.loc[hist["event_norm"] == r["event_norm"], "finishing_position"].mean()
             if (hist["event_norm"] == r["event_norm"]).any() else np.nan, r["d_circuit_avg_finish"]),
        )
        for expected, actual in checks:
            if not ((pd.isna(expected) and pd.isna(actual)) or abs(float(expected) - float(actual)) < 1e-9):
                raise AssertionError(f"Leakage check failed at row {i}: expected {expected}, got {actual}")
    return int(min(n, len(df)))


# ----------------------------------------------------------------------------- dashboard inference
def build_future_race_frame(history: pd.DataFrame, grid_codes: list, constructor_of: dict,
                            event_norm: str, target_year: int) -> pd.DataFrame:
    """Feature rows for a hypothetical race: the 22 drivers in grid order, described by all
    warehouse races before `target_year`."""
    grid = [str(c).upper().strip() for c in grid_codes]
    if len(grid) != len(set(grid)):
        raise ValueError("Each driver can occupy only one grid position.")
    past = history[pd.to_numeric(history["year"], errors="coerce") < int(target_year)][BASE_COLUMNS].copy()
    future = pd.DataFrame({
        "year": int(target_year), "round": 99, "event_id": f"{target_year}_scenario", "event_name": "scenario",
        "event_norm": str(event_norm), "driver_code": grid, "driver_code_norm": grid,
        "constructor": [constructor_of[c] for c in grid], "starting_grid": np.arange(1, len(grid) + 1, dtype=float),
        "finishing_position": np.nan, "race_points": np.nan, "race_status": None,
    })
    feats = build_v3_features(pd.concat([past, future], ignore_index=True))
    out = feats[feats["event_id"] == f"{target_year}_scenario"].sort_values("starting_grid").reset_index(drop=True)
    return out


def grid_form_agreement(frame: pd.DataFrame) -> float:
    """Rank correlation between grid slot and recent-form rank (1 = grid matches form exactly).
    Real races (after round 3) have a median of about 0.72; random grids are near 0."""
    g = pd.to_numeric(frame["starting_grid"], errors="coerce").rank()
    f = pd.to_numeric(frame["d_form_rank"], errors="coerce").rank()
    return float(np.corrcoef(g, f)[0, 1])


def predict_positions(model, frame: pd.DataFrame) -> np.ndarray:
    """Predicted finishing position (back-transformed from the log target)."""
    return np.exp(np.asarray(model.predict(frame[V3_FEATURES]), dtype=float))


def simulate_race(pred_log_pos: np.ndarray, residuals: np.ndarray, n_sims: int = 5000, seed: int = 0) -> dict:
    """Monte-Carlo race simulation.

    Each simulated race adds an error to every driver's predicted log-position. The errors are
    resampled from the model's own out-of-sample errors on unseen seasons, so a model that is
    usually wrong by a lot produces wide, uncertain outcomes. Drivers are then ranked inside each
    simulated race. Assumption: errors are independent between drivers.
    """
    rng = np.random.default_rng(seed)
    noise = rng.choice(np.asarray(residuals, dtype=float), size=(n_sims, len(pred_log_pos)), replace=True)
    sims = np.asarray(pred_log_pos, dtype=float)[None, :] + noise
    ranks = sims.argsort(axis=1).argsort(axis=1) + 1          # 1 = best in that simulated race
    return {
        "p_win": (ranks == 1).mean(axis=0),
        "p_podium": (ranks <= 3).mean(axis=0),
        "p_points": (ranks <= 10).mean(axis=0),
        "expected_position": ranks.mean(axis=0),
    }


def grid_seed(grid_codes: list, event_norm: str, model_name: str) -> int:
    """Same grid + circuit + model -> same simulation result every time."""
    key = "|".join([*map(str, grid_codes), str(event_norm), model_name]).encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def predict_race(models: dict, metadata: dict, history: pd.DataFrame, grid_codes: list, constructor_of: dict,
                 event_norm: str, target_year: int, n_sims: int = 5000) -> dict:
    """Run every V3 model on one hypothetical race. Returns {model name: result table} plus
    '_grid_form_agreement' (float) for the unusual-grid note."""
    frame = build_future_race_frame(history, grid_codes, constructor_of, event_norm, target_year)
    results = {"_grid_form_agreement": grid_form_agreement(frame)}
    for name, model in models.items():
        log_pos = np.asarray(model.predict(frame[V3_FEATURES]), dtype=float)
        sim = simulate_race(log_pos, metadata["simulation"]["residuals"][name], n_sims=n_sims,
                            seed=grid_seed(grid_codes, event_norm, name))
        res = pd.DataFrame({
            "driver_code": frame["driver_code_norm"].to_numpy(),
            "constructor": frame["constructor"].to_numpy(),
            "starting_grid": frame["starting_grid"].astype(int).to_numpy(),
            "predicted_position_score": np.exp(log_pos),
            "expected_position": sim["expected_position"],
            "win_probability": sim["p_win"],
            "podium_probability": sim["p_podium"],
            "points_probability": sim["p_points"],
        })
        res = res.sort_values(["predicted_position_score", "starting_grid"], kind="mergesort").reset_index(drop=True)
        res["predicted_rank"] = np.arange(1, len(res) + 1)
        results[name] = res
    return results


def load_v3(model_dir) -> tuple[dict, dict]:
    import joblib
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "model_metadata_v3.json").read_text(encoding="utf-8"))
    models = {name: joblib.load(model_dir / fname) for name, fname in MODEL_FILES.items()}
    return models, metadata
