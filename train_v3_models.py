"""
For1Sight V3 - train, evaluate and save the finishing-position models.

Protocol (CRISP-DM Modelling + Evaluation):
  1. Validation : train on 2024, evaluate on 2025 (hyper-parameters below were chosen on this season).
  2. Final test : train on 2024 + 2025, evaluate once on the unseen 2026 season.
  3. Simulation : out-of-sample errors from steps 1-2 are stored and used to turn predicted
                  positions into win / podium probabilities.
  4. Deployment : retrain on 2024 + 2025 + 2026 and save to models/v3/.

Run from the project folder (after build_prediction_training_v3.py):
    python train_v3_models.py
"""
from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from for1sight_v3 import LEAD_MODEL, MODEL_FILES, TARGET, V3_FEATURES, VERSION, grid_form_agreement, simulate_race

# 2024 has no earlier visits to any circuit, so the 2024-only validation models skip d_circuit_avg_finish
# (its missing-value indicator is still used). The repeated scikit-learn notice about this is silenced.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "for1sight_warehouse" / "prediction_training_v3_prerace.parquet"
MODEL_DIR = ROOT / "models" / "v3"

# Chosen on the 2025 validation season (selection metric: full-order Spearman, then MAE).
PARAMS = {
    "Linear Regression": {"alpha": 1.0},
    "Random Forest": {"n_estimators": 400, "max_depth": 10, "min_samples_leaf": 8},
    "Gradient Boosting": {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "subsample": 0.8},
}
TUNING_GRID = {
    "Linear Regression": {"alpha": [0.1, 1.0, 10.0, 50.0]},
    "Random Forest": {"n_estimators": [400], "max_depth": [4, 6, 10], "min_samples_leaf": [3, 8, 15]},
    "Gradient Boosting": {"n_estimators": [150, 300], "learning_rate": [0.03, 0.08], "max_depth": [2, 3], "subsample": [0.8]},
}


def make_model(name: str) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if name == "Linear Regression":
        steps += [("scaler", StandardScaler()), ("model", Ridge(**PARAMS[name]))]
    elif name == "Random Forest":
        steps += [("model", RandomForestRegressor(random_state=42, n_jobs=-1, **PARAMS[name]))]
    else:
        steps += [("model", GradientBoostingRegressor(random_state=42, **PARAMS[name]))]
    return Pipeline(steps)


def fit_all(train: pd.DataFrame) -> dict:
    return {n: make_model(n).fit(train[V3_FEATURES], np.log(train[TARGET])) for n in MODEL_FILES}


# ----------------------------------------------------------------------------- evaluation
def _spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def race_metrics(race: pd.DataFrame, order: list) -> dict:
    actual = race.sort_values(TARGET)
    winner, podium = actual.iloc[0]["driver_code"], set(actual["driver_code"].head(3))
    pos = {c: i + 1 for i, c in enumerate(order)}
    act = race.set_index("driver_code")[TARGET]
    pred = np.array([pos[c] for c in act.index])
    return {"top1": order[0] == winner, "winner_in_top3": winner in order[:3],
            "podium_hits": len(podium & set(order[:3])),
            "top10_hits": len(set(actual["driver_code"].head(10)) & set(order[:10])),
            "spearman": _spearman(pred, act.to_numpy()), "mae": float(np.abs(pred - act.to_numpy()).mean()),
            "pick_is_pole": order[0] == race.loc[race["starting_grid"].idxmin(), "driver_code"]}


def evaluate(models: dict, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, residuals = [], {n: [] for n in models}
    for _, race in test.groupby("event_id"):
        race = race.sort_values("starting_grid", kind="mergesort").reset_index(drop=True)
        orders = {}
        for n, m in models.items():
            log_pred = m.predict(race[V3_FEATURES])
            residuals[n].extend((np.log(race[TARGET]) - log_pred).tolist())
            orders[n] = race.assign(p=log_pred).sort_values(["p", "starting_grid"], kind="mergesort")["driver_code"].tolist()
        orders["Baseline: grid order"] = race["driver_code"].tolist()
        rows += [{"method": n, "race": race["event_id"].iloc[0], **race_metrics(race, o)} for n, o in orders.items()]
    r = pd.DataFrame(rows)
    table = r.groupby("method", sort=False).agg(
        races=("race", "nunique"), top1_pct=("top1", "mean"), winner_in_top3_pct=("winner_in_top3", "mean"),
        podium_hits=("podium_hits", "mean"), top10_hits=("top10_hits", "mean"), spearman=("spearman", "mean"),
        mae=("mae", "mean"), pick_is_pole_pct=("pick_is_pole", "mean"))
    for c in ("top1_pct", "winner_in_top3_pct", "pick_is_pole_pct"):
        table[c] = table[c] * 100
    return table.round(3), residuals


def simulation_check(models: dict, residuals: dict, test: pd.DataFrame) -> pd.DataFrame:
    """Brier score / log loss of simulated P(win) and P(podium) on an unseen season."""
    out = []
    for n, m in models.items():
        pw, pp, yw, yp = [], [], [], []
        for _, race in test.groupby("event_id"):
            sim = simulate_race(m.predict(race[V3_FEATURES]), residuals[n], n_sims=5000, seed=1)
            pw += sim["p_win"].tolist(); pp += sim["p_podium"].tolist()
            yw += (race[TARGET] == 1).astype(int).tolist(); yp += (race[TARGET] <= 3).astype(int).tolist()
        pw, pp, yw, yp = map(np.asarray, (pw, pp, yw, yp))
        eps = 1e-4
        out.append({"model": n,
                    "brier_win": float(np.mean((pw - yw) ** 2)), "brier_podium": float(np.mean((pp - yp) ** 2)),
                    "logloss_win": float(-np.mean(yw * np.log(np.clip(pw, eps, 1)) + (1 - yw) * np.log(np.clip(1 - pw, eps, 1)))),
                    "mean_p_win_of_actual_winner": float(pw[yw == 1].mean()),
                    "mean_p_podium_of_actual_podium": float(pp[yp == 1].mean())})
    return pd.DataFrame(out).round(4)


def race_by_race(models: dict, residuals: dict, test: pd.DataFrame) -> pd.DataFrame:
    """One row per test race and method: predicted vs actual winner, podium hits and the simulated
    win chance each model gave the real winner (used by the Overview page's scorecard)."""
    rows = []
    for _, race in test.groupby("event_id"):
        race = race.sort_values("starting_grid", kind="mergesort").reset_index(drop=True)
        actual = race.sort_values(TARGET)
        winner, podium = str(actual.iloc[0]["driver_code"]), set(actual["driver_code"].head(3))
        info = {"event_id": race["event_id"].iloc[0], "event_name": race["event_name"].iloc[0],
                "round": int(race["round"].iloc[0]), "actual_winner": winner}
        for n, m in models.items():
            log_pred = m.predict(race[V3_FEATURES])
            order = race.assign(p=log_pred).sort_values(["p", "starting_grid"], kind="mergesort")["driver_code"].tolist()
            sim = simulate_race(log_pred, residuals[n], n_sims=5000, seed=1)
            p_win = float(sim["p_win"][race.index[race["driver_code"] == winner][0]])
            rows.append({**info, "method": n, "predicted_winner": order[0], "top1_correct": order[0] == winner,
                         "podium_hits": len(podium & set(order[:3])), "p_win_actual_winner": round(p_win, 4)})
        order = race["driver_code"].tolist()
        rows.append({**info, "method": "Baseline: grid order", "predicted_winner": order[0], "top1_correct": order[0] == winner,
                     "podium_hits": len(podium & set(order[:3])), "p_win_actual_winner": None})
    out = pd.DataFrame(rows).sort_values(["round", "method"]).reset_index(drop=True)
    return out.astype(object).where(out.notna(), None)          # missing -> JSON null (baseline has no win chance)


def main() -> None:
    print("=" * 64, f"\nFOR1SIGHT {VERSION} - MODEL TRAINING\n" + "=" * 64)
    df = pd.read_parquet(DATA)
    by = {y: df[df["year"] == y] for y in (2024, 2025, 2026)}
    print({y: f"{f['event_id'].nunique()} races / {len(f)} rows" for y, f in by.items()})

    print("\n1) Validation: train 2024 -> evaluate 2025")
    m24 = fit_all(by[2024])
    val, res_val = evaluate(m24, by[2025]); print(val.to_string())

    print("\n2) Final test: train 2024+2025 -> evaluate unseen 2026")
    m2425 = fit_all(pd.concat([by[2024], by[2025]]))
    test, res_test = evaluate(m2425, by[2026]); print(test.to_string())

    print("\n3) Probability check on 2026 (simulation uses 2025 validation errors only)")
    sim_check = simulation_check(m2425, res_val, by[2026]); print(sim_check.to_string(index=False))
    races_2026 = race_by_race(m2425, res_val, by[2026])
    print("Race-by-race winner picks (2026):",
          races_2026.groupby("method", sort=False)["top1_correct"].sum().astype(int).to_dict())

    # errors from both unseen seasons drive the dashboard's simulation
    residuals = {n: [round(float(v), 5) for v in res_val[n] + res_test[n]] for n in MODEL_FILES}

    # how closely real grids follow recent form -> threshold for the dashboard's unusual-grid note
    agree = df[df["round"] > 3].groupby("event_id")[["starting_grid", "d_form_rank"]].apply(grid_form_agreement)
    grid_realism = {"threshold_p05": round(float(np.percentile(agree, 5)), 3), "median": round(float(agree.median()), 3),
                    "races": int(len(agree)), "rule": "note shown when grid/form rank correlation < threshold_p05 of real races"}
    print("\nGrid/form agreement of real races:", grid_realism)

    print("\n4) Deployment: retrain on 2024 + 2025 + 2026")
    final = fit_all(df[df["year"].isin([2024, 2025, 2026])])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for n, fname in MODEL_FILES.items():
        joblib.dump(final[n], MODEL_DIR / fname)
        print("Saved:", MODEL_DIR / fname)

    metadata = {
        "project": "For1Sight", "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "task": "regression of finishing position (fitted on log(position)); lower = better",
        "lead_model": LEAD_MODEL, "features": V3_FEATURES, "target": f"log({TARGET})",
        "params": PARAMS, "tuning_grid": TUNING_GRID,
        "training_data": {"file": DATA.name, "md5": hashlib.md5(DATA.read_bytes()).hexdigest(),
                          "rows": int(len(df)), "races": int(df["event_id"].nunique())},
        "split": {"validation": "train 2024 -> evaluate 2025", "final_test": "train 2024+2025 -> evaluate 2026",
                  "deployment_training_seasons": [2024, 2025, 2026]},
        "evaluation": {"validation_2025": val.reset_index().to_dict("records"),
                       "final_test_2026": test.reset_index().to_dict("records"),
                       "probability_check_2026": sim_check.to_dict("records"),
                       "final_test_2026_races": races_2026.to_dict("records")},
        "grid_realism": grid_realism,
        "simulation": {"method": "Monte-Carlo: predicted log-position + resampled out-of-sample errors (2025 + 2026), "
                                 "ranked per simulated race; errors assumed independent between drivers",
                       "n_sims": 5000, "residuals": residuals},
        "notes": ["Evaluation tables come from models trained before the season they are tested on.",
                  "The deployed models also use 2026, so they have no untouched test season of their own."],
    }
    (MODEL_DIR / "model_metadata_v3.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    print("Saved:", MODEL_DIR / "model_metadata_v3.json")


if __name__ == "__main__":
    main()
