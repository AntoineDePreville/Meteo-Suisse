#!/usr/bin/env python3
"""
Entraîne et évalue des modèles de prédiction de la température moyenne journalière
(chefs-lieux suisses) à partir du dataset produit par build_dataset.py.

Modèles comparés (découpage chronologique, jamais aléatoire) :
  - persistance   : température de la dernière journée complète
  - climatologie  : moyenne du jour de l'année (calculée sur le train uniquement)
  - Ridge         : régression linéaire régularisée
  - HistGradientBoostingRegressor (un modèle global, la station = variable catégorielle)

Les modèles Ridge et HGB prédisent l'ÉCART à la climatologie (anomalie) ;
la prédiction finale = climatologie + anomalie prédite.

Sorties (dossier --models, par défaut ./models) :
  model.joblib                 modèle final (réentraîné sur toutes les données) + métadonnées
  metrics.json                 scores globaux sur la période de test
  metrics_by_station.csv       MAE par station (modèle vs persistance)

Usage :
  python train.py
  python train.py --test-years 3 --predict     # affiche aussi les prévisions les plus récentes
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META_COLS = ["date", "station_abbr", "capital", "canton", "target_date", "target", "baseline_persistence"]


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date", "target_date"])
    return df.sort_values(["date", "station_abbr"]).reset_index(drop=True)


def split_chronological(df: pd.DataFrame, test_years: float):
    cutoff = df["date"].max() - pd.DateOffset(years=int(test_years), months=int(round((test_years % 1) * 12)))
    # train : la cible doit être connue avant le début du test (pas de fuite)
    train = df[df["target_date"] < cutoff]
    test = df[df["date"] >= cutoff]
    return train, test, cutoff


# --------------------------------------------------------------------------- #
# Climatologie (moyenne par jour de l'année, lissée, par station)
# --------------------------------------------------------------------------- #
def fit_climatology(df: pd.DataFrame, window: int = 15) -> dict:
    clim = {}
    for station, g in df.groupby("station_abbr"):
        doy = np.minimum(g["target_date"].dt.dayofyear.values, 365)
        s = g.groupby(doy)["target"].mean().reindex(range(1, 366)).interpolate(limit_direction="both")
        v = s.values
        ext = np.concatenate([v[-window:], v, v[:window]])  # lissage circulaire (31 déc. -> 1er janv.)
        smooth = pd.Series(ext).rolling(window, center=True, min_periods=1).mean().values[window:-window]
        clim[station] = smooth
    return clim


def clim_for(df: pd.DataFrame, clim: dict) -> np.ndarray:
    doy = np.minimum(df["target_date"].dt.dayofyear.values, 365) - 1
    return np.array([clim[s][d] for s, d in zip(df["station_abbr"].values, doy)])


# --------------------------------------------------------------------------- #
# Features / modèles
# --------------------------------------------------------------------------- #
def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META_COLS]


def make_X(df: pd.DataFrame, clim: dict, stations: list, cols: list) -> pd.DataFrame:
    X = df[cols].copy()
    X["clim"] = clim_for(df, clim)
    X["station_code"] = df["station_abbr"].map({s: i for i, s in enumerate(stations)}).astype(float)
    return X


def make_ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def make_hgb(columns: list, seed: int = 0):
    cat_mask = [c == "station_code" for c in columns]
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        categorical_features=cat_mask,
        early_stopping=False,  # l'early stopping de sklearn tire sa validation au hasard (pas chronologique)
        random_state=seed,
    )


def scores(y_true, y_pred) -> dict:
    mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
    return {
        "MAE": float(mean_absolute_error(y_true[mask], y_pred[mask])),
        "RMSE": float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
    }


# --------------------------------------------------------------------------- #
# Prédiction (réutilisable par l'app Streamlit)
# --------------------------------------------------------------------------- #
def predict_latest(bundle: dict, latest: pd.DataFrame) -> pd.DataFrame:
    X = make_X(latest, bundle["clim"], bundle["stations"], bundle["feature_cols"])
    pred = clim_for(latest, bundle["clim"]) + bundle["model"].predict(X[bundle["model_cols"]])
    out = latest[["capital", "canton", "station_abbr", "date", "target_date"]].copy()
    out = out.rename(columns={"date": "last_data_date"})
    out["prediction_C"] = np.round(pred, 1)
    out["persistence_C"] = latest["baseline_persistence"].round(1).values
    out["typical_error_C"] = out["station_abbr"].map(bundle["rmse_by_station"]).round(1)
    return out.sort_values("capital").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/dataset.csv.gz"))
    ap.add_argument("--latest", type=Path, default=Path("data/latest_features.csv"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--test-years", type=float, default=2, help="durée de la période de test (années)")
    ap.add_argument("--predict", action="store_true", help="affiche les prévisions les plus récentes")
    args = ap.parse_args()

    df = load_dataset(args.data)
    stations = sorted(df["station_abbr"].unique())
    cols = feature_columns(df)
    train, test, cutoff = split_chronological(df, args.test_years)
    print(f"{len(df):,} lignes, {len(stations)} stations")
    print(f"Train : {train['date'].min().date()} -> {train['target_date'].max().date()} ({len(train):,})")
    print(f"Test  : {test['date'].min().date()} -> {test['date'].max().date()} ({len(test):,})\n")

    # --- évaluation sur la période de test ---
    clim_tr = fit_climatology(train)
    X_tr, X_te = make_X(train, clim_tr, stations, cols), make_X(test, clim_tr, stations, cols)
    c_tr, c_te = clim_for(train, clim_tr), clim_for(test, clim_tr)
    y_tr, y_te = train["target"].values, test["target"].values

    ridge_cols = [c for c in X_tr.columns if c != "station_code"]  # un code de station n'a pas de sens en linéaire
    ridge = make_ridge().fit(X_tr[ridge_cols], y_tr - c_tr)
    hgb = make_hgb(list(X_tr.columns)).fit(X_tr, y_tr - c_tr)

    preds = {
        "persistance": test["baseline_persistence"].values,
        "climatologie": c_te,
        "ridge": c_te + ridge.predict(X_te[ridge_cols]),
        "hist_gradient_boosting": c_te + hgb.predict(X_te),
    }
    results = {name: scores(y_te, p) for name, p in preds.items()}
    ref = results["persistance"]["MAE"]
    for name, r in results.items():
        r["gain_vs_persistance_%"] = round(100 * (1 - r["MAE"] / ref), 1)

    print(pd.DataFrame(results).T.round(2).to_string())

    # --- détail par station (meilleur modèle = HGB) ---
    best = preds["hist_gradient_boosting"]
    by_station = []
    for s in stations:
        m = (test["station_abbr"] == s).values
        if m.sum() == 0:
            continue
        by_station.append(
            {
                "station_abbr": s,
                "capital": test.loc[m, "capital"].iloc[0],
                "MAE_hgb": round(scores(y_te[m], best[m])["MAE"], 2),
                "MAE_persistance": round(scores(y_te[m], preds["persistance"][m])["MAE"], 2),
                "RMSE_hgb": round(scores(y_te[m], best[m])["RMSE"], 2),
            }
        )
    by_station = pd.DataFrame(by_station)
    args.models.mkdir(parents=True, exist_ok=True)
    by_station.to_csv(args.models / "metrics_by_station.csv", index=False)
    (args.models / "metrics.json").write_text(json.dumps(results, indent=2))
    print("\nPar station :")
    print(by_station.to_string(index=False))

    # --- modèle final : réentraîné sur toutes les données ---
    clim_all = fit_climatology(df)
    X_all = make_X(df, clim_all, stations, cols)
    final = make_hgb(list(X_all.columns)).fit(X_all, df["target"].values - clim_for(df, clim_all))
    bundle = {
        "model": final,
        "model_cols": list(X_all.columns),
        "feature_cols": cols,
        "stations": stations,
        "clim": clim_all,
        "rmse_by_station": dict(zip(by_station["station_abbr"], by_station["RMSE_hgb"])),
        "test_metrics": results,
        "data_until": str(df["date"].max().date()),
    }
    joblib.dump(bundle, args.models / "model.joblib")
    print(f"\nModèle sauvegardé : {(args.models / 'model.joblib').resolve()}")

    if args.predict and args.latest.exists():
        latest = pd.read_csv(args.latest, parse_dates=["date", "target_date"])
        print("\nPrévisions les plus récentes :")
        print(predict_latest(bundle, latest).to_string(index=False))

    print("\nSource des données : MeteoSwiss")


if __name__ == "__main__":
    main()
