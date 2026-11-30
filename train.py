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

TARGETS = {
    "mean": {"target": "target", "baseline": "baseline_persistence", "label": "moyenne"},
    "min": {"target": "target_tmin", "baseline": "baseline_persistence_tmin", "label": "minimum"},
    "max": {"target": "target_tmax", "baseline": "baseline_persistence_tmax", "label": "maximum"},
}

META_COLS = ["date", "station_abbr", "capital", "canton", "target_date"] + [
    c for t in TARGETS.values() for c in (t["target"], t["baseline"])
]


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date", "target_date"], compression="gzip")
    missing = [t["target"] for t in TARGETS.values() if t["target"] not in df.columns]
    if missing:
        raise SystemExit(
            f"Colonnes absentes du dataset : {missing}. "
            "Relance la dernière version de build_dataset.py pour régénérer data/dataset.csv."
        )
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
def fit_climatology(df: pd.DataFrame, target_col: str, window: int = 15) -> dict:
    clim = {}
    for station, g in df.dropna(subset=[target_col]).groupby("station_abbr"):
        doy = np.minimum(g["target_date"].dt.dayofyear.values, 365)
        s = g.groupby(doy)[target_col].mean().reindex(range(1, 366)).interpolate(limit_direction="both")
        v = s.values
        ext = np.concatenate([v[-window:], v, v[:window]])  # lissage circulaire (31 déc. -> 1er janv.)
        clim[station] = pd.Series(ext).rolling(window, center=True, min_periods=1).mean().values[window:-window]
    return clim


def clim_for(df: pd.DataFrame, clim: dict) -> np.ndarray:
    doy = np.minimum(df["target_date"].dt.dayofyear.values, 365) - 1
    return np.array([clim[s][d] if s in clim else np.nan for s, d in zip(df["station_abbr"].values, doy)])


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
        categorical_features=[c == "station_code" for c in columns],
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
# Évaluation + modèle final pour UNE cible
# --------------------------------------------------------------------------- #
def run_target(name, spec, train, test, df, stations, cols):
    tcol, bcol = spec["target"], spec["baseline"]
    tr = train.dropna(subset=[tcol])
    te = test.dropna(subset=[tcol, bcol])  # mêmes lignes pour tous les modèles
    clim_tr = fit_climatology(tr, tcol)
    known = set(clim_tr)
    tr, te = tr[tr["station_abbr"].isin(known)], te[te["station_abbr"].isin(known)]
 
    X_tr, X_te = make_X(tr, clim_tr, stations, cols), make_X(te, clim_tr, stations, cols)
    c_tr, c_te = clim_for(tr, clim_tr), clim_for(te, clim_tr)
    y_tr, y_te = tr[tcol].values, te[tcol].values
 
    ridge_cols = [c for c in X_tr.columns if c != "station_code"]  # un code de station n'a pas de sens en linéaire
    ridge = make_ridge().fit(X_tr[ridge_cols], y_tr - c_tr)
    hgb = make_hgb(list(X_tr.columns)).fit(X_tr, y_tr - c_tr)
 
    preds = {
        "persistance": te[bcol].values,
        "climatologie": c_te,
        "ridge": c_te + ridge.predict(X_te[ridge_cols]),
        "hist_gradient_boosting": c_te + hgb.predict(X_te),
    }
    results = {m: scores(y_te, p) for m, p in preds.items()}
    ref = results["persistance"]["MAE"]
    for r in results.values():
        r["gain_vs_persistance_%"] = round(100 * (1 - r["MAE"] / ref), 1)
 
    rows = []
    for s in stations:
        m = (te["station_abbr"] == s).values
        if m.sum() == 0:
            continue
        sc_h, sc_p = scores(y_te[m], preds["hist_gradient_boosting"][m]), scores(y_te[m], preds["persistance"][m])
        rows.append(
            {
                "target": name,
                "station_abbr": s,
                "capital": te.loc[m, "capital"].iloc[0],
                "MAE_hgb": round(sc_h["MAE"], 2),
                "MAE_persistance": round(sc_p["MAE"], 2),
                "RMSE_hgb": round(sc_h["RMSE"], 2),
            }
        )
    by_station = pd.DataFrame(rows)
 
    # modèle final : toutes les données
    full = df.dropna(subset=[tcol])
    clim_all = fit_climatology(full, tcol)
    X_all = make_X(full, clim_all, stations, cols)
    final = make_hgb(list(X_all.columns)).fit(X_all, full[tcol].values - clim_for(full, clim_all))
    model = {
        "model": final,
        "model_cols": list(X_all.columns),
        "clim": clim_all,
        "rmse_by_station": dict(zip(by_station["station_abbr"], by_station["RMSE_hgb"])),
        "test_metrics": results,
    }
    return model, results, by_station

# --------------------------------------------------------------------------- #
# Prédiction (réutilisable par l'app Streamlit)
# --------------------------------------------------------------------------- #
def predict_latest(bundle: dict, latest: pd.DataFrame) -> pd.DataFrame:
    raw = {}
    for name, t in bundle["targets"].items():
        X = make_X(latest, t["clim"], bundle["stations"], bundle["feature_cols"])
        raw[name] = clim_for(latest, t["clim"]) + t["model"].predict(X[t["model_cols"]])
 
    mean = raw["mean"]
    tmin = np.minimum(raw["min"], mean)  # cohérence : min <= moyenne <= max
    tmax = np.maximum(raw["max"], mean)
 
    out = latest[["capital", "canton", "station_abbr", "date", "target_date"]].copy()
    out = out.rename(columns={"date": "last_data_date"})
    out["tmin_C"], out["prediction_C"], out["tmax_C"] = np.round(tmin, 1), np.round(mean, 1), np.round(tmax, 1)
    out["persistence_C"] = latest["baseline_persistence"].round(1).values
    for name, col in (("mean", "err_mean_C"), ("min", "err_min_C"), ("max", "err_max_C")):
        out[col] = out["station_abbr"].map(bundle["targets"][name]["rmse_by_station"]).round(1)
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
    horizon = int((df["target_date"] - df["date"]).dt.days.iloc[0])
    print(f"{len(df):,} lignes, {len(stations)} stations, horizon = {horizon} jour(s)")
    print(f"Train : {train['date'].min().date()} -> {train['target_date'].max().date()} ({len(train):,})")
    print(f"Test  : {test['date'].min().date()} -> {test['date'].max().date()} ({len(test):,})")
 
    models, all_results, all_by_station = {}, {}, []
    for name, spec in TARGETS.items():
        print(f"\n=== Température {spec['label']} ===")
        model, results, by_station = run_target(name, spec, train, test, df, stations, cols)
        models[name], all_results[name] = model, results
        all_by_station.append(by_station)
        print(pd.DataFrame(results).T.round(2).to_string())
 
    by_station = pd.concat(all_by_station, ignore_index=True)
    args.models.mkdir(parents=True, exist_ok=True)
    by_station.to_csv(args.models / "metrics_by_station.csv", index=False)
    (args.models / "metrics.json").write_text(json.dumps(all_results, indent=2))
 
    print("\nMAE du modèle HGB par station (°C) :")
    print(by_station.pivot(index="capital", columns="target", values="MAE_hgb")[["min", "mean", "max"]].to_string())
 
    bundle = {
        "targets": models,
        "feature_cols": cols,
        "stations": stations,
        "horizon": horizon,
        "data_until": str(df["date"].max().date()),
    }
    joblib.dump(bundle, args.models / "model.joblib")
    print(f"\nModèles sauvegardés : {(args.models / 'model.joblib').resolve()}")
 
    if args.predict and args.latest.exists():
        latest = pd.read_csv(args.latest, parse_dates=["date", "target_date"])
        print("\nPrévisions les plus récentes :")
        print(predict_latest(bundle, latest).to_string(index=False))
 
    print("\nSource des données : MeteoSwiss")
 
 
if __name__ == "__main__":
    main()
 