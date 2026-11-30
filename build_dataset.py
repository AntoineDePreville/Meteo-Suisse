#!/usr/bin/env python3
"""
Télécharge les données journalières MeteoSuisse (SwissMetNet, OGD) pour les
chefs-lieux des cantons suisses et construit un jeu d'entraînement pour prédire
la température moyenne d'un jour futur à partir de la dernière journée complète.

Source des données : MeteoSwiss (à citer si republié : "Source: MeteoSwiss").

Sorties (dossier --out, par défaut ./data) :
  capitals_stations.csv  correspondance chef-lieu -> station utilisée (+ distance)
  dataset.csv            une ligne par (station, jour) avec features + target
  latest_features.csv    dernière ligne de features par station (pour l'app)
  raw/                   cache des CSV téléchargés

Usage :
  python build_dataset.py                 # horizon 2 = "demain" depuis hier
  python build_dataset.py --horizon 1     # jour qui suit la dernière journée complète
"""

import argparse
import io
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn"

# canton -> (chef-lieu, latitude, longitude) approximatives
CAPITALS = {
    "ZH": ("Zürich", 47.3769, 8.5417),
    "BE": ("Bern", 46.9480, 7.4474),
    "LU": ("Luzern", 47.0502, 8.3093),
    "UR": ("Altdorf", 46.8804, 8.6444),
    "SZ": ("Schwyz", 47.0207, 8.6530),
    "OW": ("Sarnen", 46.8960, 8.2460),
    "NW": ("Stans", 46.9580, 8.3660),
    "GL": ("Glarus", 47.0404, 9.0679),
    "ZG": ("Zug", 47.1724, 8.5176),
    "FR": ("Fribourg", 46.8065, 7.1620),
    "SO": ("Solothurn", 47.2088, 7.5372),
    "BS": ("Basel", 47.5596, 7.5886),
    "BL": ("Liestal", 47.4841, 7.7339),
    "SH": ("Schaffhausen", 47.6970, 8.6349),
    "AR": ("Herisau", 47.3857, 9.2790),
    "AI": ("Appenzell", 47.3310, 9.4090),
    "SG": ("St. Gallen", 47.4245, 9.3767),
    "GR": ("Chur", 46.8499, 9.5331),
    "AG": ("Aarau", 47.3925, 8.0442),
    "TG": ("Frauenfeld", 47.5535, 8.8987),
    "TI": ("Bellinzona", 46.1946, 9.0244),
    "VD": ("Lausanne", 46.5197, 6.6323),
    "VS": ("Sion", 46.2293, 7.3589),
    "NE": ("Neuchâtel", 46.9900, 6.9293),
    "GE": ("Genève", 46.2044, 6.1432),
    "JU": ("Delémont", 47.3650, 7.3450),
}

# Paramètres journaliers (utilisés s'ils existent dans le fichier de la station)
TARGET_COL = "tre200d0"  # température de l'air à 2 m, moyenne journalière (°C)
DAILY_VARS = [
    "tre200d0",  # température moyenne
    "tre200dn",  # température minimale
    "tre200dx",  # température maximale
    "ure200d0",  # humidité relative
    "prestad0",  # pression à la station
    "pp0qnhd0",  # pression QNH
    "gre000d0",  # rayonnement global
    "sre000d0",  # durée d'ensoleillement
    "rre150d0",  # précipitations
    "fu3010d0",  # vitesse du vent
]

session = requests.Session()


# --------------------------------------------------------------------------- #
# Utilitaires réseau / CSV
# --------------------------------------------------------------------------- #
def get_json(url: str) -> dict:
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(content), sep=";", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encodage CSV non reconnu")


def find_col(df: pd.DataFrame, *keywords: str):
    """Première colonne dont le nom contient tous les mots-clés (insensible à la casse)."""
    for c in df.columns:
        low = c.lower()
        if all(k in low for k in keywords):
            return c
    return None


# --------------------------------------------------------------------------- #
# Stations
# --------------------------------------------------------------------------- #
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_stations() -> pd.DataFrame:
    col = get_json(BASE_STAC)
    url = col["assets"]["ogd-smn_meta_stations.csv"]["href"]
    df = read_csv_bytes(session.get(url, timeout=30).content)

    lat_c = find_col(df, "wgs84", "lat") or find_col(df, "lat")
    lon_c = find_col(df, "wgs84", "lon") or find_col(df, "lon")
    if lat_c is None or lon_c is None:
        raise RuntimeError(f"Colonnes de coordonnées introuvables : {list(df.columns)}")
    alt_c = find_col(df, "height") or find_col(df, "masl")

    out = pd.DataFrame(
        {
            "station_abbr": df["station_abbr"].str.lower(),
            "station_name": df["station_name"],
            "lat": pd.to_numeric(df[lat_c], errors="coerce"),
            "lon": pd.to_numeric(df[lon_c], errors="coerce"),
        }
    )
    out["alt"] = pd.to_numeric(df[alt_c], errors="coerce") if alt_c else np.nan
    return out.dropna(subset=["lat", "lon"]).drop_duplicates("station_abbr")


def rank_stations(stations: pd.DataFrame, lat: float, lon: float, max_alt: float) -> pd.DataFrame:
    s = stations.copy()
    if max_alt is not None and s["alt"].notna().any():
        # on évite les stations de montagne (ex. Säntis) comme "proxy" d'une ville
        s = s[(s["alt"] <= max_alt) | s["alt"].isna()]
    s["dist_km"] = haversine_km(lat, lon, s["lat"].values, s["lon"].values)
    return s.sort_values("dist_km")


# --------------------------------------------------------------------------- #
# Téléchargement des données journalières
# --------------------------------------------------------------------------- #
def download_daily(abbr: str, raw_dir: Path, max_age_h: float) -> pd.DataFrame:
    cache = raw_dir / f"{abbr}_d.csv"
    if cache.exists() and (time.time() - cache.stat().st_mtime) < max_age_h * 3600:
        return pd.read_csv(cache, sep=";")

    item = get_json(f"{BASE_STAC}/items/{abbr.lower()}")
    assets = item.get("assets", {})

    frames = []
    for period in ("historical", "recent"):
        # certains fichiers historiques peuvent être découpés (ex. par décennie)
        keys = sorted(k for k in assets if f"_d_{period}" in k and k.endswith(".csv"))
        for k in keys:
            r = session.get(assets[k]["href"], timeout=120)
            r.raise_for_status()
            frames.append(read_csv_bytes(r.content))
    if not frames:
        raise ValueError(f"Aucun fichier journalier pour la station {abbr}")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("reference_timestamp", keep="last")
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, sep=";", index=False)
    return df


def clean_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Index = date (jour), colonnes = paramètres numériques, calendrier complet."""
    ts = pd.to_datetime(df["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce")
    if ts.isna().all():
        ts = pd.to_datetime(df["reference_timestamp"], dayfirst=True, errors="coerce")
    df = df.assign(date=ts.dt.normalize()).dropna(subset=["date"])

    cols = [c for c in DAILY_VARS if c in df.columns]
    if TARGET_COL not in cols:
        raise ValueError(f"{TARGET_COL} absent du fichier")
    out = df.set_index("date")[cols].apply(pd.to_numeric, errors="coerce").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    # calendrier complet : indispensable pour que shift(k) = k jours
    return out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def build_features(daily: pd.DataFrame, horizon: int, n_lags: int) -> pd.DataFrame:
    """
    La ligne datée t utilise uniquement les données jusqu'à la journée t (complète).
    target = température moyenne du jour t + horizon.
      horizon=1 : jour suivant la dernière journée complète
      horizon=2 : "demain" si la dernière journée complète est hier
    """
    feat = {}
    for col in daily.columns:
        for k in range(n_lags):  # lag0 = journée t elle-même
            feat[f"{col}_lag{k}"] = daily[col].shift(k)
    feat = pd.DataFrame(feat, index=daily.index)

    target_date = daily.index + pd.Timedelta(days=horizon)
    doy = target_date.dayofyear.values  # saisonnalité du jour à prédire
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feat["target_date"] = target_date
    feat["target"] = daily[TARGET_COL].shift(-horizon)
    feat["baseline_persistence"] = daily[TARGET_COL]  # "demain = aujourd'hui"

    for var, suffix in (("tre200dn", "tmin"), ("tre200dx", "tmax")):
        if var in daily.columns:
            feat[f"target_{suffix}"] = daily[var].shift(-horizon)
            feat[f"baseline_persistence_{suffix}"] = daily[var]

    feat.index.name = "date"
    return feat


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=2, help="jours entre la dernière journée complète et la cible")
    ap.add_argument("--lags", type=int, default=7, help="nombre de jours de lags (lag0..lagN-1)")
    ap.add_argument("--since", type=int, default=1991, help="première année conservée")
    ap.add_argument("--max-alt", type=float, default=1000, help="altitude max des stations proxy (m)")
    ap.add_argument("--local-km", type=float, default=5, help="en dessous : station considérée 'locale'")
    ap.add_argument("--max-age-h", type=float, default=12, help="durée de validité du cache (heures)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    raw_dir = args.out / "raw"
    args.out.mkdir(parents=True, exist_ok=True)

    print("Chargement de la liste des stations…")
    stations = load_stations()

    mapping, datasets, latest = [], [], []
    for canton, (city, lat, lon) in CAPITALS.items():
        chosen = None
        for _, st in rank_stations(stations, lat, lon, args.max_alt).head(3).iterrows():
            try:
                daily = clean_daily(download_daily(st["station_abbr"], raw_dir, args.max_age_h))
                chosen = st
                break
            except Exception as e:  # station sans données journalières / sans température
                print(f"  {city}: station {st['station_abbr']} ignorée ({e})")
            time.sleep(0.2)
        if chosen is None:
            print(f"✗ {city} ({canton}) : aucune station exploitable")
            continue

        daily = daily[daily.index.year >= args.since]
        feat = build_features(daily, args.horizon, args.lags)
        meta = {"station_abbr": chosen["station_abbr"], "capital": city, "canton": canton}
        for k, v in meta.items():
            feat.insert(0, k, v)

        # dernière ligne exploitable (pour prédire en production)
        valid_last = feat[feat[f"{TARGET_COL}_lag0"].notna()].tail(1)
        latest.append(valid_last.drop(columns=[c for c in ("target", "target_tmin", "target_tmax") if c in valid_last.columns]))
        datasets.append(feat.dropna(subset=["target"]))

        dist = float(chosen["dist_km"])
        mapping.append(
            {
                **meta,
                "station_name": chosen["station_name"],
                "distance_km": round(dist, 1),
                "altitude_m": chosen["alt"],
                "type": "locale" if dist <= args.local_km else "proxy",
                "n_days": int(daily[TARGET_COL].notna().sum()),
            }
        )
        print(f"✓ {city:<13} ({canton}) -> {chosen['station_abbr']:<4} {dist:5.1f} km")
        time.sleep(0.2)

    if not datasets:
        raise SystemExit("Aucune donnée récupérée.")

    pd.DataFrame(mapping).to_csv(args.out / "capitals_stations.csv", index=False)
    pd.concat(datasets).to_csv(args.out / "dataset.csv.gz", compression="gzip")
    pd.concat(latest).to_csv(args.out / "latest_features.csv")

    print(f"\n{len(mapping)}/{len(CAPITALS)} chefs-lieux traités -> {args.out.resolve()}")
    print(pd.DataFrame(mapping)[["capital", "station_abbr", "distance_km", "type"]].to_string(index=False))
    print("\nSource des données : MeteoSwiss")


if __name__ == "__main__":
    main()
