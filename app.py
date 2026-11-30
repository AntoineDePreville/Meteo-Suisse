"""
App Streamlit : prévision de la température de demain pour les chefs-lieux suisses.

Prérequis (dans le même dossier) :
  build_dataset.py, train.py
  data/capitals_stations.csv, data/latest_features.csv   (produits par build_dataset.py)
  models/model.joblib                                     (produit par train.py)

Lancer en local :  streamlit run app.py
Source des données : MeteoSwiss (Office fédéral de météorologie et de climatologie).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

import build_dataset as bd
from train import predict_latest

ROOT = Path(__file__).parent
DATA_DIR, MODEL_PATH = ROOT / "data", ROOT / "models" / "model.joblib"

st.set_page_config(page_title="Météo J+1 – chefs-lieux suisses", page_icon="🌡️", layout="wide")


# --------------------------------------------------------------------------- #
# Chargement des fichiers statiques
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_static():
    mapping = pd.read_csv(DATA_DIR / "capitals_stations.csv")
    latest = pd.read_csv(DATA_DIR / "latest_features.csv", parse_dates=["date", "target_date"])
    return mapping, latest


# --------------------------------------------------------------------------- #
# Données fraîches (fichiers "recent" de MeteoSwiss, mis à jour chaque jour à 12h UTC)
# --------------------------------------------------------------------------- #
def _fetch_one(abbr: str, horizon: int, lags: int):
    item = bd.get_json(f"{bd.BASE_STAC}/items/{abbr.lower()}")
    assets = item.get("assets", {})

    def grab(period: str, last_only: bool = False):
        keys = sorted(k for k in assets if f"_d_{period}" in k and k.endswith(".csv"))
        keys = keys[-1:] if last_only else keys
        frames = []
        for k in keys:
            r = bd.session.get(assets[k]["href"], timeout=60)
            r.raise_for_status()
            frames.append(bd.read_csv_bytes(r.content))
        return frames

    frames = grab("recent")
    daily = bd.clean_daily(pd.concat(frames)) if frames else None
    if daily is None or len(daily) < lags + 5:
        # début d'année : on complète avec la fin des archives
        frames = grab("historical", last_only=True) + frames
        raw = pd.concat(frames).drop_duplicates("reference_timestamp", keep="last")
        daily = bd.clean_daily(raw)

    daily = daily.tail(90)
    feat = bd.build_features(daily, horizon, lags)
    row = feat[feat["tre200d0_lag0"].notna()].tail(1)
    if row.empty:
        raise ValueError("pas de journée complète récente")
    history = daily[bd.TARGET_COL].tail(30).rename("temp").rename_axis("date").reset_index()
    return row.reset_index(), history


@st.cache_data(ttl=3600, show_spinner="Téléchargement des données MeteoSwiss…")
def load_live(stations: tuple, horizon: int, lags: int):
    rows, hists, errors = [], [], {}

    def work(abbr):
        try:
            return abbr, _fetch_one(abbr, horizon, lags), None
        except Exception as e:  # réseau, station sans données, etc.
            return abbr, None, str(e)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for abbr, res, err in pool.map(work, stations):
            if err:
                errors[abbr] = err
                continue
            row, hist = res
            row["station_abbr"] = abbr
            hist["station_abbr"] = abbr
            rows.append(row)
            hists.append(hist)

    live = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    history = pd.concat(hists, ignore_index=True) if hists else pd.DataFrame()
    return live, history, errors


def temp_color(t: float, lo: float, hi: float):
    """Bleu (froid) -> rouge (chaud)."""
    x = 0.5 if hi == lo else float(np.clip((t - lo) / (hi - lo), 0, 1))
    return [int(255 * x), int(80 * (1 - abs(2 * x - 1))), int(255 * (1 - x)), 190]


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
st.title("🌡️ Température de demain – chefs-lieux suisses")
st.caption(
    "Modèle de machine learning (scikit-learn) entraîné sur les mesures journalières de MeteoSwiss. "
    "Projet pédagogique : ce n'est pas une prévision officielle."
)

if not MODEL_PATH.exists() or not (DATA_DIR / "capitals_stations.csv").exists():
    st.error(
        "Fichiers manquants. Lance d'abord `python3 build_dataset.py` puis `python3 train.py` "
        "dans ce dossier."
    )
    st.stop()

bundle = load_bundle()
mapping, static_latest = load_static()

# horizon et nombre de lags déduits des fichiers d'entraînement
horizon = int((static_latest["target_date"] - static_latest["date"]).dt.days.iloc[0])
lags = len([c for c in bundle["feature_cols"] if c.startswith("tre200d0_lag")])

live, history, errors = load_live(tuple(mapping["station_abbr"]), horizon, lags)

# données fraîches si dispo, sinon dernier fichier local (marqué comme tel)
live_ok = set(live["station_abbr"]) if not live.empty else set()
parts = []
if not live.empty:
    meta = mapping[["station_abbr", "capital", "canton"]]
    live = live.merge(meta, on="station_abbr")
    for c in bundle["feature_cols"]:
        if c not in live.columns:
            live[c] = np.nan
    live["source"] = "MeteoSwiss (en direct)"
    parts.append(live)
fallback = static_latest[~static_latest["station_abbr"].isin(live_ok)].copy()
if not fallback.empty:
    fallback["source"] = "fichier local"
    parts.append(fallback)

latest = pd.concat(parts, ignore_index=True)
pred = predict_latest(bundle, latest).merge(
    latest[["station_abbr", "source"]], on="station_abbr"
).merge(mapping[["station_abbr", "station_name", "distance_km", "type"]], on="station_abbr")

if errors and not live_ok:
    st.warning("Impossible de joindre MeteoSwiss : affichage des dernières données enregistrées localement.")
elif errors:
    st.warning(f"Données en direct indisponibles pour : {', '.join(sorted(errors))} (fichier local utilisé).")

tomorrow = datetime.now(ZoneInfo("Europe/Zurich")).date() + timedelta(days=1)
off = pred[pred["target_date"].dt.date != tomorrow]
if len(off):
    d = off["target_date"].dt.date.min()
    st.info(
        f"La prévision porte sur le **{d:%d.%m.%Y}** et non sur demain pour certaines stations : "
        "MeteoSwiss publie les journées complètes une fois par jour (vers 12h UTC)."
    )

# ----- résumé -----
warm, cold = pred.loc[pred["prediction_C"].idxmax()], pred.loc[pred["prediction_C"].idxmin()]
c1, c2, c3 = st.columns(3)
c1.metric("Moyenne des chefs-lieux", f"{pred['prediction_C'].mean():.1f} °C")
c2.metric(f"Plus chaud : {warm['capital']}", f"{warm['prediction_C']:.1f} °C")
c3.metric(f"Plus froid : {cold['capital']}", f"{cold['prediction_C']:.1f} °C")

# ----- carte + tableau -----
coords = pd.DataFrame(
    [{"canton": k, "lat": v[1], "lon": v[2]} for k, v in bd.CAPITALS.items()]
)
m = pred.merge(coords, on="canton")
lo, hi = m["prediction_C"].min(), m["prediction_C"].max()
m["color"] = m["prediction_C"].apply(lambda t: temp_color(t, lo, hi))
m["label"] = m["prediction_C"].map(lambda t: f"{t:.1f} °C")

left, right = st.columns([3, 2])
with left:
    st.subheader("Carte")
    st.pydeck_chart(
        pdk.Deck(
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=m[["capital", "canton", "lat", "lon", "color", "label"]],
                    get_position="[lon, lat]",
                    get_fill_color="color",
                    get_radius=7000,
                    pickable=True,
                )
            ],
            initial_view_state=pdk.ViewState(latitude=46.8, longitude=8.2, zoom=6.2),
            tooltip={"text": "{capital} ({canton})\n{label}"},
        )
    )
    st.caption("Bleu = plus froid, rouge = plus chaud (échelle relative aux chefs-lieux affichés).")

with right:
    st.subheader("Prévisions")
    table = pred.rename(
        columns={
            "capital": "Chef-lieu",
            "canton": "Canton",
            "prediction_C": "Prévision (°C)",
            "persistence_C": "Dernier jour (°C)",
            "typical_error_C": "± erreur typique",
            "target_date": "Pour le",
        }
    )
    table["Pour le"] = table["Pour le"].dt.strftime("%d.%m")
    st.dataframe(
        table[["Chef-lieu", "Canton", "Pour le", "Prévision (°C)", "Dernier jour (°C)", "± erreur typique"]],
        hide_index=True,
    )

# ----- détail d'un chef-lieu -----
st.subheader("Détail")
city = st.selectbox("Chef-lieu", pred["capital"])
row = pred[pred["capital"] == city].iloc[0]
kind = (
    "station locale"
    if row["type"] == "locale"
    else f"station proxy : {row['station_name']}, à {row['distance_km']:.0f} km"
)
st.write(
    f"**{city}** – prévision pour le {row['target_date']:%d.%m.%Y} : **{row['prediction_C']:.1f} °C** "
    f"(± {row['typical_error_C']:.1f} °C typiquement). Basé sur la {kind}. "
    f"Dernière journée complète utilisée : {row['last_data_date']:%d.%m.%Y}."
)

if not history.empty and row["station_abbr"] in set(history["station_abbr"]):
    h = history[history["station_abbr"] == row["station_abbr"]].set_index("date")["temp"]
    obs = h.rename("Observé (°C)").to_frame()
    fc = pd.Series(
        {h.dropna().index[-1]: h.dropna().iloc[-1], row["target_date"]: row["prediction_C"]},
        name="Prévision (°C)",
    ).to_frame()
    st.line_chart(obs.join(fc, how="outer"))

# ----- infos modèle -----
with st.expander("À propos du modèle"):
    tm = pd.DataFrame(bundle["test_metrics"]).T.round(2)
    st.write(
        f"Modèle : HistGradientBoostingRegressor, horizon de {horizon} jour(s) après la dernière journée "
        f"complète. Données d'entraînement jusqu'au {bundle['data_until']}. "
        "Scores sur la période de test (MAE et RMSE en °C) :"
    )
    st.dataframe(tm)
    st.write(
        "Les chefs-lieux sans station MeteoSwiss proche sont représentés par la station la plus proche "
        "(« proxy »). Les modèles sont réentraînés manuellement : relance `train.py` de temps en temps."
    )

st.divider()
st.caption("Source des données : MeteoSwiss, données ouvertes (OGD) – stations automatiques SwissMetNet.")
