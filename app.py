"""
App Streamlit : prévision des températures minimale et maximale de demain pour les
chefs-lieux suisses.
 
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
HIST_COLS = {"tre200d0": "mean", "tre200dn": "min", "tre200dx": "max"}
 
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
    cols = [c for c in HIST_COLS if c in daily.columns]
    history = daily[cols].tail(30).rename(columns=HIST_COLS).rename_axis("date").reset_index()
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
st.title("🌡️ Températures de demain – chefs-lieux suisses")
st.caption(
    "Modèles de machine learning (scikit-learn) entraînés sur les mesures journalières de MeteoSwiss. "
    "Projet pédagogique : ce n'est pas une prévision officielle."
)
 
if not MODEL_PATH.exists() or not (DATA_DIR / "capitals_stations.csv").exists():
    st.error(
        "Fichiers manquants. Lance d'abord `python3 build_dataset.py` puis `python3 train.py` "
        "dans ce dossier."
    )
    st.stop()
 
bundle = load_bundle()
if "targets" not in bundle:
    st.error("Ancien format de modèle. Relance `python3 build_dataset.py` puis `python3 train.py`.")
    st.stop()
mapping, static_latest = load_static()
 
horizon = bundle["horizon"]
lags = len([c for c in bundle["feature_cols"] if c.startswith("tre200d0_lag")])
 
live, history, errors = load_live(tuple(mapping["station_abbr"]), horizon, lags)
 
# données fraîches si dispo, sinon dernier fichier local (marqué comme tel)
live_ok = set(live["station_abbr"]) if not live.empty else set()
parts = []
if not live.empty:
    live = live.merge(mapping[["station_abbr", "capital", "canton"]], on="station_abbr")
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
    mapping[["station_abbr", "station_name", "distance_km", "type"]], on="station_abbr"
)
 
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
warm, cold = pred.loc[pred["tmax_C"].idxmax()], pred.loc[pred["tmin_C"].idxmin()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Minimum moyen", f"{pred['tmin_C'].mean():.1f} °C")
c2.metric("Maximum moyen", f"{pred['tmax_C'].mean():.1f} °C")
c3.metric(f"Max le plus élevé : {warm['capital']}", f"{warm['tmax_C']:.1f} °C")
c4.metric(f"Min le plus bas : {cold['capital']}", f"{cold['tmin_C']:.1f} °C")
 
# ----- carte + tableau -----
coords = pd.DataFrame([{"canton": k, "lat": v[1], "lon": v[2]} for k, v in bd.CAPITALS.items()])
m = pred.merge(coords, on="canton")
shown = st.radio("Température affichée sur la carte", ["Maximum", "Moyenne", "Minimum"], horizontal=True)
col = {"Maximum": "tmax_C", "Moyenne": "prediction_C", "Minimum": "tmin_C"}[shown]
lo, hi = m[col].min(), m[col].max()
m["color"] = m[col].apply(lambda t: temp_color(t, lo, hi))
m["label"] = m.apply(lambda r: f"min {r['tmin_C']:.1f} °C · max {r['tmax_C']:.1f} °C", axis=1)
 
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
            "target_date": "Pour le",
            "tmin_C": "Min (°C)",
            "prediction_C": "Moy (°C)",
            "tmax_C": "Max (°C)",
            "err_min_C": "± Min",
            "err_max_C": "± Max",
        }
    )
    table["Pour le"] = table["Pour le"].dt.strftime("%d.%m")
    st.dataframe(
        table[["Chef-lieu", "Canton", "Pour le", "Min (°C)", "Max (°C)", "Moy (°C)", "± Min", "± Max"]],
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
    f"**{city}** – prévision pour le {row['target_date']:%d.%m.%Y} : "
    f"minimum **{row['tmin_C']:.1f} °C** (± {row['err_min_C']:.1f}), "
    f"maximum **{row['tmax_C']:.1f} °C** (± {row['err_max_C']:.1f}), "
    f"moyenne {row['prediction_C']:.1f} °C. Basé sur la {kind}. "
    f"Dernière journée complète utilisée : {row['last_data_date']:%d.%m.%Y}."
)
st.caption("« ± » = erreur quadratique moyenne (RMSE) du modèle sur la période de test pour cette station.")
 
if not history.empty and row["station_abbr"] in set(history["station_abbr"]):
    h = history[history["station_abbr"] == row["station_abbr"]].set_index("date")
    if {"min", "max"} <= set(h.columns) and h[["min", "max"]].dropna().shape[0] > 0:
        obs = h[["min", "max"]].rename(columns={"min": "Min observée (°C)", "max": "Max observée (°C)"})
        last = h[["min", "max"]].dropna().iloc[-1]
        t = row["target_date"]
        fc = pd.DataFrame(
            {
                "Min prévue (°C)": {last.name: last["min"], t: row["tmin_C"]},
                "Max prévue (°C)": {last.name: last["max"], t: row["tmax_C"]},
            }
        )
        st.line_chart(obs.join(fc, how="outer"))
 
# ----- infos modèle -----
with st.expander("À propos des modèles"):
    st.write(
        f"Un modèle HistGradientBoostingRegressor par cible, horizon de {horizon} jour(s) après la dernière "
        f"journée complète. Données d'entraînement jusqu'au {bundle['data_until']}. "
        "Scores sur la période de test (MAE et RMSE en °C ; « gain » = amélioration de la MAE par rapport "
        "à la persistance) :"
    )
    tabs = st.tabs(["Minimum", "Maximum", "Moyenne"])
    for tab, key in zip(tabs, ["min", "max", "mean"]):
        with tab:
            st.dataframe(pd.DataFrame(bundle["targets"][key]["test_metrics"]).T.round(2))
    st.write(
        "Les chefs-lieux sans station MeteoSwiss proche sont représentés par la station la plus proche "
        "(« proxy »). Les modèles sont réentraînés manuellement : relance `train.py` de temps en temps."
    )
 
st.divider()
st.caption("Source des données : MeteoSwiss, données ouvertes (OGD) – stations automatiques SwissMetNet.")
 