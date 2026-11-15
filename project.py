import io
import pandas as pd
import requests

BASE_STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn"

# 1. Récupérer les métadonnées (liste des stations et dictionnaire des paramètres)
col_meta = requests.get(BASE_STAC).json()
col_assets = col_meta.get("assets", {})

# Télécharger la table des stations (codes à 3 lettres, noms, cantons, altitudes, coordonnées)
stations_url = col_assets["ogd-smn_meta_stations.csv"]["href"]
df_stations = pd.read_csv(
    io.BytesIO(requests.get(stations_url).content), sep=";", encoding="cp1252"
)
print("Exemple de stations :")
print(df_stations[["station_abbr", "station_name", "station_canton"]].head())

# Télécharger la description des colonnes (ex: tre200s0 = température à 2m)
params_url = col_assets["ogd-smn_meta_parameters.csv"]["href"]
df_params = pd.read_csv(
    io.BytesIO(requests.get(params_url).content), sep=";", encoding="cp1252"
)


# 2. Télécharger les mesures d'une station précise (ex: 'gve' = Genève, 'ber' = Berne)
def get_station_data(station_abbr: str, granularity: str = "t", period: str = "now"):
  """
    granularity : 't' (10 min), 'h' (heure), 'd' (jour), 'm' (mois), 'y' (année)
    period      : 'now' (depuis minuit), 'recent' (année en cours), 'historical' (archives)
    """
  item_url = f"{BASE_STAC}/items/{station_abbr.lower()}"
  r = requests.get(item_url)
  r.raise_for_status()

  assets = r.json().get("assets", {})
  suffix = f"_{granularity}_{period}.csv"
  asset_key = next((k for k in assets if k.endswith(suffix)), None)

  if not asset_key:
    raise ValueError(f"Aucun fichier trouvé pour {suffix}")

  csv_data = requests.get(assets[asset_key]["href"]).content
  return pd.read_csv(io.BytesIO(csv_data), sep=";", encoding="cp1252")


# Exemple : données toutes les 10 minutes depuis minuit pour Genève (gve)
df_gve = get_station_data("gve", granularity="t", period="now")
print("\nDernières mesures pour Genève (gve) :")
print(df_gve[["reference_timestamp", "tre200s0"]])