from __future__ import annotations

import json
import math
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium


FAVICON_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0%25' stop-color='%236B5B53'/>"
    "<stop offset='100%25' stop-color='%2333424A'/>"
    "</linearGradient></defs>"
    "<rect width='64' height='64' rx='12' fill='url(%23g)'/>"
    "<path d='M32 12 L48 44 L40 44 L32 28 L24 44 L16 44 Z' fill='white'/>"
    "<circle cx='32' cy='50' r='3' fill='white'/>"
    "</svg>"
)

st.set_page_config(
    page_title="Airbnb NYC Predictor | Larissa Fouejo",
    page_icon=FAVICON_SVG,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Application professionnelle de prédiction du type de logement Airbnb à New York — Larissa Fouejo, 2026."
    },
)


APP_DIR = Path(__file__).resolve().parent
SEARCH_ROOTS = [
    APP_DIR,
    APP_DIR / "models",
    APP_DIR / "data",
    APP_DIR.parent,
    APP_DIR.parent / "models",
    APP_DIR.parent / "data",
]


def locate_file(filename: str) -> Path:
    for root in SEARCH_ROOTS:
        candidate = root / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Fichier introuvable : {filename}")


MODEL_PATH = locate_file("model_final.pkl")
PREPROCESSOR_PATH = locate_file("preprocessor.pkl")
LABEL_ENCODER_PATH = locate_file("label_encoder.pkl")
META_PATH = locate_file("meta.json")
DATA_PATH = locate_file("nyc_air_bnb.csv")
STORAGE_DIR = APP_DIR / "data_storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
USER_HISTORY_PATH = STORAGE_DIR / "user_predictions.csv"


IMAGES = {
    "hero": "https://sspark.genspark.ai/cfimages?u1=HBOnq5nL1yKPzXDBHWsjDbuPhnqlkxeuVUjXmCiRhXIUI0ixsj6q7Qm9dOEq2ktvX%2BSBURoPxKyhOXLuurxvZR4AKKPCwJ9IWRrzcSEd%2FVxNNxLdmsaWW3tqqfiFjVVH50pbwiNOATQ7p2tArCgQJUQ0SX7H%2BQUECstr30waXEXDrbRgM53M%2FYqblEG9Tg%3D%3D&u2=k8EucI1UYT7MV7rr&width=2560",
    "hero_alt": "https://sspark.genspark.ai/cfimages?u1=i35ftVQhuzmai0ugWL7gTRtLMLi7Aet%2F1CTAuh%2BUrvPnZkRg2yJ7VxYxpHvMTtqbaqEvOZLU%2F1GfgmD5MVzt7xOXkcQdfHu5hhJGObDAVynfmmh8JvvPKtS55vqECWEuKubCHiVp668IYk0rLHiHZRA3tnvnIjjQTeEKlRN5jyiCJZPWygryDvUH%2BByJzNqZDVbv5jYCe%2B3JprBy&u2=Jo6zgQHQDyN0kV9j&width=2560",
    "entire_home": "https://sspark.genspark.ai/cfimages?u1=CHzoDtaavXHP0IILiwlokoshW0cfSwt7wSDSw51RnxiSUROjvuK02F%2B%2B%2FK1rIXqmaBYnTJH2OLI4VYBRIs3s6xigA8kcX0S4CriZchIW%2BIUiIi1ekuykzLsdgmc%3D&u2=iSbpf81mZ%2Bn0fhWE&width=2560",
    "private_room": "https://sspark.genspark.ai/cfimages?u1=H0mNK0di2s%2BrdmJF5JJFRSVodNmjQgy%2FQ6C7f2o8J9n48D9qJVJcFZ5n%2BK6gVUxphwUV8LCdm7MugS1WCA6Ev1lz2fmjZBy%2Bbpr2lC7%2FPw7Q8g1TF%2BFk7b4nrMuqNBo53NIO4IuvpwRwxu99udlu39OaO%2B230v%2BeePL8aTGdPnueUPlDf4I%3D&u2=Ssp1XT%2F5HKwrM6c5&width=2560",
    "shared_room": "https://sspark.genspark.ai/cfimages?u1=3wASeusHRvddHOCxJID2ABWq7K3f1d28%2FzGiR3js3vieGLer7J4ym%2BfNL%2BpN9DJ38LJmoomZQT9W1C40QbPmDX%2F2dRttNWXkUZGe4Oh7Omjp8576HhXPfg%3D%3D&u2=LzGYxoKQgF%2F4MxvG&width=2560",
    "brownstone": "https://sspark.genspark.ai/cfimages?u1=oOw4LnC2lF51pWMGZIf%2Bmgf6G7KdgHUZKB0Sf9zqwwSJ3HYs5D6222EZ%2BdnkoVwBeODd4I8HbC3r%2BmI4WjsVctbs%2F%2FDi0Ke%2BpoznGA%3D%3D&u2=c1FLLDp27Cf5IPKl&width=2560",
    "nyc_map": "https://sspark.genspark.ai/cfimages?u1=IgvDkzCKYAMhAj5CNv8yITz9e90WxdUGSQsBe0zMTQuzeu%2BOHl2SaVCUm8Ry9o9IpG5MPDx5gov30Xp8VjB5Xnhws2RTvkRbtSpUAFz2yTGJxOFEF1BYFq6P1WTOoRR4Xtg%3D&u2=Lx%2Bneq77NOO728pI&width=2560",
    # Illustrations maison, cohérentes avec le contenu réel de la section Guide
    # (schémas générés localement — plus de dépendance à des photos génériques).
    "ml_pipeline": str(APP_DIR / "classification_diagram.png"),
    "data_analysis": str(APP_DIR / "class_imbalance.png"),
    "nyc_skyline": "https://images.unsplash.com/photo-1496442226666-8d4d0e62e6e9?auto=format&fit=crop&w=1600&q=80",
    "model_training": "https://images.unsplash.com/photo-1526628953301-3e589a6a8b74?auto=format&fit=crop&w=1600&q=80",
}

PALETTE = {
    "bg": "#F3EFE8",
    "surface": "#FFFFFF",
    "ink": "#1F2933",
    "muted": "#6B7280",
    "accent": "#6B5B53",
    "line": "#D9D1C7",
    "type_entire": "#33424A",
    "type_private": "#7B6B5E",
    "type_shared": "#C9B9A8",
}

ROOM_TYPE_INFO = {
    "Entire home/apt": {
        "image": IMAGES["entire_home"],
        "tone": PALETTE["type_entire"],
        "positioning": "segment premium",
        "description": "Logement complet, dominant dans le marché new-yorkais et fortement représenté à Manhattan.",
    },
    "Private room": {
        "image": IMAGES["private_room"],
        "tone": PALETTE["type_private"],
        "positioning": "segment intermédiaire",
        "description": "Chambre privée à forte logique de volume, compétitive sur le prix et très présente à Brooklyn et dans le Queens.",
    },
    "Shared room": {
        "image": IMAGES["shared_room"],
        "tone": PALETTE["type_shared"],
        "positioning": "segment de niche",
        "description": "Segment minoritaire, plus sensible au prix, à la rotation élevée et aux séjours minimum très courts.",
    },
}

PLOT_COLORS = {
    "Entire home/apt": PALETTE["type_entire"],
    "Private room": PALETTE["type_private"],
    "Shared room": PALETTE["type_shared"],
}


@dataclass
class ModelProfile:
    algorithm: str
    calibration: str
    threshold_shared_room: float
    n_features_after_encoding: int
    numeric_features: List[str]
    categorical_features: List[str]
    top_features: pd.DataFrame
    params: Dict[str, object]
    classes: List[str]


@st.cache_resource(show_spinner=False)
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    with open(META_PATH, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return preprocessor, model, label_encoder, meta


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")
    return df


try:
    preprocessor, model, label_encoder, meta = load_artifacts()
    df_full = load_dataset()
except Exception as exc:
    st.error(f"Impossible de charger les fichiers du projet : {exc}")
    st.stop()


FEATURES_NUM = meta["features_num"]
FEATURES_CAT = meta["features_cat"]
CLASSES = meta["classes"]
TOP_NEIGHBOURHOODS = meta["top_neighbourhoods"]
IDX_SHARED = int(meta["idx_shared_room"])
SEUIL_SHARED = float(meta["seuil_shared_room"])
BOROUGHS = sorted(df_full["neighbourhood_group"].dropna().unique().tolist())


@st.cache_data(show_spinner=False)
def build_market_profile(df: pd.DataFrame) -> Dict[str, object]:
    trimmed = df[df["price"].between(1, df["price"].quantile(0.99))].copy()
    summary = {
        "rows": int(len(df)),
        "hosts": int(df["host_id"].nunique()),
        "boroughs": int(df["neighbourhood_group"].nunique()),
        "neighbourhoods": int(df["neighbourhood"].nunique()),
        "median_price": float(df["price"].median()),
        "mean_price": float(df["price"].mean()),
        "p90_price": float(df["price"].quantile(0.90)),
    }
    room_share = (df["room_type"].value_counts(normalize=True) * 100).round(2)
    borough_room_mix = pd.crosstab(df["neighbourhood_group"], df["room_type"], normalize="index") * 100
    borough_room_counts = pd.crosstab(df["neighbourhood_group"], df["room_type"])
    borough_price = (
        df.groupby("neighbourhood_group")["price"]
        .agg(median="median", mean="mean", listings="count")
        .round(2)
        .sort_values("median", ascending=False)
        .reset_index()
    )
    type_price = (
        df.groupby("room_type")["price"]
        .agg(median="median", mean="mean", listings="count")
        .round(2)
        .reset_index()
    )
    top_neighbourhoods_volume = (
        df.groupby("neighbourhood")
        .agg(listings=("id", "count"), median_price=("price", "median"))
        .sort_values("listings", ascending=False)
        .head(15)
        .reset_index()
    )
    top_neighbourhoods_price = (
        df.groupby("neighbourhood")
        .agg(listings=("id", "count"), median_price=("price", "median"), mean_price=("price", "mean"))
        .query("listings >= 50")
        .sort_values("median_price", ascending=False)
        .head(15)
        .round(2)
        .reset_index()
    )
    availability_band = pd.cut(
        df["availability_365"],
        bins=[-1, 30, 90, 180, 270, 365],
        labels=["0-30", "31-90", "91-180", "181-270", "271-365"],
    )
    availability_mix = pd.crosstab(availability_band, df["room_type"], normalize="index") * 100
    review_stats = (
        df.groupby("room_type")[["number_of_reviews", "reviews_per_month", "minimum_nights", "availability_365"]]
        .median()
        .round(2)
        .reset_index()
    )
    numeric_cols = [
        "latitude",
        "longitude",
        "price",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    ]
    correlation = df[numeric_cols].corr(numeric_only=True).round(3)
    host_activity = df["host_id"].value_counts().rename_axis("host_id").reset_index(name="listings")
    top_1pct_hosts = max(1, math.ceil(len(host_activity) * 0.01))
    concentration_share = round(host_activity.head(top_1pct_hosts)["listings"].sum() / len(df) * 100, 2)
    return {
        "summary": summary,
        "trimmed": trimmed,
        "room_share": room_share,
        "borough_room_mix": borough_room_mix.round(2),
        "borough_room_counts": borough_room_counts,
        "borough_price": borough_price,
        "type_price": type_price,
        "top_neighbourhoods_volume": top_neighbourhoods_volume,
        "top_neighbourhoods_price": top_neighbourhoods_price,
        "availability_mix": availability_mix.round(2),
        "review_stats": review_stats,
        "correlation": correlation,
        "host_activity": host_activity,
        "host_concentration_share": concentration_share,
    }


def extract_model_profile() -> ModelProfile:
    estimator = getattr(model, "estimator", None) or getattr(model, "base_estimator", None) or model
    algorithm = type(estimator).__name__.replace("Classifier", "")
    calibration = getattr(model, "method", "non précisée")
    params = {}
    if hasattr(estimator, "get_params"):
        raw = estimator.get_params()
        params = {
            key: raw.get(key)
            for key in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "objective", "eval_metric", "random_state"]
            if key in raw
        }
    feature_names = []
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = FEATURES_NUM + FEATURES_CAT
    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(model, "calibrated_classifiers_"):
        values = []
        for fitted in model.calibrated_classifiers_:
            base = getattr(fitted, "estimator", None) or getattr(fitted, "base_estimator", None)
            if base is not None and hasattr(base, "feature_importances_"):
                values.append(base.feature_importances_)
        if values:
            importances = np.mean(values, axis=0)
    if importances is None:
        importances = np.repeat(1 / len(feature_names), len(feature_names))
    top_features = (
        pd.DataFrame({"Variable": feature_names[: len(importances)], "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    return ModelProfile(
        algorithm=algorithm,
        calibration=str(calibration),
        threshold_shared_room=SEUIL_SHARED,
        n_features_after_encoding=len(feature_names),
        numeric_features=FEATURES_NUM,
        categorical_features=FEATURES_CAT,
        top_features=top_features,
        params=params,
        classes=list(label_encoder.classes_),
    )


MARKET = build_market_profile(df_full)
MODEL_PROFILE = extract_model_profile()


def inject_seo_and_favicon():
    description = (
        "Airbnb NYC Predictor : application de data science professionnelle pour analyser le marché locatif"
        "de New York, cartographier les 48 895 annonces, comparer les prix par borough et prédire le type "
        "de logement (Entire home/apt, Private room, Shared room) via un modèle de Machine Learning calibré."
    )
    keywords = (
        "Airbnb, New York, NYC, Machine Learning, Data Science, Streamlit, prédiction, "
        "classification, XGBoost, calibration, Manhattan, Brooklyn, Queens, Bronx, Staten Island, "
        "marché locatif, analyse exploratoire, Larissa Fouejo"
    )
    icon_svg = urllib.parse.quote(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
        "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
        "<stop offset='0%' stop-color='#6B5B53'/>"
        "<stop offset='100%' stop-color='#33424A'/>"
        "</linearGradient></defs>"
        "<rect width='64' height='64' rx='12' fill='url(#g)'/>"
        "<path d='M32 12 L48 44 L40 44 L32 28 L24 44 L16 44 Z' fill='white'/>"
        "<circle cx='32' cy='50' r='3' fill='white'/>"
        "</svg>"
    )
    script = f"""
    <script>
      const doc = window.parent.document;
      const upsertMeta = (selector, attr, key, value) => {{
        let node = doc.head.querySelector(selector);
        if (!node) {{
          node = doc.createElement('meta');
          node.setAttribute(attr, key);
          doc.head.appendChild(node);
        }}
        node.setAttribute('content', value);
      }};
      doc.title = 'Airbnb NYC Predictor | Larissa Fouejo';
      upsertMeta('meta[name=\"description\"]', 'name', 'description', `{description}`);
      upsertMeta('meta[name=\"keywords\"]', 'name', 'keywords', `{keywords}`);
      upsertMeta('meta[name=\"author\"]', 'name', 'author', 'Larissa Fouejo');
      upsertMeta('meta[name=\"robots\"]', 'name', 'robots', 'index, follow');
      upsertMeta('meta[name=\"theme-color\"]', 'name', 'theme-color', '#6B5B53');
      upsertMeta('meta[name=\"viewport\"]', 'name', 'viewport', 'width=device-width, initial-scale=1, shrink-to-fit=no');
      upsertMeta('meta[property=\"og:title\"]', 'property', 'og:title', 'Airbnb NYC Predictor \u2014 Larissa Fouejo');
      upsertMeta('meta[property=\"og:description\"]', 'property', 'og:description', `{description}`);
      upsertMeta('meta[property=\"og:type\"]', 'property', 'og:type', 'website');
      upsertMeta('meta[property=\"og:site_name\"]', 'property', 'og:site_name', 'Airbnb NYC Predictor');
      upsertMeta('meta[property=\"og:locale\"]', 'property', 'og:locale', 'fr_FR');
      upsertMeta('meta[name=\"twitter:card\"]', 'name', 'twitter:card', 'summary_large_image');
      upsertMeta('meta[name=\"twitter:title\"]', 'name', 'twitter:title', 'Airbnb NYC Predictor');
      upsertMeta('meta[name=\"twitter:description\"]', 'name', 'twitter:description', `{description}`);
      upsertMeta('meta[name=\"twitter:creator\"]', 'name', 'twitter:creator', '@LarissaFouejo');
      doc.documentElement.setAttribute('lang', 'fr');
      const iconHref = 'data:image/svg+xml,{icon_svg}';
      doc.head.querySelectorAll('link[rel=\"icon\"], link[rel=\"shortcut icon\"], link[rel=\"apple-touch-icon\"]').forEach(n => n.remove());
      ['icon', 'shortcut icon', 'apple-touch-icon'].forEach(rel => {{
        const link = doc.createElement('link');
        link.rel = rel;
        link.type = 'image/svg+xml';
        link.href = iconHref;
        doc.head.appendChild(link);
      }});
      const ld = {{
        \"@context\": \"https://schema.org\",
        \"@type\": \"WebApplication\",
        \"name\": \"Airbnb NYC Predictor\",
        \"description\": `{description}`,
        \"applicationCategory\": \"DataAnalysisApplication\",
        \"operatingSystem\": \"Web\",
        \"author\": {{ \"@type\": \"Person\", \"name\": \"Larissa Fouejo\" }},
        \"inLanguage\": \"fr-FR\"
      }};
      let ldNode = doc.getElementById('ld-json-airbnb');
      if (!ldNode) {{
        ldNode = doc.createElement('script');
        ldNode.type = 'application/ld+json';
        ldNode.id = 'ld-json-airbnb';
        doc.head.appendChild(ldNode);
      }}
      ldNode.textContent = JSON.stringify(ld);
    </script>
    """
    components.html(script, height=0)


def inject_global_styles():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');
        :root {{
            --bg: {PALETTE['bg']};
            --surface: {PALETTE['surface']};
            --ink: {PALETTE['ink']};
            --muted: {PALETTE['muted']};
            --accent: {PALETTE['accent']};
            --accent-hover: #4A3D36;
            --line: {PALETTE['line']};
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
            --shadow-sm: 0 1px 2px rgba(31,41,51,.04), 0 2px 6px rgba(31,41,51,.05);
            --shadow-md: 0 4px 14px rgba(31,41,51,.08);
        }}
        
        #MainMenu, footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: transparent !important; box-shadow: none !important;
        }}
        header[data-testid="stHeader"] [data-testid="stToolbar"] {{ visibility: hidden; }}
        header[data-testid="stHeader"] svg {{ color: var(--ink) !important; fill: var(--ink) !important; }}
        [data-testid="stSidebarCollapsedControl"] {{ visibility: visible !important; opacity: 1 !important; }}

        html, body, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }}
        .stApp {{ background: var(--bg); color: var(--ink); overflow-x: hidden; }}
        /* Sélecteurs legacy + modernes pour couvrir les différentes versions de
           Streamlit : le contenu à droite de la sidebar doit toujours occuper
           toute la largeur qui lui est dédiée. */
        .main .block-container,
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stMain"] .block-container {{
            max-width: none !important; width: 100% !important;
            padding: 1.2rem .9rem 2.4rem .9rem !important; margin: 0 !important;
        }}
        section[data-testid="stSidebar"] {{ background: #EFE8DE; border-right: 1px solid var(--line); }}
        section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
        h1, h2, h3, h4, h5, p, li, span, label, div {{ color: var(--ink); }}
        a {{ color: var(--accent); }}
        a:hover {{ color: var(--accent-hover); }}

        /* Sidebar */
        .sidebar-brand {{ margin-bottom: 1rem; }}
        .sidebar-kicker {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-bottom: .55rem; }}
        .sidebar-title {{ font-size: 1.35rem; line-height: 1.15; font-weight: 700; margin-bottom: .45rem; color: var(--ink); }}
        .sidebar-text {{ font-size: .9rem; line-height: 1.55; color: var(--muted); margin-bottom: 1rem; text-align: justify; }}
        .sidebar-panel {{ background: rgba(255,255,255,.78); border: 1px solid var(--line); border-radius: var(--radius-md); padding: .95rem 1rem; margin: .9rem 0 1rem 0; }}
        .sidebar-footer {{ margin-top: 1.1rem; padding-top: .9rem; border-top: 1px solid var(--line); font-size: .82rem; line-height: 1.6; color: var(--muted); }}
        .sidebar-footer a {{ color: var(--ink) !important; text-decoration: none; border-bottom: 1px solid var(--line); }}

        /* Formulaires */
        .stRadio > label, .stSelectbox label, .stNumberInput label, .stSlider label,
        .stFileUploader label, .stMultiSelect label, .stTextInput label, .stTextArea label {{
            font-weight: 600 !important; color: var(--ink) !important;
        }}
        .stRadio [role="radiogroup"] label {{ border: 1px solid transparent; border-radius: var(--radius-sm); padding: .45rem .55rem; margin-bottom: .2rem; }}
        .stRadio [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.7); border-color: var(--line); }}
        .stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] > div, .stTextArea textarea {{
            border-radius: var(--radius-sm) !important; border-color: var(--line) !important;
        }}

        /* Multiselect tags — meilleure lisibilité */
        .stMultiSelect [data-baseweb="tag"] {{
            background: var(--accent) !important; border-radius: var(--radius-sm) !important;
            border: 1px solid var(--accent) !important;
        }}
        .stMultiSelect [data-baseweb="tag"] span, .stMultiSelect [data-baseweb="tag"] div {{
            color: #FFFFFF !important;
        }}
        .stMultiSelect [data-baseweb="tag"] svg {{ fill: #FFFFFF !important; color: #FFFFFF !important; }}

        /* Slider */
        .stSlider [data-baseweb="slider"] div[role="slider"] {{ background: var(--accent) !important; border-color: var(--accent) !important; }}
        .stSlider [data-baseweb="slider"] > div > div > div {{ background: var(--accent) !important; }}

        .page-shell {{ display: grid; gap: 1.1rem; }}

        /* ===== HERO SECTION — plein écran, sans encadré ===== */
        .hero {{
            position: relative; overflow: hidden;
            min-height: 100vh;
            border-radius: 0; border: none; box-shadow: none;
            margin: -1.2rem -0.9rem 1.8rem -0.9rem;
        }}
        .hero-media {{
            position: absolute; inset: 0; background-size: cover; background-position: center;
            filter: saturate(.85) contrast(.95) brightness(.42);
        }}
        .hero-overlay {{
            position: absolute; inset: 0;
            background:
              radial-gradient(ellipse at center, rgba(31,41,51,.35) 0%, rgba(31,41,51,.72) 70%, rgba(31,41,51,.85) 100%),
              linear-gradient(180deg, rgba(31,41,51,.55) 0%, rgba(31,41,51,.75) 100%);
        }}
        .hero-content {{
            position: relative; z-index: 2; padding: 3rem 2rem;
            max-width: 980px; margin: 0 auto;
            display: flex; flex-direction: column; align-items: center;
            text-align: center;
        }}
        .hero-kicker {{
            display: inline-block;
            font-size: .75rem; text-transform: uppercase; letter-spacing: .22em;
            color: #FFFFFF; margin-bottom: 1.2rem;
            padding: .35rem .9rem; background: rgba(255,255,255,.12);
            border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
        }}
        .hero-title {{
            font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
            font-size: 3rem; line-height: 1.14; font-weight: 800;
            color: #FFFFFF !important; letter-spacing: -.01em;
            margin: 0 0 1rem 0; max-width: 880px;
            text-shadow: none;
        }}
        .hero-title strong {{ color: #FFFFFF !important; }}
        .hero-text {{
            color: #F5F1EA !important; font-size: 1.05rem; line-height: 1.75;
            max-width: 780px; text-align: justify;
            text-shadow: 0 1px 4px rgba(0,0,0,.55);
        }}
        .hero-strip {{
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .9rem; margin-top: 1.8rem; width: 100%; max-width: 900px;
        }}
        .hero-stat {{
            background: rgba(255,255,255,.14); backdrop-filter: blur(6px);
            border: 1px solid rgba(255,255,255,.24); border-radius: var(--radius-md);
            padding: .95rem 1rem; min-height: 92px;
            display: flex; flex-direction: column; justify-content: center; align-items: center;
            text-align: center;
        }}
        .hero-stat strong {{ display: block; color: #FFFFFF !important; font-size: 1.4rem; margin-bottom: .25rem; font-weight: 700; }}
        .hero-stat span {{ color: #F0EBE3 !important; font-size: .82rem; line-height: 1.45; }}

        /* Page headers */
        .page-header {{ margin-bottom: .8rem; }}
        .page-kicker {{ font-size: .76rem; text-transform: uppercase; letter-spacing: .16em; color: var(--muted); margin-bottom: .4rem; }}
        .page-title {{ font-family: 'Playfair Display', 'Georgia', serif; font-size: 2.1rem; letter-spacing: -.01em; margin: 0 0 .45rem 0; font-weight: 700; color: var(--ink); }}
        .page-text {{ color: var(--muted); line-height: 1.7; max-width: 960px; text-align: justify; }}

        /* Grilles */
        .grid-4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; }}
        .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }}
        .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }}

        /* Cartes plates */
        .flat-card {{
            background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--radius-md); padding: 1.1rem 1.15rem;
            height: 100%; display: flex; flex-direction: column;
            box-shadow: var(--shadow-sm);
            transition: transform .15s ease, box-shadow .15s ease;
        }}
        .flat-card:hover {{ transform: translateY(-2px); box-shadow: var(--shadow-md); }}
        .stat-label {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .14em; color: var(--muted); margin-bottom: .55rem; }}
        .stat-value {{ font-size: 1.9rem; font-weight: 700; line-height: 1.1; margin-bottom: .4rem; color: var(--ink); word-break: break-word; overflow-wrap: anywhere; }}
        .stat-note {{ color: var(--muted); font-size: .86rem; line-height: 1.55; }}

        .section-title {{ font-size: 1.16rem; font-weight: 700; margin: .5rem 0 .75rem 0; color: var(--ink); }}
        .section-note {{ color: var(--muted); line-height: 1.7; margin: 0 0 .7rem 0; text-align: justify; }}

        /* Cartes segments */
        .segment-card {{
            background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--radius-lg); overflow: hidden; height: 100%;
            display: flex; flex-direction: column; box-shadow: var(--shadow-sm);
        }}
        .segment-image {{ height: 200px; background-size: cover; background-position: center; }}
        .segment-body {{ padding: 1.1rem 1.15rem; display: flex; flex-direction: column; flex: 1; }}
        .segment-title {{ font-size: 1.18rem; font-weight: 700; margin-bottom: .5rem; color: var(--ink); }}
        .segment-copy {{ color: var(--muted); line-height: 1.6; font-size: .92rem; margin-bottom: .5rem; flex: 1; text-align: justify; }}
        .segment-band {{ margin-top: .8rem; padding-top: .75rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .88rem; line-height: 1.6; }}
        .segment-band strong {{ color: var(--ink); }}

        .surface-block {{
            background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--radius-lg); padding: 1.15rem 1.2rem;
            box-shadow: var(--shadow-sm);
        }}
        .table-caption {{ font-size: .88rem; color: var(--muted); margin-bottom: .65rem; }}

        /* ===== Conteneurs bordés natifs Streamlit (remplace les blocs HTML
           fragmentés sur plusieurs appels st.markdown, source des textes qui
           se retrouvaient hors de leur carte) ===== */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{
            background: var(--surface) !important;
            border: 1px solid var(--line) !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: var(--shadow-sm);
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--surface);
            border: 1px solid var(--line) !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: var(--shadow-sm);
        }}

        /* Résultat prédiction */
        .result-card {{
            background: linear-gradient(135deg, #FFFFFF 0%, #FAF6EF 100%);
            border: 1px solid var(--line); border-radius: var(--radius-lg);
            padding: 1.4rem 1.5rem; box-shadow: var(--shadow-md);
        }}
        .result-tag {{ font-size: .76rem; text-transform: uppercase; letter-spacing: .16em; color: var(--muted); margin-bottom: .5rem; }}
        .result-class {{ font-family: 'Playfair Display', serif; font-size: 2.3rem; font-weight: 700; line-height: 1.1; margin-bottom: .4rem; color: var(--ink); }}
        .result-confidence {{ font-size: 1rem; color: var(--muted); line-height: 1.6; }}
        .result-confidence strong {{ color: var(--ink); }}

        .explain-list {{ margin: .4rem 0 0 0; padding-left: 1.15rem; }}
        .explain-list li {{ line-height: 1.75; color: var(--ink); margin-bottom: .3rem; }}

        /* ===== BOUTONS — hover parfaitement lisible ===== */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
            width: 100%; border-radius: var(--radius-sm);
            border: 1px solid var(--accent) !important;
            background: var(--accent) !important; color: #FFFFFF !important;
            padding: .75rem 1rem; font-weight: 600 !important;
            box-shadow: var(--shadow-sm);
            transition: all .18s ease;
        }}
        .stButton > button *, .stDownloadButton > button *, .stFormSubmitButton > button * {{
            color: #FFFFFF !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
            border-color: var(--accent-hover) !important;
            background: var(--accent-hover) !important;
            color: #FFFFFF !important;
            box-shadow: var(--shadow-md);
            transform: translateY(-1px);
        }}
        .stButton > button:hover *, .stDownloadButton > button:hover *, .stFormSubmitButton > button:hover * {{
            color: #FFFFFF !important;
        }}
        .stButton > button:focus, .stDownloadButton > button:focus, .stFormSubmitButton > button:focus {{
            outline: 2px solid rgba(107,91,83,.35); outline-offset: 2px;
            color: #FFFFFF !important;
        }}
        .stButton > button:active, .stDownloadButton > button:active, .stFormSubmitButton > button:active {{
            background: #33424A !important; color: #FFFFFF !important; border-color: #33424A !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 1px solid var(--line); padding-bottom: .3rem; }}
        .stTabs [data-baseweb="tab"] {{
            background: rgba(255,255,255,.65); border: 1px solid var(--line);
            border-radius: var(--radius-sm); padding: .55rem .95rem; color: var(--ink);
            font-weight: 500;
        }}
        .stTabs [data-baseweb="tab"]:hover {{ background: var(--surface); }}
        .stTabs [aria-selected="true"] {{ background: var(--accent) !important; color: #FFFFFF !important; border-color: var(--accent) !important; }}
        .stTabs [aria-selected="true"] * {{ color: #FFFFFF !important; }}

        /* DataFrames */
        .stDataFrame {{ border-radius: var(--radius-sm); overflow: hidden; border: 1px solid var(--line); }}

        /* Alerts */
        div[data-testid="stAlert"] {{ border-radius: var(--radius-sm); }}

        /* Footer global */
        .footer-global {{
            margin-top: 1.4rem; background: rgba(255,255,255,.7);
            border: 1px solid var(--line); border-radius: var(--radius-lg);
            padding: 1.15rem 1.25rem; color: var(--muted); line-height: 1.75;
        }}
        .footer-global strong {{ color: var(--ink); }}
        .footer-global a {{ color: var(--ink); text-decoration: none; border-bottom: 1px solid var(--line); }}
        .footer-global a:hover {{ border-bottom-color: var(--accent); color: var(--accent); }}

        .pipeline-step {{
            display: flex; align-items: flex-start; gap: .9rem;
            padding: .8rem .9rem; border: 1px solid var(--line);
            border-radius: var(--radius-md); background: #FAF6EF;
            margin-bottom: .55rem;
        }}
        .pipeline-step .num {{
            flex-shrink: 0; width: 32px; height: 32px; border-radius: 50%;
            background: var(--accent); color: #FFFFFF; display: flex;
            align-items: center; justify-content: center; font-weight: 700; font-size: .95rem;
        }}
        .pipeline-step .content strong {{ display: block; color: var(--ink); margin-bottom: .15rem; }}
        .pipeline-step .content span {{ color: var(--muted); font-size: .9rem; line-height: 1.55; }}

        .kpi-inline {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .6rem; }}
        .kpi-inline span {{
            display: inline-flex; padding: .35rem .75rem;
            background: #EFE8DE; border-radius: 999px;
            font-size: .82rem; color: var(--ink); border: 1px solid var(--line);
        }}

        /* Responsive */
        @media (max-width: 1200px) {{
            .hero-title {{ font-size: 2.6rem; }}
        }}
        @media (max-width: 1100px) {{
            .grid-4, .hero-strip {{ grid-template-columns: repeat(2, 1fr); }}
            .grid-3 {{ grid-template-columns: repeat(2, 1fr); }}
        }}
        @media (max-width: 900px) {{
            .hero {{ min-height: 100vh; }}
            .hero-content {{ padding: 2.2rem 1.3rem; }}
            .hero-title {{ font-size: 2.2rem; }}
            .hero-text {{ font-size: .98rem; }}
            .page-title {{ font-size: 1.7rem; }}
            .result-class {{ font-size: 1.9rem; }}
        }}
        @media (max-width: 760px) {{
            .main .block-container {{ padding: 1rem .85rem 2rem .85rem; }}
            .grid-4, .grid-3, .grid-2, .hero-strip {{ grid-template-columns: 1fr; }}
            .hero {{ min-height: 100vh; margin: -1rem -0.85rem 1.6rem -0.85rem; }}
            .hero-title {{ font-size: 1.85rem; line-height: 1.2; }}
            .hero-kicker {{ font-size: .68rem; letter-spacing: .16em; }}
            .hero-content {{ padding: 2rem 1.1rem; }}
            .stat-value {{ font-size: 1.65rem; }}
            .page-title {{ font-size: 1.5rem; }}
            .result-class {{ font-size: 1.65rem; }}
            .segment-image {{ height: 170px; }}
        }}
        @media (max-width: 460px) {{
            .hero-title {{ font-size: 1.55rem; }}
            .stat-value {{ font-size: 1.45rem; }}
            .hero-stat strong {{ font-size: 1.15rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, kicker: str = ""):
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{kicker}</div>
            <h1 class="page-title">{title}</h1>
            <div class="page-text">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label: str, value: str, note: str = ""):
    st.markdown(
        f"""
        <div class="flat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_segment_card(name: str, count: int, share: float):
    info = ROOM_TYPE_INFO[name]
    st.markdown(
        f"""
        <div class="segment-card">
            <div class="segment-image" style="background-image:url('{info['image']}');"></div>
            <div class="segment-body">
                <div class="segment-title">{name}</div>
                <div class="segment-copy">{info['description']}</div>
                <div class="segment-band">
                    <strong>{count:,}</strong> annonces · {share:.1f}% du marché<br>
                    Positionnement : {info['positioning']}
                </div>
            </div>
        </div>
        """.replace("{count:,}", f"{count:,}".replace(",", " ")),
        unsafe_allow_html=True,
    )


def apply_plot_style(fig, height: int = 380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(color=PALETTE["ink"], family="Inter, Segoe UI, Arial, sans-serif"),
        margin=dict(l=20, r=20, t=28, b=20),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ECE7DE", linecolor="#D9D1C7")
    fig.update_yaxes(showgrid=True, gridcolor="#ECE7DE", linecolor="#D9D1C7")
    return fig


def predict_with_threshold(df_input: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X = preprocessor.transform(df_input[FEATURES_NUM + FEATURES_CAT])
    proba = model.predict_proba(X)
    y_pred = np.argmax(proba, axis=1)
    forced_shared = proba[:, IDX_SHARED] >= SEUIL_SHARED
    y_pred[forced_shared] = IDX_SHARED
    return y_pred, proba


def save_user_prediction(row: Dict[str, object]):
    payload = dict(row)
    payload["timestamp"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    out = pd.DataFrame([payload])
    if USER_HISTORY_PATH.exists():
        out.to_csv(USER_HISTORY_PATH, mode="a", header=False, index=False)
    else:
        out.to_csv(USER_HISTORY_PATH, index=False)
    # Le fichier vient de changer sur disque : on invalide le cache de lecture
    # pour que l'historique affiché reflète immédiatement la nouvelle prédiction,
    # y compris pour les autres sessions ouvertes en parallèle.
    load_user_history.clear()


@st.cache_data(show_spinner=False)
def load_user_history() -> pd.DataFrame:
    # STORAGE_DIR (data_storage/) est un dossier persistant sur le disque de
    # l'application : tant que l'instance déployée n'est pas recréée à neuf
    # (redéploiement, nouveau conteneur), ce fichier survit à la fermeture du
    # navigateur et reste disponible d'une session à l'autre.
    if USER_HISTORY_PATH.exists():
        return pd.read_csv(USER_HISTORY_PATH)
    return pd.DataFrame()


def build_local_benchmark(borough: str, room_type: str) -> Dict[str, float]:
    subset = df_full[(df_full["neighbourhood_group"] == borough) & (df_full["room_type"] == room_type)]
    if subset.empty:
        subset = df_full[df_full["room_type"] == room_type]
    return {
        "median_price": float(subset["price"].median()),
        "median_reviews": float(subset["number_of_reviews"].median()),
        "median_availability": float(subset["availability_365"].median()),
    }


def build_prediction_commentary(input_row: pd.Series, predicted_class: str) -> List[str]:
    comments = []
    borough = input_row["neighbourhood_group"]
    price = float(input_row["price"])
    minimum_nights = float(input_row["minimum_nights"])
    host_count = float(input_row["calculated_host_listings_count"])
    availability = float(input_row["availability_365"])
    borough_median = float(df_full[df_full["neighbourhood_group"] == borough]["price"].median())
    if price >= borough_median * 1.25:
        comments.append("Le niveau de prix est supérieur à la médiane du borough, ce qui oriente vers un positionnement plus privatif.")
    elif price <= max(30, borough_median * 0.65):
        comments.append("Le niveau de prix est nettement inférieur à la médiane locale, ce qui renforce l'hypothèse d'une offre économique ou partagée.")
    if borough == "Manhattan":
        comments.append("La localisation à Manhattan favorise historiquement les logements entiers et les segments à plus forte valeur.")
    elif borough in ["Brooklyn", "Queens"]:
        comments.append("Le borough sélectionné présente une forte présence de chambres privées, avec une logique de marché très concurrentielle.")
    if minimum_nights <= 1:
        comments.append("Une durée minimale très courte traduit une logique de rotation rapide, fréquente sur les segments accessibles.")
    elif minimum_nights >= 3:
        comments.append("Une durée minimale plus élevée rapproche l'annonce d'un usage plus structuré et mieux filtré.")
    if host_count >= 5:
        comments.append("Le nombre d'annonces gérées par l'hôte rapproche le profil d'une exploitation plus professionnelle.")
    if availability >= 200:
        comments.append("Une disponibilité annuelle élevée renforce la lecture d'une activité régulière, souvent mieux standardisée.")
    if not comments:
        comments.append(f"Les variables fournies dessinent un profil cohérent avec la classe prédite : {predicted_class}.")
    return comments[:4]


inject_seo_and_favicon()
inject_global_styles()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-kicker">Airbnb NYC Predictor</div>
            <div class="sidebar-title">Analyse du marché et prédiction du type de logement</div>
            <div class="sidebar-text">
                Application de travail conçue pour étudier le marché Airbnb de New York,
                interpréter les signaux métier et produire des prédictions lisibles.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sidebar-panel">
            <div style="font-size:.78rem; text-transform:uppercase; letter-spacing:.14em; color:{PALETTE['muted']}; margin-bottom:.45rem;">Modèle en production</div>
            <div style="font-weight:700; margin-bottom:.25rem;">{MODEL_PROFILE.algorithm} calibré</div>
            <div style="color:{PALETTE['muted']}; line-height:1.6; font-size:.9rem;">
                Calibration : {MODEL_PROFILE.calibration}<br>
                Variables numériques : {len(FEATURES_NUM)}<br>
                Variables catégorielles : {len(FEATURES_CAT)}<br>
                Dimension finale : {MODEL_PROFILE.n_features_after_encoding} features
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "Accueil",
            "Analyses exploratoires",
            "Carte interactive",
            "Prédiction unitaire",
            "Prédiction par lot",
            "Lecture métier",
            "Historique des consultations",
            "Guide & À propos",
        ],
    )

    st.markdown(
        """
        <div class="sidebar-footer">
            <div style="font-weight:600; color:#1F2933;">Droits d'auteur</div>
            <div>© 2026 Larissa Fouejo</div>
            <div><a href="https://github.com/larrissafoue" target="_blank">github.com/larrissafoue</a></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_accueil():
    summary = MARKET["summary"]
    rows_fmt = f"{summary['rows']:,}".replace(",", "\u202f")
    hosts_fmt = f"{summary['hosts']:,}".replace(",", "\u202f")
    hero_html = f"""
        <div class="hero">
            <div class="hero-media" style="background-image:url('{IMAGES['hero']}');"></div>
            <div class="hero-overlay"></div>
            <div class="hero-content">
                <div class="hero-kicker">Data Science appliquée au marché locatif new-yorkais</div>
                <div class="hero-title" role="heading" aria-level="1" style="color:#FFFFFF !important;">Prédire le type de logement Airbnb à New York grâce au Machine Learning</div>
                <div class="hero-text">
                    Une application web prédictive de Machine Learning, conçue pour analyser le marché Airbnb
                    de New York, cartographier ses cinq boroughs et anticiper le type de logement le plus probable
                    — Entire home/apt, Private room ou Shared room — à partir d'un modèle calibré et interprétable,
                    pensé pour la lecture métier autant que pour la décision opérationnelle par les professionnels du secteur.
                </div>
                <div class="hero-strip">
                    <div class="hero-stat"><strong>{rows_fmt}</strong><span>annonces exploitées dans la base de référence</span></div>
                    <div class="hero-stat"><strong>{hosts_fmt}</strong><span>hôtes distincts observés dans ce marché Airbnb de NYC</span></div>
                    <div class="hero-stat"><strong>{summary['boroughs']}</strong><span>boroughs et {summary['neighbourhoods']} quartiers couverts a New York</span></div>
                    <div class="hero-stat"><strong>{summary['median_price']:.0f} $</strong><span>prix médian d'une nuit dans l'Etat de New York</span></div>
                </div>
            </div>
        </div>
        """
    st.markdown(hero_html, unsafe_allow_html=True)

    page_header(
        "Vue d'ensemble",
        "Le tableau d'accueil synthétise la structure du marché, le positionnement prix et les principaux segments du modèle. Toute la page est pensée pour garder les textes dans leur zone, avec une hiérarchie claire et des composants plats.",
        "Ouverture du projet",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Prix moyen", f"{summary['mean_price']:.0f} $", "La moyenne reste sensible aux annonces très haut de gamme.")
    with c2:
        render_stat_card("Prix médian", f"{summary['median_price']:.0f} $", "Référence plus robuste pour juger le cœur du marché.")
    with c3:
        render_stat_card("Neuvième décile", f"{summary['p90_price']:.0f} $", "Au-delà de ce seuil, on entre dans le haut du marché.")
    with c4:
        render_stat_card("Concentration hôtes", f"{MARKET['host_concentration_share']:.1f} %", "Part des annonces détenues par le top 1 % des hôtes les plus actifs.")

    st.markdown('<div class="section-title">Les trois segments suivis par le modèle</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    shares = MARKET["room_share"]
    counts = df_full["room_type"].value_counts()
    with a:
        render_segment_card("Entire home/apt", int(counts["Entire home/apt"]), float(shares["Entire home/apt"]))
    with b:
        render_segment_card("Private room", int(counts["Private room"]), float(shares["Private room"]))
    with c:
        render_segment_card("Shared room", int(counts["Shared room"]), float(shares["Shared room"]))

    left, right = st.columns([1.25, 1])
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Lecture rapide du marché</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="section-note">
                    Le marché est dominé par <strong>Entire home/apt</strong> ({shares['Entire home/apt']:.2f} %), suivi de <strong>Private room</strong> ({shares['Private room']:.2f} %).
                    Le segment <strong>Shared room</strong> reste marginal ({shares['Shared room']:.2f} %), ce qui explique le recours à un rééquilibrage dans l'entraînement.
                    Manhattan porte la médiane de prix la plus élevée à <strong>{float(MARKET['borough_price'].iloc[0]['median']):.0f} $</strong>, alors que Brooklyn et Queens structurent un marché plus large et plus diversifié.
                </div>
                """,
                unsafe_allow_html=True,
            )
            top_b = MARKET["borough_price"].copy()
            fig = px.bar(
                top_b,
                x="median",
                y="neighbourhood_group",
                orientation="h",
                text="median",
                color="neighbourhood_group",
                color_discrete_sequence=[PALETTE["accent"]] * len(top_b),
            )
            fig.update_traces(texttemplate="%{text:.0f} $", textposition="outside")
            apply_plot_style(fig, 320)
            fig.update_yaxes(autorange="reversed", title="")
            fig.update_xaxes(title="Prix médian par nuit")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Quartiers les plus présents</div>', unsafe_allow_html=True)
            top_vol = MARKET["top_neighbourhoods_volume"].head(8)
            for _, row in top_vol.iterrows():
                st.markdown(
                    f"<div style='display:flex; justify-content:space-between; gap:1rem; padding:.55rem 0; border-bottom:1px solid {PALETTE['line']};'><span>{row['neighbourhood']}</span><span style='color:{PALETTE['muted']};'>{int(row['listings']):,} annonces</span></div>".replace(
                        f"{int(row['listings']):,}", f"{int(row['listings']):,}".replace(",", " ")
                    ),
                    unsafe_allow_html=True,
                )
            st.markdown(
                "<div class='section-note' style='margin-top:.85rem;'>Chaque quartier est classé par volume d'annonces actives, pour repérer d'un coup d'œil les zones les plus denses du marché.</div>",
                unsafe_allow_html=True,
            )


def page_analyses():
    page_header(
        "Analyses exploratoires approfondies",
        "Cette section pousse l'analyse plus loin : structure de la cible, morphologie des prix, tensions territoriales, disponibilité annuelle, activité des hôtes et corrélations numériques. Les graphiques privilégient la lecture et la comparaison, sans effets visuels inutiles.",
        "Analyse descriptive",
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Structure du marché",
        "Prix",
        "Territoires",
        "Disponibilité et activité",
        "Corrélations",
    ])

    with tab1:
        c1, c2 = st.columns([1.05, 1])
        with c1:
            room_share = MARKET["room_share"].rename_axis("room_type").reset_index(name="share")
            fig = px.pie(
                room_share,
                names="room_type",
                values="share",
                color="room_type",
                color_discrete_map=PLOT_COLORS,
                hole=0.58,
            )
            fig.update_traces(textinfo="label+percent", marker=dict(line=dict(color="white", width=2)))
            apply_plot_style(fig, 360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown('<div class="section-title">Lecture de la variable cible</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="section-note">
                        La base contient une légère bipolarisation entre <strong>Entire home/apt</strong> ({MARKET['room_share']['Entire home/apt']:.2f} %) et <strong>Private room</strong> ({MARKET['room_share']['Private room']:.2f} %).
                        <strong>Shared room</strong> ne représente que {MARKET['room_share']['Shared room']:.2f} % du corpus, ce qui fragilise naturellement le rappel de cette classe si l'on ne corrige pas le déséquilibre.
                    </div>
                    <ul class="explain-list">
                        <li>Rééquilibrage de la classe minoritaire avant entraînement.</li>
                        <li>Calibration isotonique pour rendre les probabilités plus exploitables.</li>
                        <li>Seuil spécifique sur la classe Shared room pour ne pas l'effacer du signal final.</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown('<div class="section-title">Mix produit par borough</div>', unsafe_allow_html=True)
            borough_mix = MARKET["borough_room_mix"].reset_index().melt(id_vars="neighbourhood_group", var_name="room_type", value_name="share")
            fig = px.bar(
                borough_mix,
                x="neighbourhood_group",
                y="share",
                color="room_type",
                barmode="stack",
                color_discrete_map=PLOT_COLORS,
                text_auto=".1f",
            )
            apply_plot_style(fig, 380)
            fig.update_xaxes(title="")
            fig.update_yaxes(title="Part du borough (%)")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                MARKET["trimmed"],
                x="price",
                color="room_type",
                nbins=60,
                opacity=0.72,
                barmode="overlay",
                color_discrete_map=PLOT_COLORS,
            )
            apply_plot_style(fig, 360)
            fig.update_xaxes(title="Prix par nuit")
            fig.update_yaxes(title="Volume d'annonces")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.box(
                MARKET["trimmed"],
                x="room_type",
                y="price",
                color="room_type",
                color_discrete_map=PLOT_COLORS,
            )
            apply_plot_style(fig, 360)
            fig.update_xaxes(title="")
            fig.update_yaxes(title="Prix par nuit")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        d1, d2 = st.columns([1.05, 1])
        with d1:
            with st.container(border=True):
                st.markdown('<div class="section-title">Prix médians par segment</div>', unsafe_allow_html=True)
                type_price = MARKET["type_price"]
                fig = px.bar(
                    type_price,
                    x="room_type",
                    y="median",
                    text="median",
                    color="room_type",
                    color_discrete_map=PLOT_COLORS,
                )
                fig.update_traces(texttemplate="%{text:.0f} $", textposition="outside")
                apply_plot_style(fig, 320)
                fig.update_xaxes(title="")
                fig.update_yaxes(title="Prix médian")
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        with d2:
            with st.container(border=True):
                st.markdown('<div class="section-title">Quartiers premium avec au moins 50 annonces</div>', unsafe_allow_html=True)
                st.dataframe(MARKET["top_neighbourhoods_price"], use_container_width=True, height=320)

    with tab3:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            top_geo = MARKET["top_neighbourhoods_volume"].head(15)
            fig = px.bar(
                top_geo,
                x="listings",
                y="neighbourhood",
                orientation="h",
                color="listings",
                color_continuous_scale=[[0, "#EFE8DE"], [1, PALETTE["accent"]]],
            )
            apply_plot_style(fig, 430)
            fig.update_yaxes(autorange="reversed", title="")
            fig.update_xaxes(title="Nombre d'annonces")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown('<div class="section-title">Lecture territoriale</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="section-note">
                        Les quartiers à plus forte volumétrie structurent le cœur opérationnel du marché. Williamsburg, Bedford-Stuyvesant et Harlem concentrent un volume élevé, tandis que la zone premium s'exprime davantage dans Tribeca, NoHo, Flatiron District, Midtown ou Financial District.
                    </div>
                    <div class="section-note">
                        On observe un contraste clair entre <strong>Manhattan</strong>, où le prix médian atteint {float(MARKET['borough_price'].query("neighbourhood_group == 'Manhattan'")['median'].iloc[0]):.0f} $, et <strong>Bronx</strong>, où il descend à {float(MARKET['borough_price'].query("neighbourhood_group == 'Bronx'")['median'].iloc[0]):.0f} $.
                        Cet écart nourrit naturellement la séparation entre segments privés, entiers et partagés.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(IMAGES["hero_alt"], use_container_width=True)

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            avail = MARKET["availability_mix"].reset_index().melt(id_vars="availability_365", var_name="room_type", value_name="share")
            fig = px.bar(
                avail,
                x="availability_365",
                y="share",
                color="room_type",
                barmode="stack",
                color_discrete_map=PLOT_COLORS,
            )
            apply_plot_style(fig, 360)
            fig.update_xaxes(title="Tranches de disponibilité annuelle")
            fig.update_yaxes(title="Part de la tranche (%)")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            review = MARKET["review_stats"].melt(id_vars="room_type", var_name="metric", value_name="value")
            fig = px.bar(
                review,
                x="metric",
                y="value",
                color="room_type",
                barmode="group",
                color_discrete_map=PLOT_COLORS,
            )
            apply_plot_style(fig, 360)
            fig.update_xaxes(title="")
            fig.update_yaxes(title="Médiane observée")
            st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True):
            st.markdown("<div class=\"section-title\">Ce que disent les rythmes d'activité</div>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="section-note">
                    Les chambres partagées combinent une disponibilité médiane plus élevée et une durée minimale plus courte. Les logements entiers, eux, tolèrent mieux une montée en prix, avec un niveau de disponibilité qui traduit souvent une gestion plus structurée. Les chambres privées occupent un espace intermédiaire, proche du marché de volume.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(MARKET["review_stats"], use_container_width=True, height=220)

    with tab5:
        c1, c2 = st.columns([1.05, 1])
        with c1:
            corr = MARKET["correlation"]
            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale=[(0, "#C9B9A8"), (0.5, "#FFFFFF"), (1, "#33424A")],
                zmin=-1,
                zmax=1,
            )
            apply_plot_style(fig, 470)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown('<div class="section-title">Points de lecture</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <ul class="explain-list">
                        <li><strong>number_of_reviews</strong> et <strong>reviews_per_month</strong> portent un signal de popularité lié, mais non identique.</li>
                        <li><strong>availability_365</strong> reste faiblement corrélée au prix ; elle apporte donc une information utile au modèle.</li>
                        <li><strong>minimum_nights</strong> se relie modérément à la disponibilité et à la structure d'exploitation.</li>
                        <li><strong>price</strong> n'est pas expliqué par une seule variable ; l'intérêt du modèle provient justement de ses relations non linéaires.</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )


def page_carte():
    page_header(
        "Carte interactive du marché",
        "La carte sert à confronter la prédiction au territoire. Les filtres ont été resserrés autour de l'usage réel : borough, segment, niveau de prix et densité d'affichage.",
        "Lecture spatiale",
    )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        boroughs = st.multiselect("Boroughs", BOROUGHS, default=BOROUGHS)
    with f2:
        types = st.multiselect("Types de logement", CLASSES, default=CLASSES)
    with f3:
        price_range = st.slider("Prix par nuit", min_value=0, max_value=1000, value=(40, 350), step=10)
    with f4:
        max_points = st.select_slider(
            "Volume affiché",
            options=[500, 1000, 1500, 2000, 3000, 5000],
            value=1500,
        )

    map_df = df_full[
        (df_full["neighbourhood_group"].isin(boroughs))
        & (df_full["room_type"].isin(types))
        & (df_full["price"].between(price_range[0], price_range[1]))
    ].copy()

    if map_df.empty:
        st.warning("Aucune annonce ne correspond aux filtres sélectionnés.")
        return

    sample = map_df.dropna(subset=["latitude", "longitude"]).sample(n=min(max_points, len(map_df)), random_state=42)
    mode = st.radio("Mode d'affichage", ["Marqueurs", "Densité"], horizontal=True)

    with st.spinner("Construction de la carte interactive..."):
        fmap = folium.Map(location=[40.72, -73.98], zoom_start=11, tiles="CartoDB positron")
        if mode == "Marqueurs":
            cluster = MarkerCluster().add_to(fmap)
            for _, row in sample.iterrows():
                color = PLOT_COLORS.get(row["room_type"], PALETTE["accent"])
                popup = folium.Popup(
                    f"<div style='min-width:220px;font-family:Arial,sans-serif;line-height:1.6;'>"
                    f"<strong>{row['room_type']}</strong><br>"
                    f"{row['neighbourhood']} · {row['neighbourhood_group']}<br>"
                    f"Prix : {row['price']} $ / nuit<br>"
                    f"Nuits minimum : {row['minimum_nights']}<br>"
                    f"Avis : {row['number_of_reviews']}<br>"
                    f"Disponibilité : {row['availability_365']} jours"
                    f"</div>",
                    max_width=280,
                )
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=5,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.75,
                    weight=1,
                    popup=popup,
                ).add_to(cluster)
        else:
            HeatMap(sample[["latitude", "longitude"]].values.tolist(), radius=13, blur=18, min_opacity=0.35).add_to(fmap)

        try:
            st_folium(fmap, use_container_width=True, height=620, returned_objects=[], key="carte_marche_nyc")
        except Exception as exc:
            st.error(
                "La carte interactive n'a pas pu s'afficher. Vérifiez que le paquet "
                f"'streamlit-folium' est bien installé sur le déploiement ({exc})."
            )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Annonces filtrées", f"{len(map_df):,}".replace(",", " "), "Base avant échantillonnage cartographique.")
    with c2:
        render_stat_card("Prix moyen", f"{map_df['price'].mean():.0f} $", "Sur le périmètre actuellement affiché.")
    with c3:
        render_stat_card("Prix médian", f"{map_df['price'].median():.0f} $", "Repère robuste sur le périmètre filtré.")
    with c4:
        render_stat_card("Avis moyens", f"{map_df['number_of_reviews'].mean():.1f}", "Niveau moyen d'historique client.")


def page_prediction_unitaire():
    page_header(
        "Prédiction unitaire",
        "Le formulaire a été simplifié pour une lecture directe. Le résultat combine classe prédite, distribution probabiliste, mise en perspective locale et commentaires métier sur les variables les plus structurantes.",
        "Simulation d'annonce",
    )

    with st.form("prediction_form"):
        s1, s2, s3 = st.columns(3)
        with s1:
            borough = st.selectbox("Borough", BOROUGHS, index=BOROUGHS.index("Manhattan") if "Manhattan" in BOROUGHS else 0)
        available_neighbourhoods = (
            df_full.loc[df_full["neighbourhood_group"] == borough, "neighbourhood"].value_counts().head(35).index.tolist()
        )
        with s2:
            neighbourhood = st.selectbox("Quartier", available_neighbourhoods + ["Autre"])
        if neighbourhood != "Autre":
            local_geo = df_full[df_full["neighbourhood"] == neighbourhood]
            default_lat = float(local_geo["latitude"].median())
            default_lon = float(local_geo["longitude"].median())
        else:
            default_lat, default_lon = 40.72, -73.98
        with s3:
            price = st.number_input("Prix par nuit", min_value=0, max_value=10000, value=150, step=5)

        s4, s5, s6 = st.columns(3)
        with s4:
            latitude = st.number_input("Latitude", min_value=40.40, max_value=41.00, value=default_lat, format="%.5f")
        with s5:
            longitude = st.number_input("Longitude", min_value=-74.30, max_value=-73.70, value=default_lon, format="%.5f")
        with s6:
            minimum_nights = st.number_input("Nuits minimum", min_value=1, max_value=365, value=2, step=1)

        s7, s8, s9 = st.columns(3)
        with s7:
            number_of_reviews = st.number_input("Nombre d'avis", min_value=0, value=12, step=1)
        with s8:
            reviews_per_month = st.number_input("Avis par mois", min_value=0.0, max_value=100.0, value=1.2, step=0.1, format="%.2f")
        with s9:
            calculated_host_listings_count = st.number_input("Annonces gérées par l'hôte", min_value=1, value=1, step=1)

        availability_365 = st.slider("Disponibilité sur 365 jours", min_value=0, max_value=365, value=160, step=5)
        submitted = st.form_submit_button("Calculer la prédiction")

    if not submitted:
        with st.container(border=True):
            st.markdown('<div class="section-title">Comment utiliser cette simulation</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="section-note">
                    Renseignez les caractéristiques de l'annonce dans le formulaire ci-dessus puis lancez le calcul.
                    Le modèle renverra la classe la plus probable, la distribution complète des probabilités,
                    une comparaison avec la médiane locale du borough choisi, une lecture métier des variables
                    les plus structurantes et un rappel cartographique du voisinage immédiat.
                </div>
                <ul class="explain-list">
                    <li><strong>Prix par nuit</strong> : positionner l'offre par rapport à la médiane du borough.</li>
                    <li><strong>Nuits minimum</strong> : signale une logique de rotation courte ou d'usage plus filtré.</li>
                    <li><strong>Disponibilité sur 365 jours</strong> : traduit une gestion opérationnelle plus ou moins structurée.</li>
                    <li><strong>Annonces gérées par l'hôte</strong> : distingue les hôtes occasionnels des exploitations professionnelles.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )
        return

    input_df = pd.DataFrame([
        {
            "latitude": latitude,
            "longitude": longitude,
            "price": price,
            "minimum_nights": minimum_nights,
            "number_of_reviews": number_of_reviews,
            "reviews_per_month": reviews_per_month,
            "calculated_host_listings_count": calculated_host_listings_count,
            "availability_365": availability_365,
            "neighbourhood_group": borough,
            "neighbourhood": neighbourhood if neighbourhood in TOP_NEIGHBOURHOODS else "Autre",
        }
    ])

    y_pred, proba = predict_with_threshold(input_df)
    predicted_class = label_encoder.inverse_transform(y_pred)[0]
    pred_conf = float(proba[0][y_pred[0]] * 100)
    benchmark = build_local_benchmark(borough, predicted_class)
    commentary = build_prediction_commentary(input_df.iloc[0], predicted_class)

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-tag">Résultat du modèle</div>
            <div class="result-class">{predicted_class}</div>
            <div class="result-confidence">Confiance estimée : <strong>{pred_conf:.1f} %</strong> · Prix médian local pour cette classe : <strong>{benchmark["median_price"]:.0f} $</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.05, 1])
    with c1:
        proba_df = pd.DataFrame({"Classe": CLASSES, "Probabilité": np.round(proba[0] * 100, 2)})
        fig = px.bar(
            proba_df.sort_values("Probabilité"),
            x="Probabilité",
            y="Classe",
            orientation="h",
            color="Classe",
            text="Probabilité",
            color_discrete_map=PLOT_COLORS,
        )
        fig.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
        apply_plot_style(fig, 300)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.image(ROOM_TYPE_INFO[predicted_class]["image"], use_container_width=True)

    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Lecture métier</div>', unsafe_allow_html=True)
            st.markdown(f"<div class='section-note'>{ROOM_TYPE_INFO[predicted_class]['description']}</div>", unsafe_allow_html=True)
            st.markdown("<ul class='explain-list'>" + "".join([f"<li>{item}</li>" for item in commentary]) + "</ul>", unsafe_allow_html=True)
    with d2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Comparaison locale</div>', unsafe_allow_html=True)
            local_table = pd.DataFrame(
                {
                    "Indicateur": ["Prix", "Avis", "Disponibilité"],
                    "Votre annonce": [price, number_of_reviews, availability_365],
                    "Médiane locale": [benchmark["median_price"], benchmark["median_reviews"], benchmark["median_availability"]],
                }
            )
            st.dataframe(local_table, use_container_width=True, height=230)

    fmap = folium.Map(location=[latitude, longitude], zoom_start=13, tiles="CartoDB positron")
    folium.CircleMarker(
        [latitude, longitude],
        radius=8,
        color=PALETTE["accent"],
        fill=True,
        fill_color=PALETTE["accent"],
        fill_opacity=0.95,
        popup=f"Annonce simulée · {predicted_class} · {price} $",
    ).add_to(fmap)
    nearby = df_full[(abs(df_full["latitude"] - latitude) < 0.01) & (abs(df_full["longitude"] - longitude) < 0.01)].head(25)
    for _, row in nearby.iterrows():
        color = PLOT_COLORS.get(row["room_type"], PALETTE["accent"])
        folium.CircleMarker(
            [row["latitude"], row["longitude"]],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            popup=f"{row['room_type']} · {row['price']} $",
        ).add_to(fmap)
    st_folium(fmap, use_container_width=True, height=420, returned_objects=[], key="carte_resultat_prediction")

    record = input_df.iloc[0].to_dict()
    record["predicted_room_type"] = predicted_class
    record["confidence"] = round(pred_conf, 2)
    save_user_prediction(record)
    st.success("La simulation a été enregistrée dans l'historique local de l'application.")


def page_prediction_lot():
    page_header(
        "Prédiction par lot",
        "Cette page permet de traiter un portefeuille d'annonces au format CSV. Elle fournit un contrôle de structure, un résumé des classes prédites, la distribution de confiance et un export prêt à l'emploi.",
        "Traitement tabulaire",
    )

    with st.container(border=True):
        st.markdown('<div class="section-title">Colonnes attendues</div>', unsafe_allow_html=True)
        st.code("Numériques : " + ", ".join(FEATURES_NUM) + "\nCatégorielles : " + ", ".join(FEATURES_CAT), language="text")
        template = df_full[FEATURES_NUM + FEATURES_CAT].head(10).copy()
        st.download_button(
            "Télécharger un fichier exemple",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="template_predictions.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Charger un fichier CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        batch = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Le fichier ne peut pas être lu : {exc}")
        return

    missing = [col for col in FEATURES_NUM + FEATURES_CAT if col not in batch.columns]
    if missing:
        st.error(f"Colonnes manquantes : {missing}")
        return

    batch = batch.copy()
    batch["reviews_per_month"] = batch["reviews_per_month"].fillna(0)
    batch["neighbourhood"] = batch["neighbourhood"].where(batch["neighbourhood"].isin(TOP_NEIGHBOURHOODS), "Autre")

    y_pred, proba = predict_with_threshold(batch)
    batch["predicted_room_type"] = label_encoder.inverse_transform(y_pred)
    batch["confidence"] = np.round(np.max(proba, axis=1) * 100, 2)
    for idx, cls in enumerate(CLASSES):
        batch[f"proba_{cls}"] = np.round(proba[:, idx] * 100, 2)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Lignes traitées", str(len(batch)), "Volume effectivement scoré.")
    with c2:
        render_stat_card("Confiance moyenne", f"{batch['confidence'].mean():.1f} %", "Sur l'ensemble du portefeuille importé.")
    with c3:
        render_stat_card("Confiance minimale", f"{batch['confidence'].min():.1f} %", "Permet d'identifier les cas à relire.")
    with c4:
        render_stat_card("Confiance maximale", f"{batch['confidence'].max():.1f} %", "Cas les plus nets selon le modèle.")

    a, b = st.columns([1, 1.1])
    with a:
        counts = batch["predicted_room_type"].value_counts().rename_axis("Classe").reset_index(name="Effectif")
        fig = px.pie(counts, names="Classe", values="Effectif", hole=0.58, color="Classe", color_discrete_map=PLOT_COLORS)
        apply_plot_style(fig, 340)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.histogram(batch, x="confidence", nbins=20, color_discrete_sequence=[PALETTE["accent"]])
        apply_plot_style(fig, 340)
        fig.update_xaxes(title="Confiance (%)")
        fig.update_yaxes(title="Nombre de lignes")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(batch, use_container_width=True, height=380)
    st.download_button(
        "Télécharger les prédictions enrichies",
        data=batch.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_airbnb_nyc_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def page_insights():
    page_header(
        "Lecture métier et signaux structurants",
        "Cette page traduit les sorties statistiques et les importances du modèle en messages utiles pour un hôte, un analyste ou un jury académique. Elle remplace les formulations artificielles par une interprétation plus crédible et plus directement exploitable.",
        "Interprétation du modèle",
    )

    top_features = MODEL_PROFILE.top_features.copy()
    fig = px.bar(
        top_features.sort_values("Importance"),
        x="Importance",
        y="Variable",
        orientation="h",
        color="Importance",
        color_continuous_scale=[[0, "#EFE8DE"], [1, PALETTE["accent"]]],
    )
    apply_plot_style(fig, 460)
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Ce qui pousse vers un logement entier</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <ul class="explain-list">
                    <li>Prix sensiblement supérieur à la médiane de la zone.</li>
                    <li>Localisation à Manhattan ou dans des quartiers à forte valeur résidentielle.</li>
                    <li>Durée minimale plus longue, donc rotation plus filtrée.</li>
                    <li>Portefeuille d'hôte plus structuré ou niveau de disponibilité annuel élevé.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )
    with c2:
        with st.container(border=True):
            st.markdown("<div class=\"section-title\">Ce qui rapproche d'une chambre partagée</div>", unsafe_allow_html=True)
            st.markdown(
                """
                <ul class="explain-list">
                    <li>Prix très bas au regard de la médiane locale.</li>
                    <li>Durée minimale courte, parfois d'une seule nuit.</li>
                    <li>Disponibilité longue et fonctionnement proche d'une logique d'auberge.</li>
                    <li>Segments territorialement plus présents dans certains secteurs périphériques ou de marché économique.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown("<div class=\"section-title\">Recommandations d'exploitation</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="section-note">
                Pour viser un positionnement plus valorisé, il faut travailler moins sur la décoration du discours que sur la cohérence économique de l'annonce : prix aligné avec le quartier, durée minimum cohérente, disponibilité maîtrisée, qualité des avis et stabilité opérationnelle.
                À l'inverse, si l'objectif est d'assumer un segment plus accessible, la stratégie doit être explicite : prix compétitif, promesse claire, turnover assumé et lecture fine des zones de demande.
            </div>
            """,
            unsafe_allow_html=True,
        )
        recs = pd.DataFrame(
            {
                "Objectif": [
                    "Monter en gamme",
                    "Renforcer un segment chambre privée",
                    "Fiabiliser la probabilité du modèle",
                    "Préparer une soutenance académique",
                ],
                "Action prioritaire": [
                    "Comparer le prix à la médiane du borough et allonger légèrement la durée minimale.",
                    "Soigner le rapport qualité-prix, la disponibilité et l'accumulation d'avis réguliers.",
                    "Limiter les valeurs aberrantes et normaliser les quartiers rares vers Autre.",
                    "Montrer à la fois les limites de classe rare et la logique de calibration des probabilités.",
                ],
            }
        )
        st.dataframe(recs, use_container_width=True, height=230)


def page_historique():
    page_header(
        "Historique des consultations",
        "L'historique rassemble les simulations effectuées dans l'application. La présentation a été volontairement épurée pour privilégier la revue, l'export et la vérification des niveaux de confiance.",
        "Traçabilité",
    )

    history = load_user_history()
    if history.empty:
        st.info("Aucune simulation n'a encore été enregistrée dans cette session de travail.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        render_stat_card("Consultations", f"{len(history):,}".replace(",", " "), "Nombre de prédictions stockées.")
    with c2:
        render_stat_card("Confiance moyenne", f"{history['confidence'].mean():.1f} %", "Stabilité générale des classifications produites.")
    with c3:
        top_class = history["predicted_room_type"].mode().iloc[0] if "predicted_room_type" in history else "-"
        render_stat_card("Classe dominante", top_class, "Type de logement le plus souvent renvoyé.")

    if "predicted_room_type" in history:
        counts = history["predicted_room_type"].value_counts().rename_axis("Classe").reset_index(name="Effectif")
        fig = px.bar(counts, x="Classe", y="Effectif", color="Classe", color_discrete_map=PLOT_COLORS)
        apply_plot_style(fig, 300)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(history.iloc[::-1], use_container_width=True, height=420)
    st.download_button(
        "Exporter l'historique",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="historique_predictions.csv",
        mime="text/csv",
    )


def page_guide_apropos():
    page_header(
        "Guide & À propos",
        "L'essentiel du modèle et du projet en un coup d'œil : pipeline de décision, choix techniques et contexte, présentés de façon courte et illustrée.",
        "Documentation",
    )

    tab_guide, tab_projet = st.tabs(["Guide méthodologique", "À propos du projet"])

    with tab_guide:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_stat_card("Algorithme", MODEL_PROFILE.algorithm, "Classifieur principal en production.")
        with p2:
            render_stat_card("Calibration", MODEL_PROFILE.calibration, "Ajustement de la qualité probabiliste.")
        with p3:
            render_stat_card("Seuil classe rare", f"{MODEL_PROFILE.threshold_shared_room:.2f}", "Seuil appliqué à Shared room.")
        with p4:
            render_stat_card("Features finales", str(MODEL_PROFILE.n_features_after_encoding), "Dimension après prétraitement.")

        st.markdown(
            '<div class="section-note" style="margin:.2rem 0 1rem 0;">'
            'Les deux schémas ci-dessous résument, en un coup d\u2019œil, comment le modèle tranche entre les trois classes '
            'et comment la classe rare est protégée d\u2019un sous-apprentissage.'
            '</div>',
            unsafe_allow_html=True,
        )
        col_a, col_b = st.columns([1, 1])
        with col_a:
            with st.container(border=True):
                st.image(IMAGES["ml_pipeline"], use_container_width=True)
                st.markdown('<div class="section-title">Classification multi-classes</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="section-note">
                        À partir des caractéristiques d'une annonce, le modèle prédit la classe la plus probable
                        parmi <strong>Entire home/apt</strong>, <strong>Private room</strong> et <strong>Shared room</strong>,
                        via un algorithme de gradient boosting adapté aux données tabulaires hétérogènes.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with col_b:
            with st.container(border=True):
                st.image(IMAGES["data_analysis"], use_container_width=True)
                st.markdown('<div class="section-title">Classe rare maîtrisée</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="section-note">
                        <strong>Shared room</strong> ne pèse que 2,37 % du corpus. Trois leviers corrigent ce déséquilibre :
                        rééquilibrage des classes, calibration isotonique et seuil de décision spécifique.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown('<div class="section-title">Pipeline de décision</div>', unsafe_allow_html=True)
            steps = [
                ("1", "Données", "Ingestion de nyc_air_bnb.csv (48\u202f895 lignes)."),
                ("2", "Nettoyage", "Imputation des avis manquants, parsing des dates."),
                ("3", "Réduction", "Quartiers rares regroupés en 'Autre'."),
                ("4", "Encodage", "Standardisation numérique + one-hot catégoriel."),
                ("5", "Entraînement", f"Apprentissage {MODEL_PROFILE.algorithm} pondéré par classe."),
                ("6", "Calibration", "Régression isotonique des probabilités."),
                ("7", "Seuil", f"Seuil spécifique ({MODEL_PROFILE.threshold_shared_room:.2f}) sur la classe rare."),
                ("8", "Restitution", "Classe prédite, probabilités et lecture métier."),
            ]
            steps_html = "".join([
                f'<div class="pipeline-step"><div class="num">{n}</div><div class="content"><strong>{t}</strong><span>{d}</span></div></div>'
                for n, t, d in steps
            ])
            st.markdown(steps_html, unsafe_allow_html=True)

        left, right = st.columns([1.05, 1])
        with left:
            with st.container(border=True):
                st.markdown('<div class="section-title">Paramètres clés du modèle</div>', unsafe_allow_html=True)
                params_df = pd.DataFrame(list(MODEL_PROFILE.params.items()), columns=["Paramètre", "Valeur"])
                st.dataframe(params_df, use_container_width=True, height=220)
        with right:
            with st.container(border=True):
                st.markdown('<div class="section-title">Métriques d’évaluation retenues</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <ul class="explain-list">
                        <li><strong>F1-score macro</strong> : qualité mesurée aussi sur les classes rares.</li>
                        <li><strong>Matrice de confusion</strong> : détail des erreurs par paire de classes.</li>
                        <li><strong>Rappel de Shared room</strong> : vérifie que la classe rare n'est pas ignorée.</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown('<div class="section-title">Variables les plus influentes</div>', unsafe_allow_html=True)
            fig = px.bar(
                MODEL_PROFILE.top_features.head(10).sort_values("Importance"),
                x="Importance", y="Variable", orientation="h",
                color_discrete_sequence=[PALETTE["accent"]],
            )
            apply_plot_style(fig, 320)
            st.plotly_chart(fig, use_container_width=True)

    with tab_projet:
        with st.container(border=True):
            img_col, txt_col = st.columns([1, 1.2])
            with img_col:
                st.image(IMAGES["nyc_skyline"], use_container_width=True)
            with txt_col:
                st.markdown('<div class="section-title">Un marché dense et contrasté</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="section-note">
                        Cinq boroughs, plus de 221 quartiers et un prix médian qui va de 65 $ dans le Bronx
                        à 150 $ à Manhattan : le marché Airbnb new-yorkais est un terrain idéal pour
                        la data science appliquée au logement.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            with st.container(border=True):
                st.markdown('<div class="section-title">Objectifs</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <ul class="explain-list">
                        <li>Comprendre la structure du marché.</li>
                        <li>Prédire le type de logement d'une annonce.</li>
                        <li>Restituer les résultats simplement.</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )
        with col_b:
            with st.container(border=True):
                st.markdown('<div class="section-title">Stack technique</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-note" style="margin-bottom:.6rem;">'
                    'Un écosystème Python unique, de la préparation des données '
                    'jusqu\u2019à la mise en production Streamlit.'
                    '</div>'
                    '<div class="kpi-inline">'
                    '<span>Python</span><span>pandas</span><span>scikit-learn</span>'
                    '<span>XGBoost</span><span>Plotly</span><span>Folium</span><span>Streamlit</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
        with col_c:
            with st.container(border=True):
                st.markdown('<div class="section-title">Limites & pistes</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <ul class="explain-list">
                        <li>Photographie ponctuelle du marché.</li>
                        <li>Shared room reste la classe la plus difficile.</li>
                        <li>Piste : intégrer le texte des annonces (NLP).</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )

        col_x, col_y = st.columns([1.15, 1])
        with col_x:
            with st.container(border=True):
                st.markdown('<div class="section-title">À propos de l’autrice</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="section-note">
                        <strong>Larissa Fouejo</strong> est data scientist ; ce projet illustre sa capacité à mener
                        un projet de bout en bout, de la préparation des données à la mise en production Streamlit.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="kpi-inline">'
                    '<span>Data Science</span><span>Machine Learning</span><span>Design produit</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<p style="margin-top:1rem;">Code source : '
                    '<a href="https://github.com/larrissafoue" target="_blank" rel="noopener">github.com/larrissafoue</a></p>',
                    unsafe_allow_html=True,
                )
        with col_y:
            with st.container(border=True):
                st.markdown('<div class="section-title">Mise en production</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <ul class="explain-list">
                        <li><strong>Modèle & données</strong> : chargés une seule fois grâce au cache Streamlit, puis réutilisés instantanément à chaque session.</li>
                        <li><strong>Historique des prédictions</strong> : écrit sur disque à chaque simulation et relu immédiatement, il persiste d'une session à l'autre tant que l'instance déployée reste active.</li>
                        <li><strong>Export</strong> : historique et lots de prédictions téléchargeables en CSV à tout moment.</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )


if page == "Accueil":
    page_accueil()
elif page == "Analyses exploratoires":
    page_analyses()
elif page == "Carte interactive":
    page_carte()
elif page == "Prédiction unitaire":
    page_prediction_unitaire()
elif page == "Prédiction par lot":
    page_prediction_lot()
elif page == "Lecture métier":
    page_insights()
elif page == "Historique des consultations":
    page_historique()
else:
    page_guide_apropos()


st.markdown(
    """
    <div class="footer-global">
        <strong>Airbnb NYC Predictor</strong> — application de data science appliquée au marché locatif new-yorkais.<br>
        Une interface sobre, lisible et professionnelle pensée pour la lecture métier, la démonstration académique et la décision opérationnelle. Toutes les pages sont responsives et optimisées pour un usage sur ordinateur, tablette et mobile.<br>
        Copyright © 2026 <strong>Larissa Fouejo</strong> · <a href="https://github.com/larrissafoue" target="_blank" rel="noopener">github.com/larrissafoue</a> · Tous droits réservés.
    </div>
    """,
    unsafe_allow_html=True,
)
