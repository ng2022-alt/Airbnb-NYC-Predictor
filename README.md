# 🗽Airbnb NYC Predictor — Prédiction du type de logement

> **Projet Machine Learning de Master 1 Data Science ISJ**
> Concu et developpe par : **FOUEJO FEUDJOU Larissa**
> Enseignant : M. Abdouraman Dalil
> Deadline : 24 juillet 2026

Application Streamlit professionnelle prédisant le **type de logement Airbnb à New York** (`Entire home/apt`, `Private room`, `Shared room`) à partir d'un modèle **XGBoost calibré** entraîné sur le jeu de données *New York City Airbnb Open Data* (48 895 annonces).

---

## Sommaire

- [Aperçu](#-aperçu)
- [Architecture du projet](#-architecture-du-projet)
- [Performances du modèle](#-performances-du-modèle)
- [Installation locale](#-installation-locale)
- [Déploiement sur Streamlit Cloud](#-déploiement-sur-streamlit-cloud-via-github)
- [Structure des fichiers](#-structure-des-fichiers)
- [Pipeline ML](#-pipeline-ml)
- [Auteur](#-auteur)

---

## Aperçu

L'application propose **8 espaces interactifs** :

| # | Page | Description |
|---|------|-------------|
| 1 | **Accueil** | Hero section immersive + KPIs marché |
| 2 | **Analyses exploratoires** | Distributions, prix, corrélations |
| 3 | **Carte interactive** | Folium : marqueurs clusters + heatmap |
| 4 | **Prédiction unitaire** | Formulaire enrichi + ballons Streamlit 🎈 |
| 5 | **Prédiction par lot** | Upload CSV → prédictions massives |
| 6 | **Insights métier** | Facteurs de risque / protecteurs |
| 7 | **Historique utilisateurs** | Toutes les prédictions sauvegardées (CSV) |
| 8 | **À propos du modèle** | Pipeline complet, métriques, matrice de confusion |

---

## Architecture du projet

```
airbnb-nyc-predictor/
├── app/
│   └── streamlit_app.py          # Application principale
├── data/
│   └── nyc_air_bnb.csv           # Dataset brut (48 895 lignes)
├── models/
│   ├── model_final.pkl           # XGBoost + CalibratedClassifierCV
│   ├── preprocessor.pkl          # ColumnTransformer (Scaler + OHE)
│   ├── label_encoder.pkl         # LabelEncoder des 3 classes
│   └── meta.json                 # Métadonnées + métriques
├── notebooks/
│   ├── 01_modele_underfit.ipynb  # Modèle sous-ajusté (F1=0.254)
│   └── 02_modele_overfit.ipynb   # Modèle sur-ajusté + modèle final
├── data_storage/
│   └── user_predictions.csv      # Historique persistant (créé au runtime)
├── .streamlit/
│   └── config.toml               # Thème & configuration
├── generate_artifacts.py         # Script de reproduction des artefacts
├── requirements.txt              # Dépendances Python
├── .gitignore
└── README.md
```

---

## Performances du modèle

| Métrique | Valeur | Commentaire |
|----------|:------:|-------------|
| **Accuracy** | **86.37 %** | Sur 9 779 échantillons test |
| **Balanced accuracy** | **72.68 %** | Tient compte du déséquilibre |
| **F1 macro** | **0.7475** | Moyenne non pondérée |
| **Log-Loss** | **0.3674** | Probabilités calibrées |

**Détail par classe** :

| Classe | Précision | Rappel | F1 | Support |
|--------|:---------:|:------:|:--:|:-------:|
| Entire home/apt | 0.876 | 0.897 | 0.886 | 5 082 |
| Private room | 0.860 | 0.847 | 0.854 | 4 465 |
| Shared room | 0.594 | 0.435 | 0.502 | 232 |

**Comparaison des trois modèles** (conformément au sujet) :

| Modèle | Configuration | F1 macro (test) | Diagnostic |
|--------|---------------|:---------------:|------------|
| Underfit (NB1) | 10 arbres, `max_depth=1`, 3 features | **0.254** | ✓ Sous-apprentissage |
| Overfit brut (NB2) | 300 arbres, `max_depth=12`, 10 features | **0.756** | ✓ Sur-apprentissage (train=1.0) |
| **Final retenu** | 250 arbres, `max_depth=6`, +SMOTE, +calibration, +seuil | **0.7475** | ✅ Robuste, calibré, généralisable |

---

## Installation locale

### Prérequis
- Python 3.9+ (recommandé 3.10 ou 3.11)
- pip

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/<VOTRE_USER>/airbnb-nyc-predictor.git
cd airbnb-nyc-predictor

# 2. Créer un environnement virtuel (recommandé)
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. (Optionnel) Régénérer les artefacts modèle
python generate_artifacts.py

# 5. Lancer l'application
streamlit run app/streamlit_app.py
```

L'application s'ouvre sur `http://localhost:8501`.

---

## Déploiement sur Streamlit Cloud via GitHub

### Étape 1 — Créer le dépôt GitHub

1. Rendez-vous sur [github.com](https://github.com) et créez un nouveau dépôt **public** nommé par exemple `airbnb-nyc-predictor`.
2. Depuis votre machine locale, initialisez le dépôt :

```bash
cd airbnb-nyc-predictor
git init
git add .
git commit -m "Initial commit — Airbnb NYC Predictor"
git branch -M main
git remote add origin https://github.com/<VOTRE_USER>/airbnb-nyc-predictor.git
git push -u origin main
```


### Étape 2 — Déployer sur Streamlit Cloud

1. Rendez-vous sur [share.streamlit.io](https://share.streamlit.io) et connectez-vous avec GitHub.
2. Cliquez sur **New app**.
3. Sélectionnez :
   - **Repository** : `<VOTRE_USER>/airbnb-nyc-predictor`
   - **Branch** : `main`
   - **Main file path** : `app/streamlit_app.py`
4. Cliquez sur **Deploy**.

Streamlit installe automatiquement les dépendances listées dans `requirements.txt` puis lance l'application. Vous obtenez une URL du type :
`https://<VOTRE_USER>-airbnb-nyc-predictor-appstreamlit-app-xxxxx.streamlit.app`

## Pipeline ML

```
DONNÉES BRUTES (48 895 × 16)
        │
        ▼
NETTOYAGE (drop id/name/host_id/host_name/last_review, imputation, top-30 quartiers)
        │
        ▼
PRÉTRAITEMENT (StandardScaler + OneHotEncoder → 44 features)
        │
        ▼
SPLIT stratifié 80/20 → 39 116 train / 9 779 test
        │
        ▼
SMOTE sur train uniquement (Shared room : 928 → 19 094)
        │
        ▼
XGBoost (n_estimators=250, max_depth=6, lr=0.1, reg_alpha=0.1, reg_lambda=1.0)
        │
        ▼
CalibratedClassifierCV (méthode=isotonic, cv=3)
        │
        ▼
Seuil ajusté sur Shared room : proba ≥ 0.5 → force la classe minoritaire
        │
        ▼
Persistance dans models/ (.pkl + meta.json)
```

---

## Technologies utilisées

- **Streamlit 1.37** — framework de l'application
- **XGBoost 2.1** — algorithme de classification
- **scikit-learn 1.5** — pipeline, calibration, métriques
- **imbalanced-learn 0.12** — SMOTE
- **Plotly 5.23** — visualisations interactives
- **Folium 0.17** — carte géographique
- **pandas / numpy / joblib** — data engineering & persistence

---

## Auteure

**FOUEJO FEUDJOU Larissa**
M1 Data Science — Session Normale 2026
Institut Saint Jean Ingénieur

---

## Licence

Projet académique. Dataset issu de *New York City Airbnb Open Data* (source publique).
