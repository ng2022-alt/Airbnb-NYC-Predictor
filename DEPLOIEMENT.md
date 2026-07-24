# Guide de déploiement pas-à-pas — Streamlit Cloud via GitHub

Ce guide vous accompagne étape par étape pour publier l'application sur **Streamlit Community Cloud** en moins de **10 minutes**.

---

## Prérequis

- Un compte **GitHub** (gratuit) — [github.com/signup](https://github.com/signup)
- Un compte **Streamlit Community Cloud** (gratuit) — [share.streamlit.io](https://share.streamlit.io)
- **Git** installé sur votre machine — [git-scm.com/downloads](https://git-scm.com/downloads)

---

## Étape 1 — Vérifier la structure du projet en local

Avant de pousser sur GitHub, assurez-vous que votre dossier contient bien :

```
airbnb-nyc-predictor/
├── app/
│   └── streamlit_app.py
├── data/
│   └── nyc_air_bnb.csv               (6.75 MB)
├── models/
│   ├── model_final.pkl               (~10 MB)
│   ├── preprocessor.pkl
│   ├── label_encoder.pkl
│   └── meta.json
├── notebooks/
├── modele_underfit.ipynb
├── modele_overfit.ipynb
├── data_storage/                     (vide au départ)
├── .streamlit/
│   └── config.toml
├── generate_artifacts.py
├── requirements.txt
├── .gitignore
├── README.md
└── DEPLOIEMENT.md
```

---

## Étape 2 — Créer le dépôt sur GitHub

1. Connectez-vous à [github.com](https://github.com).
2. Cliquez sur le bouton vert **New** en haut à gauche (ou le **+** en haut à droite → **New repository**).
3. Remplissez le formulaire :
   - **Repository name** : `airbnb-nyc-predictor`
   - **Description** : `Prédiction du type de logement Airbnb NYC — Projet M1 DS`
   - **Public** (obligatoire pour Streamlit Cloud gratuit)
   - **Ne cochez PAS** "Add a README" ni ".gitignore" (nous les avons déjà)
4. Cliquez sur **Create repository**.

GitHub affiche l'URL de votre nouveau dépôt : `https://github.com/<VOTRE_USER>/airbnb-nyc-predictor.git`

---

## Étape 3 — Pousser le code local vers GitHub

Ouvrez un terminal dans le dossier du projet et exécutez :

```bash
cd /chemin/vers/airbnb-nyc-predictor

# Initialiser le dépôt local
git init
git branch -M main

# Configurer votre identité (une seule fois par machine)
git config user.name "Votre Nom"
git config user.email "votre.email@example.com"

# Ajouter tous les fichiers
git add .

# Vérifier ce qui va être commité
git status

# Créer le commit initial
git commit -m "Initial commit — Airbnb NYC Predictor (Projet M1 DS)"

# Connecter au dépôt distant
git remote add origin https://github.com/<VOTRE_USER>/airbnb-nyc-predictor.git

# Pousser !
git push -u origin main
```

Si GitHub demande une authentification, utilisez un **Personal Access Token** (menu GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token → cochez `repo` → copiez-collez comme mot de passe).

Après quelques secondes, rechargez la page de votre dépôt GitHub : tous vos fichiers doivent apparaître.

---

## Étape 4 — Déployer sur Streamlit Community Cloud

1. Rendez-vous sur [share.streamlit.io](https://share.streamlit.io).
2. Cliquez sur **Sign in with GitHub** (autorisez l'accès à vos dépôts).
3. Une fois connecté, cliquez sur le bouton **New app** (en haut à droite).
4. Sélectionnez :

| Champ | Valeur |
|-------|--------|
| **Repository** | `<VOTRE_USER>/airbnb-nyc-predictor` |
| **Branch** | `main` |
| **Main file path** | `app/streamlit_app.py` |
| **App URL** *(optionnel)* | `airbnb-nyc-predictor-larissa` |

5. Cliquez sur **Deploy!**

Streamlit :
- clone votre dépôt,
- crée un environnement Python isolé,
- installe les dépendances de `requirements.txt` (~2-3 min),
- lance l'application.

Le premier build prend environ **3 à 5 minutes**. Suivez la progression dans les logs.

---

## Étape 5 — Récupérer et tester l'URL publique

Une fois le déploiement terminé, votre application est accessible à une URL du type :

```
https://airbnb-nyc-predictor.streamlit.app
```

**Testez impérativement** :
- La page d'accueil s'affiche avec le hero visuel
- La carte interactive charge les marqueurs
- Une prédiction unitaire renvoie un résultat de prediction
- L'upload CSV fonctionne pour la prédiction par lot

## Mises à jour ultérieures

Après un changement local :

```bash
git add .
git commit -m "Message descriptif du changement"
git push
```

Streamlit Cloud **redéploie automatiquement** en 1-2 minutes.

---

## Dépannage

### « ModuleNotFoundError » au déploiement
→ Une dépendance manque dans `requirements.txt`. Ajoutez-la, commitez, pushez.

### Fichier trop volumineux au push
→ Utilisez `git lfs track "*.pkl"` puis `git add .gitattributes` (si un fichier dépasse 100 MB).

### « Repository not found » au push
→ Vérifiez que le dépôt distant est bien public et que votre token GitHub a les droits `repo`.

### L'application démarre puis freeze
→ Consultez les logs sur Streamlit Cloud (menu Manage app → Logs). Le plus souvent : un chemin de fichier absolu incorrect ou un import manquant.

---
