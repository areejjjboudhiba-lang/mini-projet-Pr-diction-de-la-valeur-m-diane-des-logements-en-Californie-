# Prédiction de la valeur médiane des logements en Californie

Mini-projet Machine Learning, ISI Kef, 3GLA, 2025/2026
Auteur : Arij Boudhiba · Encadrante : Mme Raouia Bouabdallah

Pipeline de régression (scikit-learn) + API REST Flask + interface web, sur le jeu de données
*California Housing* (recensement californien de 1990, 20 640 quartiers, 8 variables explicatives).
La cible `MedHouseVal` est la valeur médiane des logements du quartier (en 100 000 USD).

## Résultats (jeu de test, modèle retenu : Random Forest)

| R² | MAE | RMSE |
|---|---|---|
| 0,780 | ≈ 30 757 USD | ≈ 45 894 USD |

Les montants sont en dollars de 1990.

## Démarrage rapide

```bash
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
python train_model.py             # génère models/, images/, outputs/ (Internet requis la 1re fois)
python app.py                     # http://127.0.0.1:5000
```

Les dossiers `models/`, `images/` et `outputs/` sont générés par `train_model.py` : le modèle doit être
entraîné avant de lancer l'API.

## Structure du projet

```
├── train_model.py        # EDA, modélisation, évaluation, export du modèle
├── app.py                # API REST Flask
├── test_api.py           # tests automatisés de l'API
├── requirements.txt
├── templates/index.html  # interface web
└── static/               # style.css, script.js
```

## Endpoints

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | Interface web |
| GET | `/health` | État de l'API |
| GET | `/metadata` | Variables, bornes, métriques |
| POST | `/predict` | Prédiction (JSON) |

Exemple :

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":5.2,"HouseAge":20,"AveRooms":6.0,"AveBedrms":1.1,"Population":1500,"AveOccup":3.0,"Latitude":34.05,"Longitude":-118.25}'
```

## Tests

```bash
python -m unittest test_api -v
```
