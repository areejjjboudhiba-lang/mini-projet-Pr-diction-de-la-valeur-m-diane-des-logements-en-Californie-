# -*- coding: utf-8 -*-
"""
API REST Flask - Prédiction de la valeur médiane des logements (California Housing)
Auteur : Arij Boudhiba | ISI Kef - 3GLA - 2025/2026

Lancement : python app.py   ->   http://127.0.0.1:5000

Routes :
  GET  /          interface web
  GET  /health    état de l'API et du modèle
  GET  /metadata  variables, bornes, métriques
  POST /predict   prédiction (JSON)
"""

import json
import logging
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "metadata.json")

# Marge (en proportion de l'étendue observée) autour de [min, max] du jeu
# d'entraînement. Au-delà, on refuse la requête : le modèle extrapolerait mal.
MARGIN = 0.10

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # 16 Ko max par requête
app.config["JSON_AS_ASCII"] = False
CORS(app)  # autorise les appels depuis une autre origine (ex. front hébergé ailleurs)


# ----------------------------------------------------------------------------
# Chargement du modèle et des métadonnées (une seule fois, au démarrage)
# ----------------------------------------------------------------------------
def load_artifacts():
    for path in (MODEL_PATH, META_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Fichier introuvable : {path}\n"
                "Lancez d'abord l'entraînement : python train_model.py"
            )
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def compute_bounds(meta):
    """Bornes acceptées = [min - marge, max + marge], jamais négatives si la
    variable est positive dans le jeu d'entraînement."""
    bounds = {}
    for feat in meta["features"]:
        r = meta["ranges"][feat]
        span = r["max"] - r["min"]
        lo = r["min"] - MARGIN * span
        hi = r["max"] + MARGIN * span
        if r["min"] >= 0:
            lo = max(lo, 0.0)
        bounds[feat] = (lo, hi)
    return bounds


MODEL, META = load_artifacts()
FEATURES = META["features"]
TARGET_SCALE = META["target_scale"]
MODEL_NAME = META["model_name"]
BOUNDS = compute_bounds(META)
app.logger.info("Modèle chargé : %s (%d variables)", MODEL_NAME, len(FEATURES))


# ----------------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------------
def error_response(message, code):
    return jsonify({"status": "error", "message": message}), code


def validate_payload(payload):
    """Retourne (valeurs_validées, None) ou (None, message_d_erreur)."""
    if not isinstance(payload, dict):
        return None, "Le corps de la requête doit être un objet JSON."

    values = {}
    for feat in FEATURES:
        if feat not in payload or payload[feat] is None or payload[feat] == "":
            return None, f"Champ manquant : {feat}"

        raw = payload[feat]
        if isinstance(raw, bool):  # True/False seraient convertis en 1.0/0.0
            return None, f"Champ non numérique : {feat}"
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None, f"Champ non numérique : {feat}"
        if not math.isfinite(val):
            return None, f"Valeur non finie pour : {feat}"

        lo, hi = BOUNDS[feat]
        if not lo <= val <= hi:
            return None, (f"{feat} hors bornes : {val:g} "
                          f"(valeurs acceptées : {lo:.2f} à {hi:.2f})")
        values[feat] = val

    if values["AveBedrms"] > values["AveRooms"]:
        return None, "Incohérence : AveBedrms ne peut pas dépasser AveRooms"
    return values, None


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME}), 200


@app.route("/metadata", methods=["GET"])
def metadata():
    return jsonify({
        "model": MODEL_NAME,
        "features": FEATURES,
        "ranges": META["ranges"],
        "bounds": {f: {"min": lo, "max": hi} for f, (lo, hi) in BOUNDS.items()},
        "metrics": META["metrics"],
        "target_scale": TARGET_SCALE,
        "unit": META["unit"],
        "n_train": META["n_train"],
        "n_test": META["n_test"],
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            return error_response(
                "Corps JSON invalide ou en-tête 'Content-Type: application/json' manquant.", 400)

        values, err = validate_payload(payload)
        if err:
            return error_response(err, 400)

        # DataFrame avec les noms de colonnes dans le bon ordre (comme à l'entraînement)
        X = pd.DataFrame([values])[FEATURES]
        pred = max(float(MODEL.predict(X)[0]), 0.0)

        return jsonify({
            "status": "success",
            "prediction": round(pred, 4),
            "prediction_usd": round(pred * TARGET_SCALE, 2),
            "unit": META["unit"],
            "model": MODEL_NAME,
        }), 200

    except Exception:  # noqa: BLE001 - dernier filet de sécurité
        app.logger.exception("Erreur lors de la prédiction")
        return error_response("Erreur interne du serveur", 500)


# ----------------------------------------------------------------------------
# Gestion des erreurs : toujours du JSON (404, 405, 413...)
# ----------------------------------------------------------------------------
@app.errorhandler(HTTPException)
def handle_http_exception(e):
    return error_response(e.description, e.code)


@app.errorhandler(Exception)
def handle_unexpected(e):
    app.logger.exception("Erreur non gérée")
    return error_response("Erreur interne du serveur", 500)


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
