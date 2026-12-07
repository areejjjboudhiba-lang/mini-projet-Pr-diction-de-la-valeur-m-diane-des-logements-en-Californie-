# -*- coding: utf-8 -*-
"""
Mini-projet Machine Learning - ISI Kef - 3GLA - 2025/2026
Prédiction de la valeur médiane des logements (California Housing)
Auteur : Arij Boudhiba | Encadrante : Mme Raouia Bouabdallah

Exécution : python train_model.py
Sorties   : images/*.png, outputs/metrics_comparison.csv,
            models/best_model.joblib, models/metadata.json
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sans fenêtre : sauvegarde directe en PNG
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

RANDOM_STATE = 42
TARGET = "MedHouseVal"          # unité : 100 000 USD
TARGET_SCALE = 100_000

for folder in ("images", "models", "outputs"):
    os.makedirs(folder, exist_ok=True)


def save_fig(name):
    """Sauvegarde la figure courante dans images/ puis la ferme."""
    path = os.path.join("images", name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   [image] {path}")


def titre(texte):
    print("\n" + "=" * 78)
    print(texte)
    print("=" * 78)


# ============================================================================
# 1. ANALYSE EXPLORATOIRE DES DONNÉES (EDA)
# ============================================================================
titre("1. CHARGEMENT DES DONNÉES")
raw = fetch_california_housing(as_frame=True)
df = raw.frame.copy()

print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print("\nTypes des variables :")
print(df.dtypes)
print("\nAperçu :")
print(df.head())

titre("1.1 VALEURS MANQUANTES ET DOUBLONS")
missing = df.isna().sum()
print(missing)
print(f"\nTotal de valeurs manquantes : {missing.sum()}")
print(f"Doublons : {df.duplicated().sum()}")
if missing.sum() == 0:
    print("-> Aucune valeur manquante. Un SimpleImputer(median) reste néanmoins "
          "intégré au Pipeline par robustesse (nouvelles données, API).")

titre("1.2 STATISTIQUES DESCRIPTIVES")
print(df.describe().T.round(3))

titre("1.3 DÉTECTION DES VALEURS ABERRANTES (méthode IQR)")
outlier_counts = {}
for col in df.columns:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_counts[col] = int(((df[col] < low) | (df[col] > high)).sum())
print(pd.Series(outlier_counts, name="Nb outliers (IQR)"))

# Boxplots avant nettoyage
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), df.columns[:-1]):
    sns.boxplot(y=df[col], ax=ax, color="#4C72B0")
    ax.set_title(col)
fig.suptitle("Boxplots des variables explicatives (avant nettoyage)", fontsize=14)
save_fig("01_boxplots_avant_nettoyage.png")

titre("1.4 TRAITEMENT DES VALEURS ABERRANTES")
n_avant = len(df)
# Règles métier (pas de fuite de données : seuils fixes, indépendants du split) :
#  - MedHouseVal = 5.0 : valeur plafonnée (censurée) dans le recensement ;
#    ces lignes ne reflètent pas la vraie valeur -> retirées.
#  - AveRooms > 20, AveBedrms > 5, AveOccup > 10 : quartiers atypiques
#    (résidences secondaires, hôtels, logements collectifs) non représentatifs.
masque = (
    (df[TARGET] < 5.0)
    & (df["AveRooms"] <= 20)
    & (df["AveBedrms"] <= 5)
    & (df["AveOccup"] <= 10)
)
df = df[masque].reset_index(drop=True)
print(f"Lignes avant : {n_avant} | après : {len(df)} | supprimées : {n_avant - len(df)} "
      f"({(n_avant - len(df)) / n_avant:.1%})")

# Distribution de la cible
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(df[TARGET], bins=50, kde=True, ax=axes[0], color="#55A868")
axes[0].set_title("Distribution de la valeur médiane des logements")
axes[0].set_xlabel("MedHouseVal (x 100 000 USD)")
sns.histplot(np.log1p(df[TARGET]), bins=50, kde=True, ax=axes[1], color="#C44E52")
axes[1].set_title("Distribution après log(1+y) (comparaison)")
save_fig("02_distribution_cible.png")

# Histogrammes des features
df.drop(columns=[TARGET]).hist(bins=40, figsize=(14, 8), color="#4C72B0", edgecolor="white")
plt.suptitle("Distribution des variables explicatives (après nettoyage)", fontsize=14)
save_fig("03_histogrammes_features.png")

titre("1.5 MATRICE DE CORRÉLATION")
corr = df.corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Matrice de corrélation (Pearson)")
save_fig("04_matrice_correlation.png")

corr_target = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
print("Corrélation de chaque variable avec la cible (triée par |r|) :")
print(corr_target.round(3))

# Scatterplots des variables les plus corrélées
top_feats = corr_target.index[:4]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
echantillon = df.sample(3000, random_state=RANDOM_STATE)
for ax, col in zip(axes.ravel(), top_feats):
    sns.scatterplot(data=echantillon, x=col, y=TARGET, alpha=0.35, ax=ax, s=15)
    sns.regplot(data=echantillon, x=col, y=TARGET, scatter=False, ax=ax, color="red")
    ax.set_title(f"{col} vs {TARGET} (r = {corr_target[col]:.2f})")
save_fig("05_scatterplots_top_features.png")

# Pairplot sur un sous-ensemble
sub_cols = list(top_feats[:3]) + [TARGET]
pp = sns.pairplot(df.sample(1500, random_state=RANDOM_STATE)[sub_cols],
                  diag_kind="kde", plot_kws={"alpha": 0.4, "s": 12})
pp.fig.suptitle("Pairplot des variables les plus corrélées à la cible", y=1.02)
pp.savefig(os.path.join("images", "06_pairplot.png"), dpi=130)
plt.close("all")
print("   [image] images/06_pairplot.png")

# Carte géographique des prix
plt.figure(figsize=(9, 7))
sc = plt.scatter(df["Longitude"], df["Latitude"], c=df[TARGET], cmap="viridis",
                 s=df["Population"] / 100, alpha=0.4)
plt.colorbar(sc, label="MedHouseVal (x 100 000 USD)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Répartition géographique des prix (taille = population)")
save_fig("07_carte_geographique.png")

titre("1.6 JUSTIFICATION DU CHOIX DES FEATURES")
print("""Les 8 variables sont conservées comme features, pour les raisons suivantes :
 - MedInc : corrélation la plus forte avec la cible (pouvoir d'achat du quartier).
 - Latitude / Longitude : capturent la localisation, relation non linéaire (côte
   et grandes métropoles plus chères) ; indispensables aux modèles à base d'arbres.
 - HouseAge, AveRooms, AveBedrms, AveOccup, Population : caractéristiques du bâti et
   de la densité ; corrélation plus faible mais informative en combinaison.
 - AveRooms et AveBedrms sont corrélées entre elles (multicolinéarité) : cela peut
   rendre instables les coefficients de la régression linéaire, mais n'affecte pas
   les arbres. La comparaison des modèles permet d'en discuter.
 - Aucune variable catégorielle : pas d'encodage nécessaire.""")

# ============================================================================
# 2. MODÉLISATION
# ============================================================================
titre("2. SÉPARATION TRAIN / TEST")
FEATURES = [c for c in df.columns if c != TARGET]
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train : {X_train.shape} | Test : {X_test.shape}  (80 % / 20 %)")

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_pipeline(model):
    """Pipeline : imputation médiane -> standardisation -> modèle."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


titre("2.1 ENTRAÎNEMENT DES MODÈLES (validation croisée 5 plis sur le train)")
pipe_lr = make_pipeline(LinearRegression())
pipe_dt = make_pipeline(DecisionTreeRegressor(max_depth=8, min_samples_leaf=5,
                                              random_state=RANDOM_STATE))
pipe_rf = make_pipeline(RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE,
                                              n_jobs=-1))

# Recherche d'hyperparamètres pour la Random Forest
param_grid = {
    "model__max_depth": [15, None],
    "model__min_samples_leaf": [1, 3],
}
print("GridSearchCV sur la Random Forest (4 combinaisons x 5 plis)...")
grid_rf = GridSearchCV(pipe_rf, param_grid, cv=cv,
                       scoring="neg_root_mean_squared_error", n_jobs=-1)
grid_rf.fit(X_train, y_train)
print(f"Meilleurs hyperparamètres RF : {grid_rf.best_params_}")

models = {
    "Régression Linéaire": pipe_lr,
    "Arbre de Décision": pipe_dt,
    "Random Forest": grid_rf.best_estimator_,
}

cv_rmse = {}
for name, pipe in models.items():
    if name == "Random Forest":
        cv_rmse[name] = -grid_rf.best_score_  # déjà calculé en CV 5 plis
    else:
        scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        cv_rmse[name] = -scores.mean()
    pipe.fit(X_train, y_train)
    print(f"  {name:<22} RMSE (CV, train) = {cv_rmse[name]:.4f}")

# Choix du modèle sur la base de la CV (et non du test, pour éviter le biais de sélection)
best_name = min(cv_rmse, key=cv_rmse.get)
best_model = models[best_name]
print(f"\n>>> Modèle retenu (RMSE CV le plus faible) : {best_name}")

titre("2.2 PARAMÈTRES / COEFFICIENTS OBTENUS")
# --- Régression linéaire (variables standardisées -> coefficients comparables)
lr = pipe_lr.named_steps["model"]
coef = pd.Series(lr.coef_, index=FEATURES).sort_values(key=np.abs, ascending=False)
print(f"Régression Linéaire - intercept : {lr.intercept_:.4f}")
print("Coefficients (variables standardisées) :")
print(coef.round(4))
print("""\nInterprétation : un coefficient représente la variation de la cible (x 100 k USD)
pour une hausse d'un écart-type de la variable, les autres étant constantes. Un
coefficient positif élevé pour MedInc confirme que le revenu tire les prix vers le
haut. Les signes négatifs de Latitude/Longitude reflètent le gradient géographique
(prix plus élevés vers le sud et la côte ouest). Les signes de AveRooms et AveBedrms
peuvent paraître contre-intuitifs : c'est l'effet de la multicolinéarité.""")

plt.figure(figsize=(9, 5))
colors = ["#55A868" if v > 0 else "#C44E52" for v in coef.values]
plt.barh(coef.index[::-1], coef.values[::-1], color=colors[::-1])
plt.axvline(0, color="black", lw=0.8)
plt.title("Coefficients de la Régression Linéaire (variables standardisées)")
plt.xlabel("Coefficient")
save_fig("08_coefficients_regression_lineaire.png")

# --- Importances des variables (arbre et forêt)
rf = models["Random Forest"].named_steps["model"]
dt = pipe_dt.named_steps["model"]
imp = pd.DataFrame({
    "Arbre de Décision": dt.feature_importances_,
    "Random Forest": rf.feature_importances_,
}, index=FEATURES).sort_values("Random Forest", ascending=False)
print("\nImportances des variables (Gini / réduction de variance) :")
print(imp.round(4))
print(f"\nHyperparamètres Random Forest retenus : "
      f"n_estimators={rf.n_estimators}, max_depth={rf.max_depth}, "
      f"min_samples_leaf={rf.min_samples_leaf}")

imp.plot(kind="barh", figsize=(10, 5.5), width=0.8)
plt.gca().invert_yaxis()
plt.title("Importance des variables : Arbre de Décision vs Random Forest")
plt.xlabel("Importance relative")
save_fig("09_importance_variables.png")

# ============================================================================
# 3. ÉVALUATION
# ============================================================================
titre("3. ÉVALUATION SUR LE JEU DE TEST")


def evaluate(model, X_, y_):
    pred = model.predict(X_)
    mse = mean_squared_error(y_, pred)
    return {
        "MAE": mean_absolute_error(y_, pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_, pred),
    }, pred


rows, preds = [], {}
for name, pipe in models.items():
    m_test, p_test = evaluate(pipe, X_test, y_test)
    m_train, _ = evaluate(pipe, X_train, y_train)
    preds[name] = p_test
    rows.append({
        "Modèle": name,
        "MAE": m_test["MAE"], "MSE": m_test["MSE"],
        "RMSE": m_test["RMSE"], "R2": m_test["R2"],
        "R2 (train)": m_train["R2"],
        "RMSE (CV)": cv_rmse[name],
    })

results = pd.DataFrame(rows).set_index("Modèle")
print("\nTableau comparatif (jeu de test ; cible en x 100 000 USD) :")
print(results.round(4).to_string())
results.round(5).to_csv(os.path.join("outputs", "metrics_comparison.csv"), encoding="utf-8-sig")
print("   [csv] outputs/metrics_comparison.csv")

res_usd = results[["MAE", "RMSE"]] * TARGET_SCALE
print("\nMAE et RMSE exprimés en dollars :")
print(res_usd.round(0).astype(int).to_string())

# Graphique comparatif des métriques
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
    sns.barplot(x=results.index, y=results[metric], ax=ax, palette="deep")
    ax.set_title(metric)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(results[metric]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Comparaison des modèles sur le jeu de test", fontsize=14)
save_fig("10_comparaison_modeles.png")

# --- Graphique résiduel du modèle retenu
y_pred = preds[best_name]
residus = y_test.values - y_pred

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].scatter(y_pred, residus, alpha=0.3, s=12, color="#4C72B0")
axes[0].axhline(0, color="red", lw=1.5, ls="--")
axes[0].set_xlabel("Valeurs prédites (x 100 000 USD)")
axes[0].set_ylabel("Résidus (réel - prédit)")
axes[0].set_title(f"Prédictions vs résidus - {best_name}")

sns.histplot(residus, bins=50, kde=True, ax=axes[1], color="#55A868")
axes[1].axvline(0, color="red", lw=1.5, ls="--")
axes[1].set_xlabel("Résidu")
axes[1].set_title("Distribution des erreurs")

axes[2].scatter(y_test, y_pred, alpha=0.3, s=12, color="#C44E52")
lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[2].plot(lim, lim, "k--", lw=1.5, label="Prédiction parfaite")
axes[2].set_xlabel("Valeurs réelles")
axes[2].set_ylabel("Valeurs prédites")
axes[2].set_title("Réel vs prédit")
axes[2].legend()
save_fig("11_graphique_residuel.png")

# Résidus de tous les modèles (comparaison)
fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), sharey=True)
for ax, (name, p) in zip(axes, preds.items()):
    ax.scatter(p, y_test.values - p, alpha=0.25, s=10)
    ax.axhline(0, color="red", ls="--")
    ax.set_title(name)
    ax.set_xlabel("Valeurs prédites")
axes[0].set_ylabel("Résidus")
save_fig("12_residus_tous_modeles.png")

titre("3.1 INTERPRÉTATION ANALYTIQUE")
best = results.loc[best_name]
biais = residus.mean()
ecart_type = residus.std()
dans_1rmse = np.mean(np.abs(residus) <= best["RMSE"]) * 100
ecart_train_test = best["R2 (train)"] - best["R2"]

print(f"""Modèle retenu : {best_name}
 - R2 test = {best['R2']:.3f} : le modèle explique {best['R2'] * 100:.1f} % de la variance
   de la valeur des logements sur des données jamais vues.
 - MAE = {best['MAE']:.3f} (~ {best['MAE'] * TARGET_SCALE:,.0f} USD) : erreur absolue moyenne.
 - RMSE = {best['RMSE']:.3f} (~ {best['RMSE'] * TARGET_SCALE:,.0f} USD) : supérieur à la MAE car
   il pénalise davantage les grosses erreurs ; l'écart MAE/RMSE indique la présence
   d'erreurs ponctuelles élevées.
 - MSE = {best['MSE']:.4f} (en (100 k USD)^2), métrique optimisée par les moindres carrés.
 - Biais moyen des résidus = {biais:+.4f} (proche de 0 : pas de sous/sur-estimation
   systématique) ; écart-type des résidus = {ecart_type:.3f}.
 - {dans_1rmse:.1f} % des prédictions ont une erreur inférieure à 1 RMSE.
 - Écart R2 train - test = {ecart_train_test:.3f} : {"surapprentissage notable (le modèle mémorise une partie du train)" if ecart_train_test > 0.10 else "généralisation satisfaisante"}.

Lecture du graphique résiduel :
 - Les résidus sont centrés autour de 0 -> modèle globalement non biaisé.
 - Une forme en entonnoir (dispersion croissante avec la valeur prédite) indique de
   l'hétéroscédasticité : l'erreur absolue augmente pour les logements chers.
 - La distribution des erreurs est approximativement symétrique avec des queues
   épaisses (quelques grosses erreurs).

Comparaison : la Régression Linéaire sert de référence (baseline) ; elle suppose des
relations linéaires et ne capture pas l'effet géographique non linéaire. Les modèles
d'arbres captent ces interactions, d'où de meilleures performances, au prix d'une
moindre interprétabilité pour la forêt.""")

# ============================================================================
# 4. SAUVEGARDE
# ============================================================================
titre("4. SAUVEGARDE DU MODÈLE ET DES MÉTADONNÉES")
joblib.dump(best_model, os.path.join("models", "best_model.joblib"))
print("   [modèle] models/best_model.joblib (Pipeline complet : imputer + scaler + modèle)")

metadata = {
    "model_name": best_name,
    "features": FEATURES,
    "target": TARGET,
    "target_scale": TARGET_SCALE,
    "unit": "USD",
    "ranges": {
        c: {
            "min": float(df[c].min()),
            "max": float(df[c].max()),
            "median": float(df[c].median()),
            "mean": float(df[c].mean()),
        } for c in FEATURES
    },
    "metrics": {k: float(best[k]) for k in ["MAE", "MSE", "RMSE", "R2"]},
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}
with open(os.path.join("models", "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)
print("   [meta] models/metadata.json")

# Test de rechargement + prédiction d'exemple
reloaded = joblib.load(os.path.join("models", "best_model.joblib"))
exemple = pd.DataFrame([{
    "MedInc": 5.2, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.1,
    "Population": 1500, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25,
}])[FEATURES]
val = float(reloaded.predict(exemple)[0])
print(f"\nTest de rechargement OK. Prédiction exemple : {val:.3f} "
      f"-> {val * TARGET_SCALE:,.0f} USD")

titre("TERMINÉ : images/, outputs/ et models/ sont prêts pour l'API (Partie 3)")
