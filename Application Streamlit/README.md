# Détection et Prédiction du Diabète — Interface de Démonstration

Interface Streamlit développée dans le cadre de mon PFE . Elle permet de saisir les données médicales d'un patient et d'obtenir une prédiction du meilleur modèle identifié lors des sprints de modélisation, accompagnée d'une explication basée sur SHAP.

---

## Contexte académique

- **Étudiant :** Aimad El Ariss El Idrissi  
- **Encadrant :** Pr. SAHID Abdelkebir  
- **Formation :** Master Ingénierie de Décision   
- **Sujet PFE :** Détection et prédiction du diabète par des approches de Machine Learning et de Deep Learning  
- **Sprint :** 4/4 — Interprétabilité & Interface de Démonstration 

---

## Ce que fait l'application

L'interface propose trois fonctionnalités principales :

1. **Saisie des données patient** — 21 variables médicales et comportementales issues du dataset CDC Diabetes Health Indicators, organisées en trois sections (antécédents médicaux, état de santé général, mode de vie). Les labels sont en français pour faciliter la lecture.

2. **Prédiction et probabilité** — Le modèle XGBoost retourna une classe (Diabétique / Non diabétique) et la probabilité associée, affichées avec une jauge de risque.

3. **Explication de la prédiction (SHAP)** — Les 3 variables ayant le plus influencé la décision pour ce patient précis sont affichées avec leur valeur SHAP et leur direction (vers "Diabétique" ou vers "Non diabétique"). Un tableau complet des 21 valeurs SHAP est également disponible.

---

## Prérequis

- Python 3.9 ou supérieur
- Les fichiers `diabetes_train.csv` et `diabetes_test.csv` (générés dans le Sprint 1 — prétraitement des données) doivent être présents dans le même dossier que `app.py`

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Lancement

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur à l'adresse `http://localhost:8501`.

---

## Modèle utilisé

Le modèle retenu est un **XGBoost Classifier** (tuned) identifié comme meilleur modèle lors du Sprint 2 (Machine Learning) et confirmé au Sprint 3 (comparaison ML vs Deep Learning). Les hyperparamètres utilisés sont ceux du Sprint 4 :

```python
XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    eval_metric='logloss',
    random_state=42
)
```

Le modèle est entraîné sur les données rééquilibrées par SMOTE (même protocole que les sprints précédents). Le prétraitement appliqué aux entrées utilisateur est identique à celui du Sprint 1 : standardisation (`StandardScaler`) des 7 variables continues/ordinales (`BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`), les 14 variables binaires restant à 0/1.

## Interprétabilité — SHAP

J'utilise `shap.TreeExplainer`, qui est l'explainer optimal pour les modèles à base d'arbres (il calcule des valeurs SHAP exactes, pas une approximation). Pour chaque prédiction, les valeurs SHAP indiquent la contribution individuelle de chaque feature à la décision du modèle.

---

## Dataset

**CDC Diabetes Health Indicators** (Kaggle / CDC BRFSS)  
- 253 680 observations  
- 21 features médicales et comportementales  
- Variable cible : `Diabetes_binary` (0 = Non diabétique, 1 = Diabétique)
