# Détection et Prédiction du Diabète par Machine Learning et Deep Learning

Projet de Fin d'Études — Master Ingénierie de Décision

**Étudiant :** Aimad El Ariss El Idrissi
**Encadrant :** Pr. SAHID Abdelkebir

## Objectif du projet

Comparer l'efficacité des approches de Machine Learning et de Deep Learning pour la détection précoce du diabète, sur des données médicales tabulaires, en termes d'accuracy, de sensibilité et d'AUC-ROC.

## Structure du dépôt

```text
PFE/
├── Sprint1/                     Préparation des Données
├── Sprint2/                     Machine Learning : Régression Logistique, KNN, Random Forest, XGBoost
├── Sprint3/                     Deep Learning : MLP, MLP optimisé (Batch Norm + Dropout)
├── Sprint4/                     Interprétabilité (SHAP)
├── Application Streamlit/       Interface de démonstration
└── Rapport_AIMAD.pdf            Rapport final du PFE
```

## Dataset

- **Diabetes Health Indicators (CDC BRFSS 2015)** — variables comportementales et médicales
- Fichiers `diabetes_train.csv` et `diabetes_test.csv` dérivés du dataset original après prétraitement

## Modèles développés

**Machine Learning :** Régression Logistique, K-Nearest Neighbors, Random Forest, XGBoost
**Deep Learning :** MLP, MLP optimisé (Batch Normalization + Dropout)

## Interprétabilité

Analyse SHAP (SHapley Additive exPlanations) pour expliquer les prédictions du meilleur modèle identifié.

## Lancer l'application Streamlit

```bash
cd "Application Streamlit"
pip install -r requirements.txt
streamlit run app.py
```

## Rapport

Le rapport complet du projet est disponible à la racine du dépôt : `Rapport_AIMAD.pdf`.
