# =============================================================================
# app.py — Interface de démonstration Streamlit
# PFE  — Détection et prédiction du diabète
# Aimad El Ariss El Idrissi — Encadrant : Pr. SAHID Abdelkebir
# =============================================================================
#
# Choix technique : j'ai opté pour le réentraînement du modèle au lancement
# de l'application plutôt que de charger un fichier .pkl externe.
# Raison : c'est plus simple à déployer (pas de fichier modèle à gérer
# séparément), et surtout c'est exactement ce que j'ai fait dans les sprints
# précédents — les mêmes hyperparamètres, le même SMOTE, le même SEED.
# Grâce à st.cache_resource, le modèle n'est entraîné qu'une seule fois
# au démarrage, pas à chaque interaction de l'utilisateur.
#
# =============================================================================

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

# ── Configuration de la page ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Détection du Diabète — PFE",
    page_icon="🩺",
    layout="wide"
)

# ── Constantes (mêmes valeurs que dans tous les sprints précédents) ───────────
SEED = 42
TARGET = 'Diabetes_binary'
COLS_TO_SCALE = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']

FEATURE_NAMES = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
]


# ── Chargement et entraînement du modèle (mis en cache) ──────────────────────
# st.cache_resource : le modèle est partagé entre toutes les sessions et
# n'est recalculé qu'une seule fois au démarrage du serveur.
@st.cache_resource
def load_model_and_scaler():
    """
    Charge les données, applique le même prétraitement que Sprint 1,
    réentraîne le XGBoost avec les hyperparamètres du Sprint 4,
    et retourne le modèle, le scaler et les données d'entraînement
    (nécessaires pour initialiser le TreeExplainer SHAP).
    """
    # Chargement des données prétraitées issues du Sprint 1
    train_df = pd.read_csv('diabetes_train.csv')
    test_df  = pd.read_csv('diabetes_test.csv')

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    # Application de SMOTE (même protocole que Sprint 2 et Sprint 4)
    smote = SMOTE(random_state=SEED)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # Entraînement du XGBoost avec les hyperparamètres tuned du Sprint 2/4
    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric='logloss',
        random_state=SEED,
        n_jobs=-1
    )
    xgb_model.fit(X_train_sm, y_train_sm)

    # On réentraîne le scaler sur les données brutes originales (avant SMOTE)
    # pour pouvoir transformer les entrées utilisateur de la même façon.
    # Le scaler est fitté sur X_train brut (non rééchantilonné)
    raw_train_df = pd.read_csv('diabetes_train.csv')
    X_raw = raw_train_df.drop(columns=[TARGET])
    scaler = StandardScaler()
    scaler.fit(X_raw[COLS_TO_SCALE])

    return xgb_model, scaler, X_train_sm


# ── Titre et introduction ─────────────────────────────────────────────────────
st.title("🩺 Détection et Prédiction du Diabète")
st.markdown("""
**Application de démonstration**  
Cette interface utilise un modèle **XGBoost** entraîné sur le dataset CDC Diabetes Health Indicators
(253 680 observations, 21 variables médicales et comportementales).  
Renseignez les informations du patient ci-dessous pour obtenir une prédiction et une explication.
""")
st.divider()

# ── Chargement du modèle ──────────────────────────────────────────────────────
with st.spinner("Chargement du modèle en cours..."):
    try:
        xgb_model, scaler, X_train_sm = load_model_and_scaler()
        st.success("✅ Modèle prêt.")
    except FileNotFoundError:
        st.error(
            "❌ Fichiers `diabetes_train.csv` et `diabetes_test.csv` introuvables. "
            "Assurez-vous que ces fichiers (produits par le Sprint 1) sont dans le même dossier que app.py."
        )
        st.stop()

st.divider()

# ── Formulaire de saisie des 21 features ─────────────────────────────────────
st.subheader("📋 Données du patient")

# J'organise les features en 3 sections logiques pour que ce soit plus lisible.
# Section 1 : Antécédents médicaux
st.markdown("#### 🏥 Antécédents et conditions médicales")
col1, col2, col3 = st.columns(3)

with col1:
    HighBP = st.selectbox(
        "Hypertension artérielle (HighBP)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Le patient a-t-il une pression artérielle élevée ?"
    )
    HighChol = st.selectbox(
        "Cholestérol élevé (HighChol)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non"
    )
    CholCheck = st.selectbox(
        "Bilan cholestérol (5 dernières années)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Le patient a-t-il fait un bilan cholestérol au cours des 5 dernières années ?"
    )

with col2:
    Stroke = st.selectbox(
        "Antécédent d'AVC (Stroke)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non"
    )
    HeartDiseaseorAttack = st.selectbox(
        "Maladie coronarienne ou infarctus",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non"
    )
    DiffWalk = st.selectbox(
        "Difficulté à marcher (DiffWalk)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Difficulté à marcher ou à monter des escaliers ?"
    )

with col3:
    AnyHealthcare = st.selectbox(
        "Couverture santé (AnyHealthcare)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Le patient a-t-il une assurance ou couverture médicale ?"
    )
    NoDocbcCost = st.selectbox(
        "Renonciation aux soins pour raisons financières",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Le patient a-t-il renoncé à consulter un médecin pour des raisons financières ?"
    )
    BMI = st.slider(
        "IMC — Indice de Masse Corporelle (BMI)",
        min_value=10.0, max_value=100.0, value=27.0, step=0.5,
        help="Indice de masse corporelle (kg/m²)"
    )

# Section 2 : État de santé général
st.markdown("#### 📊 État de santé général")
col4, col5, col6 = st.columns(3)

with col4:
    GenHlth = st.slider(
        "Santé générale (GenHlth)",
        min_value=1, max_value=5, value=3,
        help="1 = Excellente | 2 = Très bonne | 3 = Bonne | 4 = Moyenne | 5 = Médiocre"
    )
    MentHlth = st.slider(
        "Jours de mauvaise santé mentale (MentHlth)",
        min_value=0, max_value=30, value=0,
        help="Nombre de jours de mauvaise santé mentale au cours des 30 derniers jours"
    )

with col5:
    PhysHlth = st.slider(
        "Jours de mauvaise santé physique (PhysHlth)",
        min_value=0, max_value=30, value=0,
        help="Nombre de jours de mauvaise santé physique au cours des 30 derniers jours"
    )
    Age = st.slider(
        "Catégorie d'âge (Age)",
        min_value=1, max_value=13, value=7,
        help="1=18-24 ans | 2=25-29 | 3=30-34 | 4=35-39 | 5=40-44 | 6=45-49 | "
             "7=50-54 | 8=55-59 | 9=60-64 | 10=65-69 | 11=70-74 | 12=75-79 | 13=80+ ans"
    )

with col6:
    Education = st.slider(
        "Niveau d'éducation (Education)",
        min_value=1, max_value=6, value=4,
        help="1=Jamais scolarisé | 2=Primaire | 3=Collège | 4=Lycée | 5=Études sup. partielles | 6=Diplômé du supérieur"
    )
    Income = st.slider(
        "Niveau de revenu (Income)",
        min_value=1, max_value=8, value=5,
        help="1=< 10 000$ | 2=10-15k | 3=15-20k | 4=20-25k | 5=25-35k | 6=35-50k | 7=50-75k | 8=> 75 000$"
    )

# Section 3 : Mode de vie
st.markdown("#### 🏃 Mode de vie et habitudes")
col7, col8, col9 = st.columns(3)

with col7:
    Smoker = st.selectbox(
        "Fumeur (Smoker)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="A fumé au moins 100 cigarettes dans sa vie ?"
    )
    PhysActivity = st.selectbox(
        "Activité physique (PhysActivity)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Activité physique pratiquée au cours des 30 derniers jours (hors travail)"
    )

with col8:
    Fruits = st.selectbox(
        "Consommation de fruits (Fruits)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Consomme des fruits au moins une fois par jour ?"
    )
    Veggies = st.selectbox(
        "Consommation de légumes (Veggies)",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Consomme des légumes au moins une fois par jour ?"
    )

with col9:
    HvyAlcoholConsump = st.selectbox(
        "Consommation excessive d'alcool",
        options=[0, 1],
        format_func=lambda x: "Oui" if x == 1 else "Non",
        help="Homme : > 14 verres/semaine | Femme : > 7 verres/semaine"
    )
    Sex = st.selectbox(
        "Sexe",
        options=[0, 1],
        format_func=lambda x: "Homme" if x == 1 else "Femme"
    )

st.divider()

# ── Bouton de prédiction ──────────────────────────────────────────────────────
predict_btn = st.button("🔍 Lancer la prédiction", type="primary", use_container_width=True)

if predict_btn:

    # ── Construction du vecteur de features dans le bon ordre ────────────────
    # L'ordre DOIT correspondre exactement à celui des colonnes dans X_train
    patient_raw = pd.DataFrame([{
        'HighBP': float(HighBP),
        'HighChol': float(HighChol),
        'CholCheck': float(CholCheck),
        'BMI': float(BMI),
        'Smoker': float(Smoker),
        'Stroke': float(Stroke),
        'HeartDiseaseorAttack': float(HeartDiseaseorAttack),
        'PhysActivity': float(PhysActivity),
        'Fruits': float(Fruits),
        'Veggies': float(Veggies),
        'HvyAlcoholConsump': float(HvyAlcoholConsump),
        'AnyHealthcare': float(AnyHealthcare),
        'NoDocbcCost': float(NoDocbcCost),
        'GenHlth': float(GenHlth),
        'MentHlth': float(MentHlth),
        'PhysHlth': float(PhysHlth),
        'DiffWalk': float(DiffWalk),
        'Sex': float(Sex),
        'Age': float(Age),
        'Education': float(Education),
        'Income': float(Income),
    }])

    # ── Prétraitement : standardisation des mêmes colonnes que Sprint 1 ──────
    # Seules les 7 colonnes continues/ordinales sont standardisées — les binaires restent à 0/1
    patient_scaled = patient_raw.copy()
    patient_scaled[COLS_TO_SCALE] = scaler.transform(patient_raw[COLS_TO_SCALE])

    # ── Prédiction ────────────────────────────────────────────────────────────
    proba = xgb_model.predict_proba(patient_scaled)[0, 1]
    prediction = int(proba >= 0.5)

    st.divider()
    st.subheader("🎯 Résultat de la prédiction")

    col_res1, col_res2 = st.columns(2)
    with col_res1:
        if prediction == 1:
            st.error("### 🔴 Diabétique")
            st.metric(
                label="Probabilité d'être diabétique",
                value=f"{proba * 100:.1f}%"
            )
        else:
            st.success("### 🟢 Non diabétique")
            st.metric(
                label="Probabilité d'être diabétique",
                value=f"{proba * 100:.1f}%"
            )

    with col_res2:
        # Jauge de probabilité simple avec une barre de progression
        st.markdown("**Niveau de risque :**")
        st.progress(float(proba))
        if proba < 0.3:
            st.info("Risque faible")
        elif proba < 0.5:
            st.warning("Risque modéré")
        elif proba < 0.7:
            st.warning("Risque élevé")
        else:
            st.error("Risque très élevé")

    # ── Explication SHAP — top 3 features les plus influentes ────────────────
    st.divider()
    st.subheader("🔎 Explication de la prédiction (SHAP)")
    st.markdown(
        "Les valeurs SHAP indiquent la contribution de chaque variable à la prédiction pour **ce patient précis**. "
        "Une valeur positive pousse vers *Diabétique*, une valeur négative vers *Non diabétique*."
    )

    # TreeExplainer — optimal pour les modèles à base d'arbres (XGBoost inclus)
    # Je passe X_train_sm comme données de fond pour l'explainer
    with st.spinner("Calcul des valeurs SHAP..."):
        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(patient_scaled)

    # shap_vals est un array de shape (1, 21) — on prend la première (et seule) ligne
    shap_series = pd.Series(shap_vals[0], index=FEATURE_NAMES)

    # On trie par valeur absolue pour obtenir les 3 features les plus influentes
    top3 = shap_series.abs().nlargest(3).index.tolist()

    # Labels en français pour l'affichage
    labels_fr = {
        'HighBP': 'Hypertension artérielle',
        'HighChol': 'Cholestérol élevé',
        'CholCheck': 'Bilan cholestérol récent',
        'BMI': 'IMC (Indice de Masse Corporelle)',
        'Smoker': 'Fumeur',
        'Stroke': 'Antécédent d\'AVC',
        'HeartDiseaseorAttack': 'Maladie coronarienne / Infarctus',
        'PhysActivity': 'Activité physique',
        'Fruits': 'Consommation de fruits',
        'Veggies': 'Consommation de légumes',
        'HvyAlcoholConsump': 'Consommation excessive d\'alcool',
        'AnyHealthcare': 'Couverture santé',
        'NoDocbcCost': 'Renonciation aux soins (raisons financières)',
        'GenHlth': 'État de santé général',
        'MentHlth': 'Jours de mauvaise santé mentale',
        'PhysHlth': 'Jours de mauvaise santé physique',
        'DiffWalk': 'Difficulté à marcher',
        'Sex': 'Sexe',
        'Age': 'Catégorie d\'âge',
        'Education': 'Niveau d\'éducation',
        'Income': 'Niveau de revenu',
    }

    st.markdown("**Top 3 variables ayant le plus influencé cette prédiction :**")
    col_s1, col_s2, col_s3 = st.columns(3)
    cols_shap = [col_s1, col_s2, col_s3]

    for i, feat in enumerate(top3):
        val = shap_vals[0][FEATURE_NAMES.index(feat)]
        direction = "↑ vers Diabétique" if val > 0 else "↓ vers Non diabétique"
        couleur = "🔴" if val > 0 else "🟢"

        with cols_shap[i]:
            st.metric(
                label=f"{couleur} {labels_fr.get(feat, feat)}",
                value=f"SHAP = {val:+.4f}",
                delta=direction,
                delta_color="inverse" if val < 0 else "normal"
            )

    # Tableau complet des SHAP values pour les curieux
    with st.expander("📊 Voir toutes les valeurs SHAP (21 features)"):
        df_shap_display = pd.DataFrame({
            'Feature': FEATURE_NAMES,
            'Label': [labels_fr.get(f, f) for f in FEATURE_NAMES],
            'Valeur SHAP': shap_vals[0],
            'Direction': ['↑ Diabétique' if v > 0 else '↓ Non diabétique' for v in shap_vals[0]]
        }).sort_values('Valeur SHAP', key=abs, ascending=False).reset_index(drop=True)

        df_shap_display['Valeur SHAP'] = df_shap_display['Valeur SHAP'].round(4)
        st.dataframe(df_shap_display, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Aimad El Ariss El Idrissi — PFE Master ID | "
    "Encadrant : Pr. SAHID Abdelkebir | "
    "Dataset : CDC Diabetes Health Indicators (Kaggle / CDC BRFSS) | "
    "Modèle : XGBoost (tuned) + SHAP TreeExplainer"
)
