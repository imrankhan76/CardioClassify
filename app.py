import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
}

GENDER_LABEL_TO_CODE = {"female": 1, "male": 2}
GENDER_CODE_TO_LABEL = {code: label.title() for label, code in GENDER_LABEL_TO_CODE.items()}

REQUIRED_COLUMNS = [
    "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active",
]
NUMERIC_COLUMNS = REQUIRED_COLUMNS
MODEL_FEATURES = [
    "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "bmi",
]

LEVELS = {1: "Normal", 2: "Above normal", 3: "Well above normal"}

# Palette
INK = "#12263A"
TEAL = "#0E7C86"
CORAL = "#E4572E"
MIST = "#F4F7F8"
LINE = "#DCE4E8"
MUTED = "#5B6B79"

st.set_page_config(
    page_title="Cardiovascular Risk Classifier",
    page_icon="❤️",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Manrope', system-ui, sans-serif;
        color: {INK};
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{visibility: hidden; height: 0;}}
    [data-testid="stSidebar"] {{display: none;}}
    .block-container {{max-width: 1100px; padding: 2rem 1.5rem 3rem;}}

    /* Header */
    .topbar {{display:flex; align-items:center; justify-content:space-between;
              padding-bottom: 1.1rem; border-bottom: 1px solid {LINE}; margin-bottom: 1.2rem;}}
    .brand {{font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em;}}
    .brand span {{color: {TEAL};}}
    .tagline {{color: {MUTED}; font-size: .9rem;}}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{gap: 6px; border-bottom: 1px solid {LINE};}}
    .stTabs [data-baseweb="tab"] {{
        height: 44px; padding: 0 18px; font-weight: 600; color: {MUTED};
        border-radius: 10px 10px 0 0;
    }}
    .stTabs [aria-selected="true"] {{color: {TEAL};}}
    .stTabs [data-baseweb="tab-highlight"] {{background-color: {TEAL}; height: 3px;}}

    /* Metrics */
    [data-testid="stMetric"] {{
        background: {MIST}; border: 1px solid {LINE};
        padding: 16px 18px; border-radius: 12px;
    }}
    [data-testid="stMetricLabel"] {{color: {MUTED}; font-weight: 600;}}
    [data-testid="stMetricValue"] {{font-weight: 800; letter-spacing: -0.02em;}}

    /* Headings */
    h2, h3 {{letter-spacing: -0.02em; font-weight: 800;}}
    .section-title {{font-size: 1.15rem; font-weight: 800; margin: 1.6rem 0 .6rem;}}
    .lead {{font-size: 1.05rem; color: {MUTED}; max-width: 70ch; line-height: 1.65;}}

    /* Best model banner */
    .best {{
        display:flex; align-items:center; gap: 14px; background: {INK}; color: #fff;
        border-radius: 14px; padding: 18px 22px; margin: 1rem 0;
    }}
    .best .score {{font-size: 2rem; font-weight: 800; color: #6FD6DE; letter-spacing:-0.02em;}}
    .best .name {{font-weight: 700; font-size: 1.05rem;}}
    .best .sub {{color: #A9B8C6; font-size: .85rem;}}

    /* Prediction result */
    .result {{border-radius: 16px; padding: 24px; border: 1px solid {LINE}; background: #fff;}}
    .result.pos {{border-left: 6px solid {CORAL};}}
    .result.neg {{border-left: 6px solid {TEAL};}}
    .result .verdict {{font-size: 1.5rem; font-weight: 800; letter-spacing:-0.02em;}}
    .result .prob {{font-size: 2.6rem; font-weight: 800; letter-spacing:-0.03em;}}
    .bar {{height: 10px; background: {LINE}; border-radius: 99px; overflow: hidden; margin-top: 10px;}}
    .bar > div {{height: 100%; border-radius: 99px;}}
    .small {{color: {MUTED}; font-size: .85rem;}}

    /* Buttons */
    .stButton > button, .stFormSubmitButton > button {{
        background: {TEAL}; color: #fff; border: 0; border-radius: 10px;
        font-weight: 700; padding: .6rem 1.4rem;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{background: #0A636B; color:#fff;}}
    .stDownloadButton > button {{border-radius: 10px; font-weight: 700;}}

    .note {{color: {MUTED}; font-size: .82rem; border-top: 1px solid {LINE};
            margin-top: 2.5rem; padding-top: 1rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Data / model helpers
# ----------------------------------------------------------------------------
@st.cache_data
def load_metrics() -> pd.DataFrame:
    path = RESULTS_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_audit() -> dict:
    path = RESULTS_DIR / "cleaning_audit.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_raw() -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "raw" / "cardio_train.csv"
    return pd.read_csv(path, sep=";") if path.exists() else pd.DataFrame()


@st.cache_resource
def load_model(model_name: str):
    path = MODELS_DIR / MODEL_FILES[model_name]
    return joblib.load(path) if path.exists() else None


def add_gender_labels(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    if "gender" not in display.columns:
        return display
    codes = pd.to_numeric(display["gender"], errors="coerce")
    labels = codes.map(GENDER_CODE_TO_LABEL).fillna("Unknown")
    pos = display.columns.get_loc("gender")
    display = display.drop(columns=["gender"])
    display.insert(pos, "Gender", labels)
    return display


def validate_and_engineer(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        return pd.DataFrame(), errors
    if "age_years" not in frame.columns and "age" not in frame.columns:
        errors.append("Missing age column: provide either age_years or age (in days).")
        return pd.DataFrame(), errors

    data = frame[REQUIRED_COLUMNS].copy()
    normalized_gender = data["gender"].map(
        lambda v: GENDER_LABEL_TO_CODE.get(str(v).strip().lower(), v)
    )
    data["gender"] = pd.to_numeric(normalized_gender, errors="coerce")
    for column in NUMERIC_COLUMNS:
        coerced = data[column] if column == "gender" else pd.to_numeric(data[column], errors="coerce")
        invalid = int(coerced.isna().sum())
        if invalid:
            errors.append(f"{column}: {invalid} row(s) contain missing or non-numeric values.")
        data[column] = coerced

    age_column = "age_years" if "age_years" in frame.columns else "age"
    age_values = pd.to_numeric(frame[age_column], errors="coerce")
    invalid_age = int(age_values.isna().sum())
    if invalid_age:
        errors.append(f"{age_column}: {invalid_age} row(s) contain missing or non-numeric values.")

    provided_bmi = None
    if "bmi" in frame.columns:
        provided_bmi = pd.to_numeric(frame["bmi"], errors="coerce")
        invalid_bmi = int(provided_bmi.isna().sum())
        if invalid_bmi:
            errors.append(f"bmi: {invalid_bmi} row(s) contain missing or non-numeric values.")

    if errors:
        return pd.DataFrame(), errors

    age_years = age_values if age_column == "age_years" else age_values / 365.25
    height_m = data["height"].where(data["height"] > 0) / 100.0
    calculated_bmi = data["weight"] / height_m.pow(2)
    if provided_bmi is not None:
        matches = np.isclose(provided_bmi.to_numpy(), calculated_bmi.to_numpy(), rtol=1e-3, atol=1e-2)
        if not matches.all():
            errors.append(
                f"bmi: {int((~matches).sum())} row(s) do not match weight / height^2 "
                "within rounding tolerance."
            )
            return pd.DataFrame(), errors

    engineered = pd.DataFrame({
        "age_years": age_years,
        "gender": data["gender"],
        "height": data["height"],
        "weight": data["weight"],
        "ap_hi": data["ap_hi"],
        "ap_lo": data["ap_lo"],
        "cholesterol": data["cholesterol"],
        "gluc": data["gluc"],
        "smoke": data["smoke"],
        "alco": data["alco"],
        "active": data["active"],
        "bmi": calculated_bmi,
    })

    valid_mask = (
        engineered["age_years"].between(18, 100)
        & engineered["height"].between(120, 220)
        & engineered["weight"].between(30, 200)
        & engineered["ap_hi"].between(70, 250)
        & engineered["ap_lo"].between(40, 150)
        & engineered["ap_hi"].ge(engineered["ap_lo"])
        & engineered["gender"].isin([1, 2])
        & engineered["cholesterol"].isin([1, 2, 3])
        & engineered["gluc"].isin([1, 2, 3])
        & engineered["smoke"].isin([0, 1])
        & engineered["alco"].isin([0, 1])
        & engineered["active"].isin([0, 1])
        & engineered["bmi"].notna()
    )

    invalid_rows = int((~valid_mask).sum())
    if invalid_rows:
        row_numbers = (valid_mask[~valid_mask].index + 2).tolist()
        preview = ", ".join(str(n) for n in row_numbers[:10])
        if len(row_numbers) > 10:
            preview += f", and {len(row_numbers) - 10} more"
        errors.append(
            f"{invalid_rows} row(s) failed the validity checks (CSV line numbers: {preview})."
        )
        return pd.DataFrame(), errors

    return engineered[MODEL_FEATURES], errors


def get_prediction(model_name: str, engineered: pd.DataFrame) -> tuple[list[int], list[float]]:
    model = load_model(model_name)
    if model is None:
        raise FileNotFoundError(f"The saved model {MODEL_FILES[model_name]} was not found.")

    preprocessor = model.named_steps.get("preprocessor")
    expected = getattr(preprocessor, "feature_names_in_", None)
    if expected is None:
        raise ValueError(f"{model_name} does not expose its trained feature schema.")
    expected = list(expected)
    if set(engineered.columns) != set(expected):
        raise ValueError(
            f"Input features do not match the saved {model_name} model. Expected: {expected}"
        )

    model_input = engineered.loc[:, expected]
    predictions = model.predict(model_input).astype(int).tolist()
    probabilities = model.predict_proba(model_input)[:, 1].astype(float).tolist()
    return predictions, probabilities


def result_card(prediction: int, probability: float, model_name: str) -> str:
    positive = prediction == 1
    color = CORAL if positive else TEAL
    verdict = "Disease pattern recorded" if positive else "No disease pattern recorded"
    return f"""
    <div class="result {'pos' if positive else 'neg'}">
        <div class="small">{model_name}</div>
        <div class="verdict">{verdict}</div>
        <div class="prob" style="color:{color}">{probability:.1%}</div>
        <div class="small">Probability of the positive class</div>
        <div class="bar"><div style="width:{probability*100:.1f}%; background:{color}"></div></div>
    </div>
    """


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div class="brand">Cardio<span>Classify</span></div>
        <div class="tagline">Logistic Regression · Decision Tree · Random Forest</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_overview, tab_data, tab_models, tab_predict = st.tabs(
    ["Overview", "Dataset", "Models", "Predict"]
)

metrics = load_metrics()
audit = load_audit()

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tab_overview:
    st.markdown("## Predicting cardiovascular disease from routine health data")
    st.markdown(
        '<p class="lead">This project compares three classifiers on a public dataset of '
        "70,000 patient records. Each model predicts whether a patient has cardiovascular "
        "disease using age, body measurements, blood pressure, lab categories, and lifestyle habits.</p>",
        unsafe_allow_html=True,
    )

    source_rows = audit.get("initial_rows", 70000)
    clean_rows = audit.get("remaining_rows", 68612)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source records", f"{source_rows:,}")
    c2.metric("After cleaning", f"{clean_rows:,}")
    c3.metric("Models compared", "3")
    c4.metric("Test split", "20%")

    if not metrics.empty:
        best = metrics.sort_values("roc_auc", ascending=False).iloc[0]
        st.markdown(
            f"""
            <div class="best">
                <div class="score">{best['roc_auc']:.3f}</div>
                <div>
                    <div class="name">{best['model']} has the best ROC-AUC</div>
                    <div class="sub">Measured on the held-out test set</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander("How the models were built", expanded=True):
            st.markdown(
                "- 80/20 stratified train/test split (random state 42)\n"
                "- 5-fold stratified cross-validation on training data only\n"
                "- Median imputation and standard scaling inside pipelines\n"
                "- One-hot encoding for categorical features\n"
                "- Hyperparameters tuned with GridSearchCV on ROC-AUC"
            )
    with col_b:
        with st.expander("Limitations", expanded=True):
            st.markdown(
                "- The dataset is educational and may not represent the wider population\n"
                "- Cleaning thresholds are project conventions\n"
                "- Results depend on the fixed train/test split\n"
                "- No external clinical validation was performed"
            )

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
with tab_data:
    st.markdown("## Dataset")
    st.markdown(
        "Source: [Cardiovascular Disease Dataset on Kaggle]"
        "(https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)"
    )

    raw = load_raw()
    if raw.empty:
        st.info("Place the original file at `data/raw/cardio_train.csv` to see dataset details.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(raw):,}")
        c2.metric("Columns", len(raw.columns))
        c3.metric("Missing values", int(raw.isna().sum().sum()))

        left, right = st.columns([1, 1])
        with left:
            st.markdown('<div class="section-title">Target distribution</div>', unsafe_allow_html=True)
            dist = (
                raw["cardio"].value_counts().sort_index()
                .rename(index={0: "No disease", 1: "Disease"})
                .rename_axis("Class").reset_index(name="Patients")
            )
            chart = (
                alt.Chart(dist)
                .mark_bar(cornerRadiusEnd=6, size=46)
                .encode(
                    x=alt.X("Class:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Patients:Q", title=None),
                    color=alt.Color(
                        "Class:N", legend=None,
                        scale=alt.Scale(domain=["No disease", "Disease"], range=[TEAL, CORAL]),
                    ),
                    tooltip=["Class", "Patients"],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)

        with right:
            st.markdown('<div class="section-title">Cleaning audit</div>', unsafe_allow_html=True)
            if audit:
                a1, a2 = st.columns(2)
                a1.metric("Before", f"{audit['initial_rows']:,}")
                a2.metric("After", f"{audit['remaining_rows']:,}")
                st.metric("Removed as invalid or inconsistent",
                          f"{audit['invalid_or_inconsistent_rows_removed']:,}")
                st.caption(audit.get("cleaning_note", ""))
            else:
                st.caption("Cleaning audit file not found.")

        with st.expander("Preview first 10 rows"):
            st.dataframe(add_gender_labels(raw.head(10)), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
with tab_models:
    st.markdown("## Model comparison")

    if metrics.empty:
        st.error(
            "Model comparison results were not found. Run `python src/run_project.py` "
            "from the project folder."
        )
    else:
        score_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        pretty = {
            "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
            "f1_score": "F1", "roc_auc": "ROC-AUC",
        }

        long = (
            metrics.melt(id_vars="model", value_vars=score_cols, var_name="Metric", value_name="Score")
            .assign(Metric=lambda d: d["Metric"].map(pretty))
        )
        chart = (
            alt.Chart(long)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Metric:N", title=None, sort=list(pretty.values()),
                        axis=alt.Axis(labelAngle=0)),
                xOffset="model:N",
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.5, 0.9]), title=None),
                color=alt.Color(
                    "model:N", title=None,
                    scale=alt.Scale(
                        domain=["Random Forest", "Logistic Regression", "Decision Tree"],
                        range=[TEAL, INK, "#9AB3C2"],
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)

        st.markdown('<div class="section-title">Scores</div>', unsafe_allow_html=True)
        table = metrics[["model"] + score_cols + ["cv_roc_auc"]].rename(
            columns={**pretty, "model": "Model", "cv_roc_auc": "CV ROC-AUC"}
        )
        st.dataframe(
            table.style.format({c: "{:.4f}" for c in table.columns if c != "Model"})
            .highlight_max(subset=[c for c in table.columns if c != "Model"], color="#CDEFF1"),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("The highlighted cell marks the best score in each column.")

        leaders = []
        for col in score_cols:
            row = metrics.loc[metrics[col].idxmax()]
            leaders.append(f"**{pretty[col]}**: {row['model']} ({row[col]:.4f})")
        st.markdown("  \n".join(leaders))

# ----------------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------------
with tab_predict:
    st.markdown("## Predict")
    model_name = st.selectbox("Model", list(MODEL_FILES.keys()))

    sub_manual, sub_csv = st.tabs(["Single patient", "Upload CSV"])

    with sub_manual:
        with st.form("manual_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Patient**")
                age = st.number_input("Age (years)", 18, 100, 50)
                gender_label = st.selectbox("Gender", ["Male", "Female"])
                height = st.number_input("Height (cm)", 120, 220, 170)
                weight = st.number_input("Weight (kg)", 30, 200, 75)
            with c2:
                st.markdown("**Vitals and labs**")
                ap_hi = st.number_input("Systolic pressure", 70, 250, 120)
                ap_lo = st.number_input("Diastolic pressure", 40, 150, 80)
                cholesterol = st.selectbox("Cholesterol", [1, 2, 3], format_func=LEVELS.get)
                gluc = st.selectbox("Glucose", [1, 2, 3], format_func=LEVELS.get)
            with c3:
                st.markdown("**Lifestyle**")
                smoke = st.toggle("Smoker")
                alco = st.toggle("Drinks alcohol")
                active = st.toggle("Physically active", value=True)

            submitted = st.form_submit_button("Run prediction")

        if submitted:
            if ap_hi < ap_lo:
                st.error("Systolic pressure must be greater than or equal to diastolic pressure.")
            else:
                bmi = weight / ((height / 100.0) ** 2)
                engineered = pd.DataFrame([{
                    "age_years": age,
                    "gender": GENDER_LABEL_TO_CODE[gender_label.lower()],
                    "height": height,
                    "weight": weight,
                    "ap_hi": ap_hi,
                    "ap_lo": ap_lo,
                    "cholesterol": cholesterol,
                    "gluc": gluc,
                    "smoke": int(smoke),
                    "alco": int(alco),
                    "active": int(active),
                    "bmi": bmi,
                }])[MODEL_FEATURES]

                try:
                    pred, prob = get_prediction(model_name, engineered)
                except Exception as exc:
                    st.error(f"Prediction could not be generated: {exc}")
                else:
                    r1, r2 = st.columns([2, 1])
                    r1.markdown(result_card(pred[0], prob[0], model_name), unsafe_allow_html=True)
                    r2.metric("BMI (calculated)", f"{bmi:.1f}")

    with sub_csv:
        st.caption(
            "Required columns: age_years (or age in days), gender, height (cm), weight (kg), "
            "ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active. "
            "Gender accepts 1 = Female, 2 = Male, or the words female / male. "
            "BMI is calculated automatically."
        )
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

        if uploaded is not None:
            try:
                upload = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV: {exc}")
                upload = None

            if upload is not None:
                engineered, errors = validate_and_engineer(upload)
                if errors:
                    for error in errors:
                        st.error(error)
                else:
                    try:
                        predictions, probabilities = get_prediction(model_name, engineered)
                    except Exception as exc:
                        st.error(f"Prediction could not be generated: {exc}")
                    else:
                        output = upload.copy()
                        output["Predicted_Class"] = predictions
                        output["Prediction"] = [
                            "Disease recorded" if v == 1 else "No disease recorded" for v in predictions
                        ]
                        output["Positive_Class_Probability"] = probabilities

                        n_pos = int(sum(predictions))
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Records scored", f"{len(output):,}")
                        m2.metric("Disease recorded", f"{n_pos:,}")
                        m3.metric("Average probability", f"{np.mean(probabilities):.1%}")

                        st.dataframe(
                            add_gender_labels(output),
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "Positive_Class_Probability": st.column_config.ProgressColumn(
                                    "Probability", min_value=0.0, max_value=1.0, format="%.2f"
                                )
                            },
                        )
                        st.download_button(
                            "Download predictions",
                            data=output.to_csv(index=False).encode("utf-8"),
                            file_name="cardiovascular_predictions.csv",
                            mime="text/csv",
                        )

# ----------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="note"><strong>Academic use only.</strong> This app demonstrates machine learning '
    "classification. It is not a medical diagnostic tool and does not replace professional medical advice.</div>",
    unsafe_allow_html=True,
)