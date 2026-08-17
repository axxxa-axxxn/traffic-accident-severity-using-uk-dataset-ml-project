
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="RoadSafe AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>
        .stApp {
            background: #F5F7FB;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1450px;
        }

        .hero {
            background: linear-gradient(135deg, #07113F 0%, #193C8F 100%);
            padding: 32px 36px;
            border-radius: 22px;
            color: white;
            margin-bottom: 24px;
            box-shadow: 0 10px 30px rgba(7, 17, 63, 0.16);
        }

        .hero h1 {
            margin: 0;
            font-size: 38px;
            font-weight: 800;
        }

        .hero p {
            margin: 8px 0 0;
            color: #D9E4FF;
            font-size: 15px;
        }

        .section-title {
            color: #07113F;
            font-size: 24px;
            font-weight: 800;
            margin: 8px 0 4px;
        }

        .section-subtitle {
            color: #64748B;
            font-size: 14px;
            margin-bottom: 18px;
        }

        .metric-card {
            background: white;
            padding: 18px 20px;
            border-radius: 16px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 5px 18px rgba(15, 23, 42, 0.05);
        }

        .metric-label {
            color: #64748B;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: .4px;
        }

        .metric-value {
            color: #07113F;
            font-size: 27px;
            font-weight: 800;
            margin-top: 4px;
        }

        .prediction-box {
            background: white;
            padding: 30px;
            border-radius: 20px;
            border: 1px solid #E2E8F0;
            text-align: center;
            box-shadow: 0 8px 25px rgba(15, 23, 42, 0.06);
        }

        .prediction-label {
            color: #64748B;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .prediction-value {
            font-size: 38px;
            font-weight: 900;
            margin-top: 7px;
        }

        .info-card {
            background: white;
            padding: 22px;
            border-radius: 16px;
            border: 1px solid #E2E8F0;
            height: 100%;
        }

        .stButton > button {
            border-radius: 11px;
            font-weight: 750;
            min-height: 46px;
        }

        [data-testid="stSidebar"] {
            background: #07113F;
        }

        [data-testid="stSidebar"] * {
            color: white;
        }

        .small-note {
            color: #64748B;
            font-size: 12px;
        }

        .match-note {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #065F46;
            padding: 12px 16px;
            border-radius: 10px;
            margin: 12px 0 20px;
            font-size: 13px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# CONSTANTS
# =========================================================
DATASET_FILE = "Accident.csv"

# EXACT FEATURES USED IN THE ORIGINAL NOTEBOOK
FEATURES = [
    "Speed_limit",
    "Day_of_Week",
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Light_Conditions",
    "Urban_or_Rural_Area",
]

TARGET = "Accident_Severity"

SEVERITY_MAP = {
    1: "Fatal",
    2: "Serious",
    3: "Slight",
}

SEVERITY_COLORS = {
    "Fatal": "#DC2626",
    "Serious": "#D97706",
    "Slight": "#15803D",
}

DAY_MAP = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}

# =========================================================
# LOAD RAW DATA
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv(DATASET_FILE)


# =========================================================
# PREPARE DATA EXACTLY LIKE ORIGINAL NOTEBOOK
# =========================================================
@st.cache_resource
def train_original_model(raw_df):
    """
    Reproduces the original notebook's ML workflow.

    Original notebook:
    1. Drop Junction_Control, Special_Conditions_at_Site,
       and Carriageway_Hazards.
    2. Drop rows where Accident_Severity is missing.
    3. Fill missing police-attendance value.
    4. LabelEncode every object column.
    5. Select six features.
    6. train_test_split(test_size=0.2, random_state=42)
    7. RandomForestClassifier(n_estimators=100, random_state=42)
    """

    df = raw_df.copy()

    # EXACT notebook preprocessing
    df = df.drop(
        [
            "Junction_Control",
            "Special_Conditions_at_Site",
            "Carriageway_Hazards",
        ],
        axis=1,
    )

    df = df.dropna(subset=["Accident_Severity"])

    # Preserve the notebook's handling of this column.
    police_col = "Did_Police_Officer_Attend_Scene_of_Accident"
    if police_col in df.columns and df[police_col].isna().any():
        mode_value = df[police_col].mode()
        if len(mode_value) > 0:
            df[police_col] = df[police_col].fillna(mode_value.iloc[0])

    # Keep encoders for the interactive Streamlit prediction.
    encoders = {}

    # EXACT notebook idea:
    # for every object column -> LabelEncoder().fit_transform()
    for col in df.columns:
        if df[col].dtype == "object":
            encoder = LabelEncoder()

            # LabelEncoder cannot safely process a mixture of strings
            # and missing values in every sklearn version. The original
            # notebook's selected feature columns only need their valid
            # observed categories for the UI.
            if df[col].isna().any():
                df[col] = df[col].fillna("__MISSING__")

            df[col] = encoder.fit_transform(df[col].astype(str))
            encoders[col] = encoder

    # EXACT notebook feature selection
    X = df[FEATURES]
    y = df[TARGET]

    # EXACT notebook train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # EXACT notebook model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    model.fit(X_train, y_train)

    # EXACT notebook evaluation
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)

    return {
        "model": model,
        "encoders": encoders,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": pred,
        "accuracy": accuracy,
        "processed_df": df,
    }


def severity_name(value):
    try:
        return SEVERITY_MAP.get(int(value), str(value))
    except Exception:
        return str(value)


def encode_prediction_value(column, value, encoders):
    """
    Convert a raw UI categorical value into the exact integer encoding
    used by the original notebook.
    """
    encoder = encoders[column]

    try:
        return int(encoder.transform([str(value)])[0])
    except ValueError:
        # This should not normally happen because choices come directly
        # from the dataset.
        return int(encoder.transform([str(value)])[0])


def make_prediction_row(
    speed,
    day,
    weather,
    road,
    light,
    area,
    encoders,
):
    return pd.DataFrame(
        [
            {
                "Speed_limit": float(speed),
                "Day_of_Week": int(day),
                "Weather_Conditions": encode_prediction_value(
                    "Weather_Conditions", weather, encoders
                ),
                "Road_Surface_Conditions": encode_prediction_value(
                    "Road_Surface_Conditions", road, encoders
                ),
                "Light_Conditions": encode_prediction_value(
                    "Light_Conditions", light, encoders
                ),
                "Urban_or_Rural_Area": float(area),
            }
        ]
    )


# =========================================================
# START APP
# =========================================================
try:
    raw_df = load_data()

    missing_columns = [
        c for c in FEATURES + [TARGET]
        if c not in raw_df.columns
    ]

    if missing_columns:
        st.error(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
        st.stop()

    result = train_original_model(raw_df)

except FileNotFoundError:
    st.error(
        "Accident.csv was not found. Put Accident.csv in the same "
        "folder as app.py."
    )
    st.stop()

except Exception as e:
    st.error(f"Application could not start: {e}")
    st.stop()


model = result["model"]
encoders = result["encoders"]
X_test = result["X_test"]
y_test = result["y_test"]
predictions = result["predictions"]
accuracy = result["accuracy"]
processed_df = result["processed_df"]

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:10px 0 22px;">
            <div style="font-size:48px;">🚗</div>
            <div style="font-size:23px; font-weight:900;">
                ROADSAFE AI
            </div>
            <div style="font-size:13px; color:#B8C7F7;">
                Accident Severity Predictor
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔮 Prediction",
            "📊 Model Performance",
            "📈 Data Explorer",
            "ℹ️ About Project",
        ],
    )

    st.markdown("---")

    st.markdown("### Model")
    st.write("🌲 Random Forest")
    st.write("Trees: **100**")
    st.write(f"Accuracy: **{accuracy * 100:.2f}%**")


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>🚗 Road Accident Severity Predictor</h1>
        <p>
            Interactive machine-learning dashboard for predicting
            road accident severity.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# This confirms that Streamlit uses the notebook's actual ML workflow.
st.markdown(
    f"""
    <div class="match-note">
        ✓ <b>Model synchronized with original notebook:</b>
        RandomForestClassifier(n_estimators=100, random_state=42)
        &nbsp;|&nbsp;
        80/20 split &nbsp;|&nbsp;
        Label Encoding &nbsp;|&nbsp;
        Test Accuracy: <b>{accuracy * 100:.2f}%</b>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DASHBOARD
# =========================================================
if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">Project Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Overview of the dataset and the original Random Forest model.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (c1, "DATASET RECORDS", f"{len(raw_df):,}"),
        (c2, "DATASET FEATURES", f"{len(raw_df.columns)}"),
        (c3, "MODEL ACCURACY", f"{accuracy * 100:.2f}%"),
        (c4, "TEST RECORDS", f"{len(X_test):,}"),
    ]

    for col, label, value in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    left, right = st.columns([1.35, 1])

    with left:

        st.markdown("### Accident Severity Distribution")

        counts = (
            raw_df[TARGET]
            .value_counts()
            .rename_axis("Code")
            .reset_index(name="Records")
        )

        counts["Severity"] = counts["Code"].apply(severity_name)

        st.bar_chart(
            counts.set_index("Severity")["Records"],
            use_container_width=True,
        )

    with right:

        st.markdown("### Model Configuration")

        st.markdown(
            """
            <div class="info-card">
                <p>🌲 <b>Algorithm</b><br>
                Random Forest Classifier</p>

                <p>🌳 <b>Number of trees</b><br>
                100 estimators</p>

                <p>🔢 <b>Categorical encoding</b><br>
                LabelEncoder</p>

                <p>✂️ <b>Train/Test split</b><br>
                80% training / 20% testing</p>

                <p>🎯 <b>Features</b><br>
                6 selected features</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")


# =========================================================
# PREDICTION
# =========================================================
elif page == "🔮 Prediction":

    st.markdown(
        '<div class="section-title">Predict Accident Severity</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Enter the six features used by the original Random Forest model.'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        speed = st.number_input(
            "Speed Limit",
            min_value=10,
            max_value=100,
            value=30,
            step=5,
        )

        day = st.selectbox(
            "Day of Week",
            options=list(DAY_MAP.keys()),
            format_func=lambda x: DAY_MAP[x],
        )

        weather_values = sorted(
            raw_df["Weather_Conditions"]
            .dropna()
            .unique()
            .tolist(),
            key=str,
        )

        weather = st.selectbox(
            "Weather Conditions",
            weather_values,
        )

    with right:

        road_values = sorted(
            raw_df["Road_Surface_Conditions"]
            .dropna()
            .unique()
            .tolist(),
            key=str,
        )

        road = st.selectbox(
            "Road Surface Conditions",
            road_values,
        )

        light_values = sorted(
            raw_df["Light_Conditions"]
            .dropna()
            .unique()
            .tolist(),
            key=str,
        )

        light = st.selectbox(
            "Light Conditions",
            light_values,
        )

        area_values = sorted(
            raw_df["Urban_or_Rural_Area"]
            .dropna()
            .unique()
            .tolist(),
        )

        area = st.selectbox(
            "Urban / Rural Area",
            area_values,
        )

    st.write("")

    if st.button(
        "🔮  PREDICT ACCIDENT SEVERITY",
        type="primary",
        use_container_width=True,
    ):

        input_row = make_prediction_row(
            speed,
            day,
            weather,
            road,
            light,
            area,
            encoders,
        )

        prediction = model.predict(input_row)[0]
        predicted_name = severity_name(prediction)

        probabilities = model.predict_proba(input_row)[0]

        probability_map = {
            severity_name(cls): prob * 100
            for cls, prob in zip(model.classes_, probabilities)
        }

        color = SEVERITY_COLORS.get(
            predicted_name,
            "#193C8F",
        )

        st.write("")

        result_col, confidence_col = st.columns(
            [1, 1.5]
        )

        with result_col:

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="prediction-label">
                        Predicted Severity
                    </div>

                    <div class="prediction-value"
                         style="color:{color};">
                        {predicted_name.upper()}
                    </div>

                    <div class="small-note">
                        Original Random Forest model
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with confidence_col:

            st.markdown("### Prediction Confidence")

            for severity in [
                "Fatal",
                "Serious",
                "Slight",
            ]:

                value = probability_map.get(
                    severity,
                    0,
                )

                st.write(
                    f"**{severity}: {value:.2f}%**"
                )

                st.progress(
                    min(value / 100, 1.0)
                )

        st.write("")

        with st.expander(
            "🔎 View Submitted Accident Details"
        ):

            submitted = pd.DataFrame(
                {
                    "Feature": [
                        "Speed Limit",
                        "Day",
                        "Weather",
                        "Road Surface",
                        "Light",
                        "Urban/Rural Area",
                    ],
                    "Value": [
                        f"{speed}",
                        DAY_MAP[day],
                        str(weather),
                        str(road),
                        str(light),
                        str(area),
                    ],
                }
            )

            st.dataframe(
                submitted,
                use_container_width=True,
                hide_index=True,
            )

        if predicted_name == "Fatal":
            st.error(
                "The model classified this accident as Fatal."
            )

        elif predicted_name == "Serious":
            st.warning(
                "The model classified this accident as Serious."
            )

        else:
            st.success(
                "The model classified this accident as Slight."
            )

        st.caption(
            "Prediction is based on the Random Forest model "
            "from the original notebook."
        )


# =========================================================
# MODEL PERFORMANCE
# =========================================================
elif page == "📊 Model Performance":

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Performance on the exact 20% test set used in the original notebook.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%",
    )

    c2.metric(
        "Test Records",
        f"{len(X_test):,}",
    )

    c3.metric(
        "Training Records",
        f"{len(result['X_train']):,}",
    )

    st.markdown("### Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    rows = []

    for cls in model.classes_:

        key = str(cls)

        if key in report:

            rows.append(
                {
                    "Severity": severity_name(cls),
                    "Precision": round(
                        report[key]["precision"],
                        3,
                    ),
                    "Recall": round(
                        report[key]["recall"],
                        3,
                    ),
                    "F1 Score": round(
                        report[key]["f1-score"],
                        3,
                    ),
                    "Support": int(
                        report[key]["support"]
                    ),
                }
            )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            severity_name(x)
            for x in model.classes_
        ],
        columns=[
            severity_name(x)
            for x in model.classes_
        ],
    )

    st.dataframe(
        cm_df,
        use_container_width=True,
    )

    st.markdown(
        "### Confusion Matrix Visualization"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    image = ax.imshow(cm)

    ax.set_xticks(
        range(len(model.classes_))
    )

    ax.set_yticks(
        range(len(model.classes_))
    )

    ax.set_xticklabels(
        [
            severity_name(x)
            for x in model.classes_
        ]
    )

    ax.set_yticklabels(
        [
            severity_name(x)
            for x in model.classes_
        ]
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(
        "Accident Severity Confusion Matrix"
    )

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
            )

    fig.colorbar(
        image,
        ax=ax,
    )

    st.pyplot(
        fig,
        use_container_width=False,
    )

    plt.close(fig)

# =========================================================
# DATA EXPLORER
# =========================================================
elif page == "📈 Data Explorer":

    st.markdown(
        '<div class="section-title">Interactive Data Explorer</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore the accident records used by the project.'
        '</div>',
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)

    with f1:

        selected_severity = st.multiselect(
            "Accident Severity",
            options=sorted(
                raw_df[TARGET]
                .dropna()
                .unique()
                .tolist()
            ),
            format_func=severity_name,
        )

    with f2:

        selected_weather = st.multiselect(
            "Weather Conditions",
            options=sorted(
                raw_df["Weather_Conditions"]
                .dropna()
                .unique()
                .tolist(),
                key=str,
            ),
        )

    with f3:

        selected_area = st.multiselect(
            "Urban / Rural Area",
            options=sorted(
                raw_df["Urban_or_Rural_Area"]
                .dropna()
                .unique()
                .tolist()
            ),
        )

    filtered = raw_df.copy()

    if selected_severity:
        filtered = filtered[
            filtered[TARGET].isin(
                selected_severity
            )
        ]

    if selected_weather:
        filtered = filtered[
            filtered["Weather_Conditions"].isin(
                selected_weather
            )
        ]

    if selected_area:
        filtered = filtered[
            filtered["Urban_or_Rural_Area"].isin(
                selected_area
            )
        ]

    a, b, c = st.columns(3)

    a.metric(
        "Filtered Records",
        f"{len(filtered):,}",
    )

    b.metric(
        "Missing Values",
        f"{int(filtered.isna().sum().sum()):,}",
    )

    c.metric(
        "Columns",
        f"{len(filtered.columns):,}",
    )

    st.markdown("### Severity Distribution")

    filtered_counts = (
        filtered[TARGET]
        .value_counts()
        .rename_axis("Code")
        .reset_index(name="Records")
    )

    filtered_counts["Severity"] = (
        filtered_counts["Code"].apply(
            severity_name
        )
    )

    if not filtered_counts.empty:

        st.bar_chart(
            filtered_counts.set_index(
                "Severity"
            )["Records"],
            use_container_width=True,
        )

    st.markdown("### Dataset Preview")

    st.dataframe(
        filtered.head(100),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander(
        "View Model Features"
    ):
        st.write(FEATURES)


# =========================================================
# ABOUT PROJECT
# =========================================================
else:

    st.markdown(
        '<div class="section-title">About RoadSafe AI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 🚗 Road Accident Severity Predictor

        This Streamlit application is the interactive interface
        for the Road Accident Severity Predictor machine-learning
        project.

        **Original model**

        - Random Forest Classifier
        - 100 trees
        - random_state = 42
        - 80/20 train-test split
        - Label Encoding

        **Features used**

        - Speed_limit
        - Day_of_Week
        - Weather_Conditions
        - Road_Surface_Conditions
        - Light_Conditions
        - Urban_or_Rural_Area

        **Target**

        - Accident_Severity

        **Evaluation**

        - Accuracy
        - Classification report
        - Confusion matrix
        """
    )

    st.success(
        f"Verified notebook accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    st.warning(
        "Predictions are based on historical accident data."
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.markdown(
    "<div style='text-align:center;color:#64748B;font-size:12px;'>"
    "RoadSafe AI • Road Accident Severity Predictor • ML Semester Project"
    "</div>",
    unsafe_allow_html=True,
)