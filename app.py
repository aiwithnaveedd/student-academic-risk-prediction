import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
# Page configuration
st.set_page_config(
    page_title="Student Academic Risk Prediction",
    page_icon="🎓",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "Data" / "student" / "student-mat.csv"


@st.cache_resource
def load_models():
    early = joblib.load(MODELS_DIR / "early_risk_model.joblib")
    midyear = joblib.load(MODELS_DIR / "midyear_risk_model.joblib")
    return early, midyear


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, sep=";")
    df["risk"] = (df["G3"] < 10).astype(int)
    return df


early_model, midyear_model = load_models()
df = load_data()

# Sidebar navigation
with st.sidebar:
    st.title("🎓 Student Risk")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Risk Predictor",
            "Data Analysis",
            "Model Performance"
        ]
    )

    st.divider()

    st.caption("Machine Learning Lab")
    st.caption("BS Artificial Intelligence")
    st.caption("DHA Suffa University")


# Overview page
if page == "Overview":

    st.title("Student Academic Risk Prediction")

    st.write(
        "Identify students who may require additional academic "
        "support using machine learning."
    )

    # Dataset statistics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Student Records", len(df))
    col2.metric("Low-Risk Students", int((df["risk"] == 0).sum()))
    col3.metric("High-Risk Students", int((df["risk"] == 1).sum()))
    col4.metric("High-Risk Rate", f"{df['risk'].mean():.2%}")

    st.divider()

    st.subheader("Prediction Experiments")

    left, right = st.columns(2)

    with left:
        st.markdown("### Early Risk Prediction")

        st.write(
            "Predicts academic risk without current "
            "examination grades."
        )

        st.metric("Test Accuracy", "72.15%")
        st.metric("High-Risk Recall", "57.69%")

    with right:
        st.markdown("### Mid-year Risk Prediction")

        st.write(
            "Predicts academic risk using first and "
            "second-period examination grades."
        )

        st.metric("Test Accuracy", "89.87%")
        st.metric("High-Risk Recall", "88.46%")

    st.divider()

    st.subheader("Algorithms Evaluated")

    st.markdown("""
    - Logistic Regression
    - Decision Tree
    - Random Forest
    """)

    st.write(
        "**Selected algorithm:** Decision Tree "
        "for both prediction experiments."
    )

    st.caption(
        "Dataset: UCI Student Performance — Mathematics"
    )

    st.info(
        "Educational research prototype. Predictions are intended "
        "to support academic assistance, not replace professional "
        "judgment or determine student eligibility."
    )


elif page == "Risk Predictor":

    st.title("Academic Risk Predictor")

    # Select prediction experiment
    prediction_type = st.radio(
        "Prediction Mode",
        ["Early Prediction", "Mid-year Prediction"],
        horizontal=True
    )

    if prediction_type == "Early Prediction":
        selected_model = early_model
        st.caption("Predict academic risk without examination grades.")
    else:
        selected_model = midyear_model
        st.caption("Predict academic risk using G1 and G2 grades.")

    # Input mappings
    study_options = {
        "Less than 2 hours": 1,
        "2-5 hours": 2,
        "5-10 hours": 3,
        "More than 10 hours": 4
    }

    travel_options = {
        "Less than 15 minutes": 1,
        "15-30 minutes": 2,
        "30-60 minutes": 3,
        "More than 1 hour": 4
    }

    binary_mapping = {"Yes": 1, "No": 0}

    # Student information form
    with st.form("prediction_form"):

        st.subheader("Student Information")

        col1, col2 = st.columns(2)

        with col1:

            studytime = st.selectbox(
                "Weekly Study Time",
                list(study_options.keys())
            )

            failures = st.number_input(
                "Previous Academic Failures",
                min_value=0,
                max_value=3,
                value=0,
                step=1
            )

            schoolsup = st.selectbox(
                "Extra School Support", ["No", "Yes"]
            )

            famsup = st.selectbox(
                "Family Educational Support", ["Yes", "No"]
            )

        with col2:

            higher = st.selectbox(
                "Intends to Pursue Higher Education",
                ["Yes", "No"]
            )

            internet = st.selectbox(
                "Internet Access at Home",
                ["Yes", "No"]
            )

            traveltime = st.selectbox(
                "Travel Time to School",
                list(travel_options.keys())
            )

        # Additional mid-year inputs
        if prediction_type == "Mid-year Prediction":

            st.subheader("Academic Grades")

            grade_col1, grade_col2 = st.columns(2)

            with grade_col1:
                G1 = st.slider(
                    "First-period Grade (G1)",
                    min_value=0,
                    max_value=20,
                    value=10
                )

            with grade_col2:
                G2 = st.slider(
                    "Second-period Grade (G2)",
                    min_value=0,
                    max_value=20,
                    value=10
                )

        submitted = st.form_submit_button(
            "Predict Academic Risk",
            type="primary"
        )

    # Generate prediction
    if submitted:

        student_data = {
            "studytime": study_options[studytime],
            "failures": failures,
            "schoolsup": binary_mapping[schoolsup],
            "famsup": binary_mapping[famsup],
            "higher": binary_mapping[higher],
            "internet": binary_mapping[internet],
            "traveltime": travel_options[traveltime]
        }

        if prediction_type == "Mid-year Prediction":
            student_data["G1"] = G1
            student_data["G2"] = G2

        # Preserve correct training feature order
        input_df = pd.DataFrame(
            [student_data],
            columns=selected_model["features"]
        )

        model = selected_model["model"]

        prediction = int(model.predict(input_df)[0])
        risk_score = float(model.predict_proba(input_df)[0, 1])

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:
                st.warning("High Academic Risk")
            else:
                st.success("Low Academic Risk")

        with result_col2:

            st.metric(
                "Model Risk Score",
                f"{risk_score:.1%}"
            )

        st.progress(risk_score)

        if prediction == 1:
            st.markdown("### Suggested Academic Support")

            st.markdown("""
            - Discuss academic challenges with a teacher or advisor.
            - Review difficult subjects and learning gaps.
            - Establish a consistent study schedule.
            - Consider additional educational support.
            """)
        else:
            st.write(
                "Continue maintaining consistent study habits "
                "and monitoring academic progress."
            )

        st.caption(
            "The risk score is an uncalibrated model output, "
            "not a guaranteed probability of academic failure. "
            "This prototype should not be used for automated "
            "educational decisions."
        )

        with st.expander("View Encoded Input Features"):
            st.dataframe(input_df)


elif page == "Data Analysis":

    st.title("Exploratory Data Analysis")

    # Chart layout
    col1, col2 = st.columns(2)

    # Chart 1: Academic risk distribution
    with col1:

        st.subheader("Academic Risk Distribution")

        risk_counts = df["risk"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.bar(
            ["Low Risk", "High Risk"],
            risk_counts.values,
            color=["#22C55E", "#EF4444"]
        )

        ax.bar_label(bars, padding=3)
        ax.set_ylabel("Number of Students")
        ax.set_ylim(0, max(risk_counts.values) * 1.15)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Chart 2: Final grade distribution
    with col2:

        st.subheader("Final Grade Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=df,
            x="G3",
            discrete=True,
            color="royalblue",
            ax=ax
        )

        ax.axvline(
            9.5,
            color="red",
            linestyle="--",
            label="Passing threshold: 10"
        )

        ax.set_xlabel("Final Grade")
        ax.set_ylabel("Number of Students")
        ax.legend()

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    col3, col4 = st.columns(2)

    # Chart 3: Study time vs risk
    with col3:

        st.subheader("Study Time vs Academic Risk")

        study_risk = df.groupby("studytime")["risk"].mean() * 100

        fig, ax = plt.subplots(figsize=(7, 4))

        study_labels = {
            1: "<2 hours",
            2: "2-5 hours",
            3: "5-10 hours",
            4: ">10 hours"
        }

        bars = ax.bar(
            [study_labels[i] for i in study_risk.index],
            study_risk.values,
            color="steelblue"
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_ylabel("High-Risk Students (%)")
        ax.set_ylim(0, 100)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Chart 4: Previous failures vs risk
    with col4:

        st.subheader("Previous Failures vs Academic Risk")

        failure_risk = df.groupby("failures")["risk"].mean() * 100

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.bar(
            failure_risk.index,
            failure_risk.values,
            color="coral"
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_xlabel("Previous Failures")
        ax.set_ylabel("High-Risk Students (%)")
        ax.set_ylim(0, 100)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # Interactive categorical feature analysis
    st.subheader("Categorical Feature Analysis")

    feature_options = {
        "School Support": "schoolsup",
        "Family Support": "famsup",
        "Higher Education Aspirations": "higher",
        "Internet Access": "internet"
    }

    selected_feature = st.selectbox(
        "Select Feature",
        list(feature_options.keys())
    )

    feature = feature_options[selected_feature]

    summary = df.groupby(feature)["risk"].agg(
        Students="count",
        Risk_Rate="mean"
    )

    summary["Risk_Rate"] *= 100

    left, right = st.columns(2)

    with left:

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.bar(
            summary.index,
            summary["Risk_Rate"],
            color="teal"
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_ylabel("High-Risk Students (%)")
        ax.set_ylim(0, 100)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.dataframe(
            summary.rename(
                columns={"Risk_Rate": "High-Risk Rate (%)"}
            ).round(2)
        )

    st.caption(
        "These visualizations show observed associations "
        "and do not establish causal relationships."
    )

    # Dataset preview
    with st.expander("View Academic Dataset Preview"):

        preview_columns = [
            "studytime",
            "failures",
            "schoolsup",
            "famsup",
            "higher",
            "internet",
            "traveltime",
            "G1",
            "G2",
            "G3",
            "risk"
        ]

        st.dataframe(df[preview_columns].head(20))


elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.caption(
        "Internal evaluation using 79 testing records "
        "and stratified 5-fold cross-validation."
    )

    # Final selected model results
    st.subheader("Final Selected Models")

    final_metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ],
        "Early Prediction": [
            0.7215, 0.5769, 0.5769, 0.5769, 0.6760
        ],
        "Mid-year Prediction": [
            0.8987, 0.8214, 0.8846, 0.8519, 0.9612
        ]
    }).set_index("Metric")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Selected Algorithm", "Decision Tree")
    col2.metric("Mid-year Accuracy", "89.87%")
    col3.metric("Mid-year Recall", "88.46%")
    col4.metric("Mid-year F1-Score", "85.19%")

    st.dataframe(final_metrics.style.format("{:.4f}"))

    # Final performance chart
    fig, ax = plt.subplots(figsize=(10, 5))

    final_metrics.plot(
        kind="bar",
        ax=ax,
        color=["#F59E0B", "#2563EB"],
        rot=0
    )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Initial algorithm comparison
    st.subheader("Initial Algorithm Comparison")

    initial_results = pd.DataFrame({
        "Algorithm": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Early F1-Score": [0.3429, 0.5116, 0.3889],
        "Mid-year F1-Score": [0.8400, 0.8462, 0.8519]
    }).set_index("Algorithm")

    st.dataframe(initial_results.style.format("{:.4f}"))

    fig, ax = plt.subplots(figsize=(10, 5))

    initial_results.plot(
        kind="bar",
        ax=ax,
        color=["#F59E0B", "#2563EB"],
        rot=0
    )

    ax.set_ylabel("Test F1-Score")
    ax.set_ylim(0, 1.1)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Final confusion matrices
    st.subheader("Final Confusion Matrices")

    early_cm = [[42, 11], [11, 15]]
    midyear_cm = [[48, 5], [3, 23]]

    labels = ["Low Risk", "High Risk"]

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Early Prediction")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.heatmap(
            early_cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=53,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.markdown("#### Mid-year Prediction")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.heatmap(
            midyear_cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=53,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # Hyperparameter tuning
    st.subheader("Hyperparameter Tuning Results")

    tuning_table = pd.DataFrame({
        "Algorithm": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Early Before": [0.3492, 0.4185, 0.3742],
        "Early After": [0.5276, 0.5420, 0.5416],
        "Mid-year Before": [0.8228, 0.8734, 0.8821],
        "Mid-year After": [0.8598, 0.8919, 0.8907]
    }).set_index("Algorithm")

    st.caption("Mean cross-validation F1-scores")

    st.dataframe(tuning_table.style.format("{:.4f}"))

    # Final model configuration
    st.subheader("Selected Model Parameters")

    parameters = pd.DataFrame({
        "Early Decision Tree":
            early_model["model"].get_params(),

        "Mid-year Decision Tree":
            midyear_model["model"].get_params()
    })

    selected_parameters = [
        "criterion",
        "max_depth",
        "min_samples_leaf",
        "class_weight"
    ]

    st.dataframe(
        parameters.loc[selected_parameters].astype(str)
    )

    st.divider()

    # Research findings
    st.subheader("Key Research Findings")

    st.markdown("""
    - Previous failures are influential in early prediction.
    - G1 and G2 substantially improve academic risk prediction.
    - Hyperparameter tuning improves high-risk recall and F1-score.
    - Decision Tree was selected for both prediction experiments.
    - The final mid-year model identifies 23 out of 26
      high-risk students in the testing dataset.
    """)

    st.warning(
        "These results represent internal exploratory evaluation "
        "using a small dataset from Portuguese secondary schools. "
        "External validation and fairness assessment are required "
        "before real-world institutional use."
    )