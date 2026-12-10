
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "outputs" / "results" / "final_consolidated"
FIGURES_DIR = RESULTS_DIR / "figures"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Alzheimer's Speech-Text Research",
    page_icon="🧠",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #777777;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# LOAD EXISTING RESULTS
# --------------------------------------------------

@st.cache_data
def load_results(filename):
    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        return None

    return pd.read_csv(file_path)


classification = load_results("classification_comparison_updated.csv")
transcript = load_results("transcript_robustness.csv")
shap_results = load_results("shap_stability.csv")
attention = load_results("attention_stability.csv")


# --------------------------------------------------
# CHECK FILE AVAILABILITY
# --------------------------------------------------

st.sidebar.title("🧠 Research Navigation")

if any(
    data is None
    for data in [classification, transcript, shap_results, attention]
):
    st.error(
        "One or more consolidated result files could not be found. "
        "Please check the outputs/results/final_consolidated folder."
    )
    st.stop()


page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard Overview",
        "Classification Results",
        "Transcript Robustness",
        "SHAP Explainability",
        "Attention Stability",
        "Research Information"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Alzheimer's Speech-Text Research Project")
st.sidebar.caption("Review 2 Demonstration")


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def show_figure(filename, caption):
    image_path = FIGURES_DIR / filename

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
        st.caption(caption)
    else:
        st.warning(f"Figure not found: {filename}")


def percentage_table(data, columns):
    display_data = data.copy()

    for column in columns:
        if column in display_data.columns:
            display_data[column] = (
                display_data[column] * 100
            ).round(2).map(
                lambda value: f"{value:.2f}%"
                if pd.notna(value) else "Not available"
            )

    return display_data


# --------------------------------------------------
# PAGE 1: DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">Alzheimer’s Speech-Text Research Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Multimodal deep learning, external evaluation, explainability '
        'and robustness analysis'
        '</div>',
        unsafe_allow_html=True
    )

    dataset_count = classification["dataset"].nunique()
    model_count = classification["model"].nunique()
    participant_count = classification["participants"].sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Datasets evaluated", dataset_count)
    col2.metric("Model configurations", model_count)
    col3.metric("Evaluation records", len(classification))

    st.divider()

    st.subheader("Project Overview")

    st.write(
        """
        This research investigates Alzheimer's disease classification
        using speech and language information.

        Three model configurations are evaluated:

        - **Audio-only:** Uses Whisper-based acoustic representations.
        - **Text-only:** Uses BERT-based linguistic representations.
        - **Multimodal:** Combines audio and text representations using
          bidirectional cross-attention.

        The project also investigates external dataset performance,
        transcript robustness, SHAP feature-ranking stability and
        attention stability.
        """
    )

    st.subheader("Classification Performance")

    overview = classification[
        ["dataset", "evaluation", "model", "participants", "accuracy", "f1_score"]
    ].copy()

    overview = percentage_table(
        overview,
        ["accuracy", "f1_score"]
    )

    st.dataframe(
        overview,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Research Figures")

    show_figure(
        "figure1_classification_performance_revised.png",
        "Figure 1. Classification performance across evaluation datasets."
    )

    show_figure(
        "figure2_transcript_robustness_revised.png",
        "Figure 2. Model performance under transcript perturbations."
    )

    show_figure(
        "figure3_shap_stability_revised.png",
        "Figure 3. Stability of SHAP feature rankings."
    )

    show_figure(
        "figure4_attention_stability_revised.png",
        "Figure 4. Stability of multimodal attention under transcript perturbations."
    )


# --------------------------------------------------
# PAGE 2: CLASSIFICATION RESULTS
# --------------------------------------------------

elif page == "Classification Results":

    st.title("Classification Results")

    selected_dataset = st.selectbox(
        "Choose evaluation dataset",
        sorted(classification["dataset"].unique())
    )

    filtered = classification[
        classification["dataset"] == selected_dataset
    ].copy()

    st.subheader(f"{selected_dataset} Performance")

    display = percentage_table(
        filtered,
        [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1_score",
            "roc_auc"
        ]
    )

    st.dataframe(display, use_container_width=True, hide_index=True)

    chart_data = filtered.set_index("model")[["accuracy", "f1_score"]]

    st.subheader("Accuracy and F1-score")

    st.bar_chart(chart_data)

    st.subheader("Confusion Matrix Counts")

    confusion_columns = ["model", "TN", "FP", "FN", "TP"]

    st.dataframe(
        filtered[confusion_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrics are displayed from the saved experimental results. "
        "Missing values are retained as unavailable."
    )


# --------------------------------------------------
# PAGE 3: TRANSCRIPT ROBUSTNESS
# --------------------------------------------------

elif page == "Transcript Robustness":

    st.title("Transcript Robustness Analysis")

    st.write(
        """
        This experiment evaluates how transcript modifications affect
        text-only and multimodal model predictions.

        The perturbation conditions include deletion, insertion and
        substitution at different percentages.
        """
    )

    selected_perturbation = st.selectbox(
        "Select transcript perturbation",
        sorted(transcript["perturbation"].unique())
    )

    filtered = transcript[
        transcript["perturbation"] == selected_perturbation
    ].copy()

    st.subheader("Accuracy under Perturbation")

    chart_data = filtered.pivot(
        index="percentage",
        columns="model",
        values="accuracy"
    )

    st.line_chart(chart_data)

    display = percentage_table(
        filtered,
        ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    )

    st.subheader("Detailed Results")

    st.dataframe(display, use_container_width=True, hide_index=True)

    show_figure(
        "figure2_transcript_robustness_revised.png",
        "Transcript robustness comparison."
    )

    st.info(
        "The multimodal experiment keeps the original audio embeddings "
        "fixed while modifying the transcript."
    )


# --------------------------------------------------
# PAGE 4: SHAP EXPLAINABILITY
# --------------------------------------------------

elif page == "SHAP Explainability":

    st.title("SHAP Feature-Ranking Stability")

    st.write(
        """
        SHAP-based analysis examines the consistency of feature importance
        rankings across the internal ADReSS evaluation and external
        English Lu dataset.
        """
    )

    display = percentage_table(
        shap_results,
        ["top5_jaccard", "top10_jaccard"]
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Feature Ranking Correlation")

    st.bar_chart(
        shap_results.set_index("model")[
            ["spearman_rank_correlation"]
        ]
    )

    show_figure(
        "figure3_shap_stability_revised.png",
        "SHAP feature-ranking stability across feature groups."
    )

    st.warning(
        "These SHAP rankings are calculated using interpretable feature "
        "groups. They are not direct SHAP explanations of the Whisper-BERT "
        "classifier's individual predictions."
    )


# --------------------------------------------------
# PAGE 5: ATTENTION STABILITY
# --------------------------------------------------

elif page == "Attention Stability":

    st.title("Multimodal Attention Stability")

    st.write(
        """
        This experiment examines whether multimodal attention patterns
        remain consistent when transcripts are modified.
        """
    )

    selected_type = st.selectbox(
        "Select perturbation type",
        sorted(attention["perturbation_type"].unique())
    )

    filtered = attention[
        attention["perturbation_type"] == selected_type
    ].copy()

    st.subheader("Attention Correlation")

    chart_data = filtered.pivot(
        index="percentage",
        columns="attention_direction",
        values="mean_spearman"
    )

    st.line_chart(chart_data)

    st.subheader("Detailed Stability Results")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    show_figure(
        "figure4_attention_stability_revised.png",
        "Attention stability under transcript perturbations."
    )

    st.caption(
        "Attention stability measures consistency of attention patterns; "
        "it does not independently establish explanation faithfulness."
    )


# --------------------------------------------------
# PAGE 6: RESEARCH INFORMATION
# --------------------------------------------------

elif page == "Research Information":

    st.title("Research Information")

    st.subheader("Research Aim")

    st.write(
        """
        To investigate speech-based and text-based deep learning models
        for Alzheimer's disease classification, with emphasis on
        multimodal learning, external generalization, explainability
        and robustness.
        """
    )

    st.subheader("Model Configurations")

    st.markdown(
        """
        **1. Audio-only model**

        Whisper-small acoustic embeddings followed by a neural classifier.

        **2. Text-only model**

        BERT-base-uncased linguistic embeddings followed by a neural classifier.

        **3. Multimodal model**

        Whisper and BERT representations, projection layers, OTKE,
        bidirectional cross-attention and a classification head.
        """
    )

    st.subheader("Research Evaluation")

    st.markdown(
        """
        - Classification performance
        - External dataset evaluation
        - Transcript perturbation robustness
        - SHAP feature-ranking stability
        - Multimodal attention stability
        """
    )

    st.info(
        "This website is a research demonstration and is not intended "
        "for clinical diagnosis or medical decision-making."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Alzheimer's Speech-Text Research Project | Review 2 | "
    "Research demonstration only"
)
