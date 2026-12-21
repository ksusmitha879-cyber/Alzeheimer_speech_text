import os
import sys
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app_controller import VoxExplainController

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


classification = load_results(
    "classification_comparison_updated.csv"
)

transcript = load_results(
    "transcript_robustness.csv"
)

shap_results = load_results(
    "shap_stability.csv"
)

attention = load_results(
    "attention_stability.csv"
)


# --------------------------------------------------
# LOAD BACKEND CONTROLLER
# --------------------------------------------------

@st.cache_resource
def load_prediction_controller():

    return VoxExplainController(device="cpu")


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🧠 Research Navigation")

if any(
    data is None
    for data in [
        classification,
        transcript,
        shap_results,
        attention
    ]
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
        "Research Information",
        "Live Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Alzheimer's Speech-Text Research Project"
)

st.sidebar.caption(
    "Review 2 Demonstration"
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def show_figure(filename, caption):

    image_path = FIGURES_DIR / filename

    if image_path.exists():

        st.image(
            str(image_path),
            width="stretch"
        )

        st.caption(caption)

    else:

        st.warning(
            f"Figure not found: {filename}"
        )


def percentage_table(data, columns):

    display_data = data.copy()

    for column in columns:

        if column in display_data.columns:

            display_data[column] = (
                display_data[column] * 100
            ).round(2).map(
                lambda value: f"{value:.2f}%"
                if pd.notna(value)
                else "Not available"
            )

    return display_data


# --------------------------------------------------
# PAGE 1: DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">'
        'Alzheimer’s Speech-Text Research Dashboard'
        '</div>',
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

    col1.metric(
        "Datasets evaluated",
        dataset_count
    )

    col2.metric(
        "Model configurations",
        model_count
    )

    col3.metric(
        "Evaluation records",
        len(classification)
    )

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
        [
            "dataset",
            "evaluation",
            "model",
            "participants",
            "accuracy",
            "f1_score"
        ]
    ].copy()

    overview = percentage_table(
        overview,
        [
            "accuracy",
            "f1_score"
        ]
    )

    st.dataframe(
        overview,
        width="stretch",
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

    st.subheader(
        f"{selected_dataset} Performance"
    )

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

    st.dataframe(
        display,
        width="stretch",
        hide_index=True
    )

    chart_data = filtered.set_index(
        "model"
    )[[
        "accuracy",
        "f1_score"
    ]]

    st.subheader("Accuracy and F1-score")

    st.bar_chart(chart_data)

    st.subheader("Confusion Matrix Counts")

    confusion_columns = [
        "model",
        "TN",
        "FP",
        "FN",
        "TP"
    ]

    st.dataframe(
        filtered[confusion_columns],
        width="stretch",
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
        [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc"
        ]
    )

    st.subheader("Detailed Results")

    st.dataframe(
        display,
        width="stretch",
        hide_index=True
    )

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
        [
            "top5_jaccard",
            "top10_jaccard"
        ]
    )

    st.dataframe(
        display,
        width="stretch",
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
        width="stretch",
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
# PAGE 7: LIVE PREDICTION
# --------------------------------------------------

elif page == "Live Prediction":

    st.title("VoxExplain Live Prediction")

    st.write(
        """
        Upload a speech recording and select one of the trained
        model configurations to generate a research prediction.

        The application loads existing trained checkpoints.
        It does not retrain the models during prediction.
        """
    )

    st.info(
        "This feature is intended for research demonstration only. "
        "Its output is not a clinical diagnosis."
    )

    st.divider()

    # ----------------------------------------------
    # MODEL SELECTION
    # ----------------------------------------------

    model_type = st.selectbox(
        "Select model configuration",
        [
            "audio_only",
            "text_only",
            "multimodal"
        ],
        format_func=lambda value: {
            "audio_only": "Audio-only",
            "text_only": "Text-only",
            "multimodal": "Multimodal"
        }[value]
    )

    # ----------------------------------------------
    # TRANSCRIPT SOURCE
    # ----------------------------------------------

    transcript_type = "reference"

    if model_type in [
        "text_only",
        "multimodal"
    ]:

        transcript_type = st.radio(
            "Select transcript source",
            [
                "reference",
                "asr"
            ],
            format_func=lambda value: {
                "reference": "Reference transcript",
                "asr": "Whisper-generated ASR transcript"
            }[value],
            horizontal=True
        )

    # ----------------------------------------------
    # PARTICIPANT INFORMATION
    # ----------------------------------------------

    participant_code = st.text_input(
        "Participant code",
        placeholder="Enter a research participant code"
    )

    # ----------------------------------------------
    # AUDIO UPLOAD
    # ----------------------------------------------

    uploaded_audio = None

    if model_type in [
        "audio_only",
        "multimodal"
    ] or transcript_type == "asr":

        uploaded_audio = st.file_uploader(
            "Upload speech recording",
            type=[
                "wav",
                "mp3",
                "m4a",
                "flac"
            ],
            help="Maximum supported file size: 100 MB."
        )

    # ----------------------------------------------
    # REFERENCE TRANSCRIPT
    # ----------------------------------------------

    reference_transcript = ""

    if (
        model_type in [
            "text_only",
            "multimodal"
        ]
        and transcript_type == "reference"
    ):

        reference_transcript = st.text_area(
            "Enter reference transcript",
            height=160,
            placeholder="Paste the participant's reference transcript here."
        )

    # ----------------------------------------------
    # MODEL REQUIREMENTS
    # ----------------------------------------------

    if model_type == "audio_only":

        st.info(
            "Audio recording is required for the audio-only model."
        )

    elif model_type == "text_only":

        if transcript_type == "reference":

            st.info(
                "Enter a reference transcript. Audio is not required."
            )

        else:

            st.info(
                "Upload audio. Whisper will generate the transcript "
                "before text classification."
            )

    elif model_type == "multimodal":

        if transcript_type == "reference":

            st.info(
                "Both audio and a reference transcript are required."
            )

        else:

            st.info(
                "Upload audio. Whisper will generate the transcript "
                "for multimodal prediction."
            )

    st.divider()

    # ----------------------------------------------
    # GENERATE PREDICTION
    # ----------------------------------------------

    if st.button(
        "Generate Research Prediction",
        type="primary"
    ):

        if not participant_code.strip():

            st.error(
                "Please enter a participant code."
            )

        elif (
            model_type in [
                "audio_only",
                "multimodal"
            ]
            and uploaded_audio is None
        ):

            st.error(
                "Please upload an audio recording."
            )

        elif (
            transcript_type == "asr"
            and uploaded_audio is None
        ):

            st.error(
                "Audio is required for Whisper ASR."
            )

        elif (
            model_type in [
                "text_only",
                "multimodal"
            ]
            and transcript_type == "reference"
            and not reference_transcript.strip()
        ):

            st.error(
                "Please enter a reference transcript."
            )

        else:

            audio_path = None

            try:

                # ----------------------------------
                # SAVE TEMPORARY AUDIO FILE
                # ----------------------------------

                if uploaded_audio is not None:

                    suffix = Path(
                        uploaded_audio.name
                    ).suffix.lower()

                    file_descriptor, audio_path = tempfile.mkstemp(
                        suffix=suffix
                    )

                    os.close(file_descriptor)

                    with open(
                        audio_path,
                        "wb"
                    ) as audio_file:

                        audio_file.write(
                            uploaded_audio.getbuffer()
                        )

                # ----------------------------------
                # INITIALIZE CONTROLLER
                # ----------------------------------

                with st.spinner(
                    "Loading trained models and processing input..."
                ):

                    controller = load_prediction_controller()

                    # ----------------------------------
                    # TEXT-ONLY ASR
                    # ----------------------------------

                    prediction_transcript = None

                    if (
                        model_type == "text_only"
                        and transcript_type == "asr"
                    ):

                        prediction_transcript = (
                            controller.prediction_service
                            .audio_service
                            .generate_transcript(audio_path)
                        )

                    elif (
                        model_type in [
                            "text_only",
                            "multimodal"
                        ]
                        and transcript_type == "reference"
                    ):

                        prediction_transcript = reference_transcript

                    # ----------------------------------
                    # RUN BACKEND PREDICTION
                    # ----------------------------------

                    result = controller.process_prediction(
                        participant_code=participant_code.strip(),

                        model_type=model_type,

                        audio_path=audio_path,

                        transcript=prediction_transcript,

                        transcript_type=transcript_type
                    )

                # --------------------------------------
                # DISPLAY PREDICTION
                # --------------------------------------

                st.success(
                    "Research prediction generated successfully."
                )

                prediction = result["prediction"]

                explanation = result["explanation"]

                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted class",
                    prediction["predicted_class"]
                )

                col2.metric(
                    "Research model score",
                    f'{prediction["research_model_score"]:.4f}'
                )

                st.caption(
                    "The research model score is a model output, "
                    "not a clinically calibrated probability or "
                    "diagnostic certainty."
                )

                st.write(
                    f"**Model:** {model_type.replace('_', ' ').title()}"
                )

                if model_type != "audio_only":

                    st.write(
                        f"**Transcript source:** "
                        f"{transcript_type.upper()}"
                    )

                # ----------------------------------
                # DISPLAY TRANSCRIPT
                # ----------------------------------

                if prediction.get("transcript"):

                    st.subheader(
                        "Generated / Used Transcript"
                    )

                    st.text_area(
                        "Transcript",
                        value=prediction["transcript"],
                        height=180,
                        disabled=True
                    )

                # ----------------------------------
                # DISPLAY ATTENTION SUMMARY
                # ----------------------------------

                if explanation.get("attention_summary"):

                    st.subheader(
                        "Multimodal Attention Summary"
                    )

                    attention_summary = explanation[
                        "attention_summary"
                    ]

                    col1, col2 = st.columns(2)

                    col1.write("**Audio-to-text attention**")

                    col1.json(
                        attention_summary["audio_to_text"]
                    )

                    col2.write("**Text-to-audio attention**")

                    col2.json(
                        attention_summary["text_to_audio"]
                    )

                # ----------------------------------
                # DISPLAY SHAP STABILITY
                # ----------------------------------

                shap_information = explanation.get(
                    "shap_stability",
                    {}
                )

                if shap_information.get("available"):

                    st.subheader(
                        "Research SHAP Stability Information"
                    )

                    st.dataframe(
                        pd.DataFrame(
                            shap_information["records"]
                        ),
                        width="stretch",
                        hide_index=True
                    )

                    st.caption(
                        "These are global feature-ranking stability "
                        "results, not individual prediction-level "
                        "SHAP explanations."
                    )

                # ----------------------------------
                # REPORT DOWNLOAD
                # ----------------------------------

                st.subheader(
                    "Prediction Report"
                )

                report_path = Path(
                    result["report_path"]
                )

                if report_path.exists():

                    with open(
                        report_path,
                        "rb"
                    ) as report_file:

                        st.download_button(
                            label="Download Prediction Report",
                            data=report_file,
                            file_name=report_path.name,
                            mime="application/json"
                        )

                else:

                    st.warning(
                        "The report file could not be found."
                    )

                st.success(
                    "Prediction, transcript and explanation "
                    "records have been saved to the database."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

            finally:

                # ----------------------------------
                # REMOVE TEMPORARY AUDIO FILE
                # ----------------------------------

                if (
                    audio_path is not None
                    and os.path.exists(audio_path)
                ):

                    os.remove(audio_path)

    # ==================================================
    # PARTICIPANT PREDICTION HISTORY
    # ==================================================

    st.divider()

    st.subheader("Participant Prediction History")

    st.write(
        """
        Retrieve previously saved prediction records using
        the participant code.
        """
    )

    with st.form("prediction_history_form"):

        history_code = st.text_input(
            "Enter participant code to view history",
            placeholder="Example: VOX_TEXT_ASR_001"
        )

        view_history = st.form_submit_button(
            "View Prediction History"
        )

    if view_history:

        if not history_code.strip():

            st.warning(
                "Please enter a participant code."
            )

        else:

            try:

                with st.spinner(
                    "Retrieving prediction history..."
                ):

                    controller = load_prediction_controller()

                    history = controller.get_prediction_history(
                        history_code.strip()
                    )

                if history:

                    st.success(
                        f"Found {len(history)} prediction record(s)."
                    )

                    history_df = pd.DataFrame(history)

                    st.dataframe(
                        history_df,
                        width="stretch",
                        hide_index=True
                    )

                    # ----------------------------------
                    # HISTORY SUMMARY
                    # ----------------------------------

                    st.subheader("History Summary")

                    total_predictions = len(history_df)

                    model_count = history_df[
                        "model_name"
                    ].nunique()

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total predictions",
                        total_predictions
                    )

                    col2.metric(
                        "Model configurations used",
                        model_count
                    )

                else:

                    st.info(
                        "No prediction history found for this participant."
                    )

            except Exception as error:

                st.error(
                    f"Unable to retrieve prediction history: {error}"
                )

    # ==================================================
    # PARTICIPANT REPORT HISTORY
    # ==================================================

    st.divider()

    st.subheader("Participant Report History")

    st.write(
        """
        Retrieve previously generated research reports
        using the participant code.
        """
    )

    with st.form("report_history_form"):

        report_code = st.text_input(
            "Enter participant code to view reports",
            placeholder="Example: REPORT_TEST_001"
        )

        view_reports = st.form_submit_button(
            "View Saved Reports"
        )

    if view_reports:

        if not report_code.strip():

            st.warning(
                "Please enter a participant code."
            )

        else:

            try:

                with st.spinner(
                    "Retrieving saved reports..."
                ):

                    controller = load_prediction_controller()

                    reports = controller.get_report_history(
                        report_code.strip()
                    )

                if reports:

                    st.success(
                        f"Found {len(reports)} saved report(s)."
                    )

                    reports_df = pd.DataFrame(reports)

                    st.dataframe(
                        reports_df,
                        width="stretch",
                        hide_index=True
                    )

                    # ----------------------------------
                    # SELECT INDIVIDUAL REPORT
                    # ----------------------------------

                    st.subheader("Select a Report")

                    selected_report = st.selectbox(
                        "Choose report",
                        options=[
                            report["filename"]
                            for report in reports
                        ],
                        key="selected_saved_report"
                    )

                    if selected_report:

                        saved_report = controller.get_saved_report(
                            selected_report
                        )

                        if saved_report:

                            st.subheader("Report Details")

                            st.json(saved_report)

                            report_json = json.dumps(
                                saved_report,
                                indent=4,
                                ensure_ascii=False
                            )

                            st.download_button(
                                label="Download Selected Report",
                                data=report_json,
                                file_name=selected_report,
                                mime="application/json",
                                key="download_saved_report"
                            )

                        else:

                            st.warning(
                                "Selected report could not be retrieved."
                            )

                else:

                    st.info(
                        "No saved reports found for this participant."
                    )

            except Exception as error:

                st.error(
                    f"Unable to retrieve report history: {error}"
                )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Alzheimer's Speech-Text Research Project | Review 2 | "
    "Research demonstration only"
)
