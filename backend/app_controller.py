
import json

from database import initialize_database, DatabaseRepository

from backend.prediction_service import PredictionService
from backend.explaination_service import ExplanationService
from backend.report_service import ReportService


class VoxExplainController:

    def __init__(self, device="cpu"):

        print("Initializing VoxExplain application controller...")

        initialize_database()

        self.repository = DatabaseRepository()
        self.prediction_service = PredictionService(device=device)
        self.explanation_service = ExplanationService()
        self.report_service = ReportService()

        print("VoxExplain application controller ready.")

    def process_prediction(
        self,
        participant_code,
        model_type,
        audio_path=None,
        transcript=None,
        transcript_type="reference"
    ):

        if not participant_code or not participant_code.strip():
            raise ValueError("Participant code is required.")

        if model_type not in ("audio_only", "text_only", "multimodal"):
            raise ValueError("Unsupported model type.")

        prediction_result = self.prediction_service.predict(
            model_type=model_type,
            audio_path=audio_path,
            transcript=transcript,
            transcript_type=transcript_type
        )

        explanation_result = self.explanation_service.generate_explanation(
            prediction_result
        )

        participant_id = self.repository.add_participant(
            participant_code.strip()
        )

        transcript_id = None
        generated_transcript = prediction_result.get("transcript")

        if generated_transcript:

            source = prediction_result.get(
                "transcript_type",
                transcript_type
            )

            transcript_id = self.repository.add_transcript(
                participant_id=participant_id,
                transcript=generated_transcript,
                transcript_source=source
            )

        model_name = model_type

        if model_type != "audio_only":
            model_name = f"{model_type}_{transcript_type}"

        prediction_id = self.repository.add_prediction(
            participant_id=participant_id,
            model_name=model_name,
            predicted_class=prediction_result["predicted_class"],
            prediction_score=prediction_result["research_model_score"]
        )

        explanation_id = self.repository.add_explanation(
            prediction_id=prediction_id,
            explanation_type=model_type,
            explanation_data=json.dumps(
                explanation_result,
                ensure_ascii=False
            )
        )

        report_result = self.report_service.generate_report(
            prediction_result=prediction_result,
            explanation_result=explanation_result,
            participant_id=participant_code.strip()
        )

        return {
            "participant_id": participant_id,
            "transcript_id": transcript_id,
            "prediction_id": prediction_id,
            "explanation_id": explanation_id,
            "prediction": prediction_result,
            "explanation": explanation_result,
            "report_path": report_result["report_path"]
        }

    def get_prediction_history(self, participant_code):

        if not participant_code or not participant_code.strip():
            return []

        participant_id = self.repository.get_participant_id(
            participant_code.strip()
        )

        if participant_id is None:
            return []

        return self.repository.get_prediction_history(participant_id)

    def get_report_history(self, participant_code):

        if not participant_code or not participant_code.strip():
            return []

        return self.report_service.get_reports(
            participant_code.strip()
        )

    def get_saved_report(self, filename):

        return self.report_service.get_report(filename)
