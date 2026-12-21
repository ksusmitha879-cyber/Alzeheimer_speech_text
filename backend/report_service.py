
from pathlib import Path
from datetime import datetime
import json
import re


class ReportService:

    def __init__(self, output_dir="outputs/reports"):

        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        prediction_result,
        explanation_result,
        participant_id=None
    ):

        now = datetime.now()

        report = {
            "participant_id": participant_id,
            "generated_at": now.isoformat(timespec="seconds"),

            "prediction": {
                "model_type": prediction_result.get("model_type"),

                "predicted_class": prediction_result.get(
                    "predicted_class"
                ),

                "research_model_score": prediction_result.get(
                    "research_model_score"
                ),

                "threshold": prediction_result.get("threshold"),

                "transcript_type": prediction_result.get(
                    "transcript_type"
                )
            },

            "transcript": prediction_result.get("transcript"),

            "explanation": explanation_result,

            "disclaimer": (
                "VoxExplain is a research prototype. "
                "Its outputs are not medical diagnoses and "
                "must not be used as a substitute for "
                "professional clinical assessment."
            )
        }

        # Create a safe participant identifier for the filename
        participant_name = str(
            participant_id or "unknown"
        )

        safe_participant = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            participant_name
        )

        # Microseconds help prevent filename collisions
        timestamp = now.strftime("%Y%m%d_%H%M%S_%f")

        filename = (
            f"voexplain_{safe_participant}_{timestamp}.json"
        )

        report_path = self.output_dir / filename

        with open(report_path, "w", encoding="utf-8") as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        return {
            "report_path": str(report_path),
            "report": report
        }

    def get_reports(self, participant_id=None):
        """
        Retrieve saved reports.

        If participant_id is supplied, return only that
        participant's reports.
        """

        reports = []

        for report_path in self.output_dir.glob("*.json"):

            try:

                with open(
                    report_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    report = json.load(file)

                if participant_id is not None:

                    if str(report.get("participant_id")) != str(
                        participant_id
                    ):
                        continue

                prediction = report.get("prediction", {})

                reports.append({
                    "filename": report_path.name,
                    "report_path": str(report_path),
                    "participant_id": report.get("participant_id"),
                    "generated_at": report.get("generated_at"),
                    "model_type": prediction.get("model_type"),
                    "predicted_class": prediction.get(
                        "predicted_class"
                    ),
                    "research_model_score": prediction.get(
                        "research_model_score"
                    )
                })

            except (OSError, json.JSONDecodeError):
                # Ignore unreadable or invalid JSON reports
                continue

        reports.sort(
            key=lambda item: item.get("generated_at") or "",
            reverse=True
        )

        return reports

    def get_report(self, filename):
        """
        Retrieve the complete contents of one saved report.
        Only filenames inside the reports directory are accepted.
        """

        if not filename or Path(filename).name != filename:
            raise ValueError("Invalid report filename.")

        report_path = (self.output_dir / filename).resolve()

        if report_path.parent != self.output_dir:
            raise ValueError("Invalid report location.")

        if not report_path.is_file():
            return None

        try:

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:

                return json.load(file)

        except json.JSONDecodeError:
            raise ValueError("The selected report contains invalid JSON.")
