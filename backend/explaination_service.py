
from pathlib import Path
import json
import numpy as np


class ExplanationService:

    def __init__(self, results_dir="outputs/results/final_consolidated"):
        self.results_dir = Path(results_dir)

    def summarize_attention(self, prediction_result):
        """
        Summarize bidirectional cross-attention weights
        returned by the multimodal prediction model.
        """

        if "audio_attention_weights" not in prediction_result:
            raise ValueError("Audio attention weights are unavailable.")

        if "text_attention_weights" not in prediction_result:
            raise ValueError("Text attention weights are unavailable.")

        audio_weights = np.asarray(
            prediction_result["audio_attention_weights"],
            dtype=float
        )

        text_weights = np.asarray(
            prediction_result["text_attention_weights"],
            dtype=float
        )

        if audio_weights.ndim != 2 or text_weights.ndim != 2:
            raise ValueError("Attention weights must be two-dimensional.")

        if not np.isfinite(audio_weights).all():
            raise ValueError("Audio attention contains invalid values.")

        if not np.isfinite(text_weights).all():
            raise ValueError("Text attention contains invalid values.")

        return {
            "audio_to_text": {
                "shape": list(audio_weights.shape),
                "mean": float(audio_weights.mean()),
                "std": float(audio_weights.std()),
                "max": float(audio_weights.max())
            },
            "text_to_audio": {
                "shape": list(text_weights.shape),
                "mean": float(text_weights.mean()),
                "std": float(text_weights.std()),
                "max": float(text_weights.max())
            }
        }

    def load_shap_results(self):
        """
        Load existing SHAP stability results, if available.
        """

        shap_file = self.results_dir / "shap_stability.csv"

        if not shap_file.exists():
            return {
                "available": False,
                "message": "SHAP stability results were not found."
            }

        import pandas as pd

        dataframe = pd.read_csv(shap_file)

        return {
            "available": True,
            "file": str(shap_file),
            "records": dataframe.to_dict(orient="records")
        }

    def generate_explanation(self, prediction_result):

        attention_summary = None

        if prediction_result.get("model_type") == "multimodal":
            attention_summary = self.summarize_attention(
                prediction_result
            )

        return {
            "predicted_class": prediction_result.get("predicted_class"),
            "research_model_score": prediction_result.get(
                "research_model_score"
            ),
            "model_type": prediction_result.get("model_type"),
            "attention_summary": attention_summary,
            "shap_stability": self.load_shap_results(),
            "disclaimer": (
                "These explanations describe model behaviour "
                "and are not clinical diagnostic evidence."
            )
        }
