
from dataclasses import dataclass
from typing import Optional


@dataclass
class Participant:

    participant_code: str


@dataclass
class SpeechTranscript:

    participant_id: int
    transcript: str
    transcript_source: str


@dataclass
class ModelPrediction:

    participant_id: int
    model_name: str
    predicted_class: str
    prediction_score: Optional[float] = None


@dataclass
class EvaluationExplanation:

    prediction_id: int
    explanation_type: str
    explanation_data: Optional[str] = None
