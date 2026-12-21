
from pathlib import Path

import torch

from backend.audio_service import AudioService
from backend.transcript_service import TranscriptService

from models.cached_audio_only_model import CachedAudioOnlyClassifier
from models.cached_multimodal_model import CachedMultimodalClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"


class PredictionService:

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        print("Initializing VoxExplain prediction service...")

        # Load existing audio and transcript services.
        self.audio_service = AudioService(
            device=str(self.device)
        )

        self.transcript_service = TranscriptService(
            device=str(self.device)
        )

        # Load trained audio-only classifier.
        print("Loading audio-only classifier...")

        self.audio_model = self._load_model(
            CachedAudioOnlyClassifier(),
            "best_cached_audio_model.pth"
        )

        # Load reference-transcript multimodal classifier.
        print("Loading reference multimodal classifier...")

        self.multimodal_reference_model = self._load_model(
            CachedMultimodalClassifier(),
            "best_cached_multimodal_model.pth"
        )

        # Load ASR-transcript multimodal classifier.
        print("Loading ASR multimodal classifier...")

        self.multimodal_asr_model = self._load_model(
            CachedMultimodalClassifier(),
            "best_cached_multimodal_asr_model.pth"
        )

        print("VoxExplain prediction service ready.")

    def _load_model(self, model, checkpoint_name):

        checkpoint_path = CHECKPOINT_DIR / checkpoint_name

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        state_dict = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        return model

    @staticmethod
    def _format_result(logits, model_type, transcript_type=None):

        score = torch.sigmoid(logits).item()

        predicted_class = "AD" if score >= 0.5 else "HC"

        result = {
            "model_type": model_type,
            "predicted_class": predicted_class,
            "research_model_score": round(score, 4),
            "threshold": 0.5
        }

        if transcript_type is not None:
            result["transcript_type"] = transcript_type

        return result

    def predict_audio(self, audio_path):

        audio_embeddings = self.audio_service.extract_embeddings(
            audio_path
        )

        audio_embeddings = audio_embeddings.unsqueeze(0).to(
            self.device
        )

        with torch.inference_mode():

            logits = self.audio_model(audio_embeddings)

        return self._format_result(
            logits,
            model_type="audio_only"
        )

    def predict_text(
        self,
        transcript,
        transcript_type="reference"
    ):

        return self.transcript_service.process_transcript(
            transcript,
            transcript_type=transcript_type
        )

    def _get_transcript(
        self,
        audio_path,
        transcript,
        transcript_type
    ):

        if transcript is not None:

            if not isinstance(transcript, str) or not transcript.strip():
                raise ValueError("Transcript cannot be empty.")

            return transcript

        if transcript_type == "asr":

            if audio_path is None:
                raise ValueError(
                    "Audio path is required to generate an ASR transcript."
                )

            return self.audio_service.generate_transcript(
                audio_path
            )

        raise ValueError(
            "A reference transcript must be supplied manually."
        )

    def predict_multimodal(
        self,
        audio_path,
        transcript=None,
        transcript_type="reference"
    ):

        if transcript_type not in ("reference", "asr"):
            raise ValueError(
                "transcript_type must be 'reference' or 'asr'."
            )

        if audio_path is None:
            raise ValueError(
                "Audio path is required for multimodal prediction."
            )

        # Extract audio representations.
        audio_embeddings = self.audio_service.extract_embeddings(
            audio_path
        )

        audio_embeddings = audio_embeddings.unsqueeze(0).to(
            self.device
        )

        # Obtain reference or ASR transcript.
        transcript = self._get_transcript(
            audio_path,
            transcript,
            transcript_type
        )

        # Tokenize using the existing BERT tokenizer.
        tokens = self.transcript_service.tokenizer(
            transcript,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)

        # Extract BERT contextual embeddings.
        with torch.inference_mode():

            encoder_output = self.transcript_service.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            text_embeddings = encoder_output.last_hidden_state

            if transcript_type == "reference":
                model = self.multimodal_reference_model
            else:
                model = self.multimodal_asr_model

            logits, audio_weights, text_weights = model(
                audio_embeddings,
                text_embeddings,
                attention_mask
            )

        result = self._format_result(
            logits,
            model_type="multimodal",
            transcript_type=transcript_type
        )

        # Return attention weights for later explainability.
        result["audio_attention_weights"] = (
            audio_weights.squeeze(0).cpu().tolist()
        )

        result["text_attention_weights"] = (
            text_weights.squeeze(0).cpu().tolist()
        )

        result["transcript"] = transcript

        return result

    def predict(
        self,
        model_type,
        audio_path=None,
        transcript=None,
        transcript_type="reference"
    ):

        if model_type == "audio_only":

            if audio_path is None:
                raise ValueError(
                    "Audio path is required for audio-only prediction."
                )

            return self.predict_audio(audio_path)

        elif model_type == "text_only":

            if transcript is None:
                transcript = self._get_transcript(
                    audio_path,
                    transcript,
                    transcript_type
                )

            result = self.predict_text(
                transcript,
                transcript_type
            )

            result["model_type"] = "text_only"
            result["transcript"] = transcript

            return result

        elif model_type == "multimodal":

            return self.predict_multimodal(
                audio_path=audio_path,
                transcript=transcript,
                transcript_type=transcript_type
            )

        else:

            raise ValueError(
                "model_type must be audio_only, text_only, or multimodal."
            )
