
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from models.cached_text_only_model import CachedTextOnlyClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

TOKENIZER_NAME = "bert-base-uncased"
MAX_TEXT_LENGTH = 512


class TranscriptService:

    def __init__(self, device=None):

        self.device = torch.device(
            device if device else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )

        print("Loading BERT tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_NAME
        )

        print("Loading BERT text encoder...")
        self.text_encoder = AutoModel.from_pretrained(
            TOKENIZER_NAME
        ).to(self.device)

        self.text_encoder.eval()

        self.models = {}

        print("Loading reference transcript classifier...")
        self.models["reference"] = self._load_classifier(
            CHECKPOINT_DIR / "best_cached_text_model.pth"
        )

        print("Loading ASR transcript classifier...")
        self.models["asr"] = self._load_classifier(
            CHECKPOINT_DIR / "best_cached_text_asr_model.pth"
        )

        print("Transcript service loaded successfully.")

    def _load_classifier(self, checkpoint_path):

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        model = CachedTextOnlyClassifier()

        state_dict = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        return model

    def process_transcript(
        self,
        transcript,
        transcript_type="reference"
    ):

        if not isinstance(transcript, str):
            raise TypeError("Transcript must be a string.")

        if not transcript.strip():
            raise ValueError("Transcript cannot be empty.")

        if transcript_type not in self.models:
            raise ValueError(
                "transcript_type must be 'reference' or 'asr'."
            )

        tokens = self.tokenizer(
            transcript,
            max_length=MAX_TEXT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)

        with torch.inference_mode():

            encoder_output = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            text_embeddings = encoder_output.last_hidden_state

            classifier = self.models[transcript_type]

            logits = classifier(
                text_embeddings,
                attention_mask
            )

            score = torch.sigmoid(logits).item()

        predicted_class = "AD" if score >= 0.5 else "HC"

        return {
            "transcript_type": transcript_type,
            "predicted_class": predicted_class,
            "research_model_score": round(score, 4),
            "threshold": 0.5,
            "token_count": int(attention_mask.sum().item())
        }
