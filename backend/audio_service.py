
from pathlib import Path

import torch

from backend.data_validator import validate_audio
from models.audio_encoder import WhisperAudioEncoder
from training.extract_embeddings import extract_audio_features


class AudioService:
    """
    Processes uploaded speech recordings using the
    existing frozen Whisper-small audio encoder.

    Outputs:
        1. Audio embeddings
        2. Whisper-generated ASR transcript
    """

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        print("Loading Whisper-small audio encoder...")

        self.encoder = WhisperAudioEncoder(
            model_name="small",
            freeze=True
        ).to(self.device)

        self.encoder.eval()

        print("Whisper audio encoder loaded successfully.")

    @torch.inference_mode()
    def extract_embeddings(self, audio_path):

        audio_path = Path(audio_path)

        validate_audio(audio_path)

        # Reuse existing project audio preprocessing.
        audio_features = extract_audio_features(
            audio_path
        )

        if audio_features.numel() == 0:
            raise ValueError("No audio content detected.")

        audio_features = audio_features.unsqueeze(0).to(
            self.device
        )

        # Extract Whisper encoder representations.
        embeddings = self.encoder(audio_features)

        return embeddings.squeeze(0).cpu()

    def generate_transcript(self, audio_path):

        audio_path = Path(audio_path)

        validate_audio(audio_path)

        # Reuse the Whisper model already loaded
        # inside WhisperAudioEncoder.
        result = self.encoder.whisper.transcribe(
            str(audio_path),
            task="transcribe",
            fp16=False
        )

        transcript = result.get("text", "").strip()

        if not transcript:
            raise ValueError(
                "Whisper could not generate a transcript."
            )

        return transcript

    def process_audio(
        self,
        audio_path,
        generate_asr=True
    ):

        embeddings = self.extract_embeddings(
            audio_path
        )

        transcript = None

        if generate_asr:
            transcript = self.generate_transcript(
                audio_path
            )

        return {
            "audio_embeddings": embeddings,
            "transcript": transcript
        }
