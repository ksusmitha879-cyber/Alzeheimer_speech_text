
import torch
import torch.nn as nn
import whisper


class WhisperAudioEncoder(nn.Module):

    def __init__(
        self,
        model_name="small",
        freeze=True
    ):
        super().__init__()

        self.whisper = whisper.load_model(
            model_name,
            device="cpu"
        )

        self.encoder = self.whisper.encoder

        self.hidden_size = (
            self.encoder.ln_post.normalized_shape[0]
        )

        self.freeze = freeze

        if self.freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

            self.encoder.eval()

    def train(self, mode=True):

        super().train(mode)

        # Keep the frozen Whisper encoder in evaluation mode
        if self.freeze:
            self.encoder.eval()

        return self

    def forward(self, audio_features):

        # Accepted input shapes:
        # [chunks, 80, 3000]
        # [batch, chunks, 80, 3000]

        if audio_features.dim() == 3:
            audio_features = audio_features.unsqueeze(0)

        if audio_features.dim() != 4:
            raise ValueError(
                "Expected audio shape [batch, chunks, 80, 3000]"
            )

        batch_size, num_chunks, mel_bins, frames = (
            audio_features.shape
        )

        if mel_bins != 80 or frames != 3000:
            raise ValueError(
                "Whisper expects Mel features with shape [80, 3000]"
            )

        # Process every chunk independently
        audio_features = audio_features.reshape(
            batch_size * num_chunks,
            mel_bins,
            frames
        )

        if self.freeze:
            with torch.no_grad():
                embeddings = self.encoder(audio_features)
        else:
            embeddings = self.encoder(audio_features)

        # Restore participant and chunk dimensions
        embeddings = embeddings.reshape(
            batch_size,
            num_chunks * embeddings.shape[1],
            self.hidden_size
        )

        return embeddings

