
import torch
import torch.nn as nn

from models.audio_encoder import WhisperAudioEncoder


class AudioOnlyClassifier(nn.Module):

    def __init__(self, freeze_encoder=True):
        super().__init__()

        self.audio_encoder = WhisperAudioEncoder(
            model_name="small",
            freeze=freeze_encoder
        )

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, audio_features):

        audio_embeddings = self.audio_encoder(audio_features)

        # Mean pooling across audio time steps
        audio_vector = audio_embeddings.mean(dim=1)

        logits = self.classifier(audio_vector)

        return logits
