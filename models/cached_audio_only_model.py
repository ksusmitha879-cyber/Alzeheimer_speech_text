
import torch
import torch.nn as nn


class CachedAudioOnlyClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, audio_embeddings):

        audio_vector = audio_embeddings.mean(dim=1)

        logits = self.classifier(audio_vector)

        return logits
