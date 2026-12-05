import torch
import torch.nn as nn

class FusionClassifier(nn.Module):

    def __init__(self, hidden_size=256):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, audio_features, text_features):

        audio_vector = audio_features.mean(dim=1)
        text_vector = text_features.mean(dim=1)

        combined = torch.cat(
            [audio_vector, text_vector],
            dim=1
        )

        logits = self.classifier(combined)

        return logits