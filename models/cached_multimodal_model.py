
import torch
import torch.nn as nn

from models.otke import OTKE
from models.cross_attention import BidirectionalCrossAttention


class CachedMultimodalClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.audio_projection = nn.Linear(768, 256)
        self.text_projection = nn.Linear(768, 256)

        self.otke = OTKE(
            hidden_size=256,
            num_prototypes=16
        )

        self.cross_attention = BidirectionalCrossAttention(
            hidden_size=256,
            heads=4
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(
        self,
        audio_embeddings,
        text_embeddings,
        attention_mask
    ):

        audio = self.audio_projection(audio_embeddings)
        text = self.text_projection(text_embeddings)

        audio = self.otke(audio)

        audio_output, text_output, audio_weights, text_weights = (
            self.cross_attention(
                audio,
                text,
                text_mask=attention_mask
            )
        )

        audio_vector = audio_output.mean(dim=1)

        mask = attention_mask.unsqueeze(-1).float()

        text_vector = (
            (text_output * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        combined = torch.cat(
            [audio_vector, text_vector],
            dim=1
        )

        logits = self.classifier(combined)

        return logits, audio_weights, text_weights

