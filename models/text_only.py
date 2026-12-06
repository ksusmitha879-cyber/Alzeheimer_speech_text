
import torch
import torch.nn as nn

from models.text_encoder import TextEncoder


class TextOnlyClassifier(nn.Module):

    def __init__(self, freeze_encoder=True):
        super().__init__()

        self.text_encoder = TextEncoder()

        # Freeze BERT initially to reduce CPU training cost
        if freeze_encoder:
            for parameter in self.text_encoder.parameters():
                parameter.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, attention_mask):

        text_embeddings = self.text_encoder(
            input_ids,
            attention_mask
        )

        # Mask-aware mean pooling
        mask = attention_mask.unsqueeze(-1).float()

        pooled = (text_embeddings * mask).sum(dim=1)

        pooled = pooled / mask.sum(dim=1).clamp(min=1e-9)

        logits = self.classifier(pooled)

        return logits
