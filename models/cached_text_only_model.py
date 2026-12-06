
import torch
import torch.nn as nn


class CachedTextOnlyClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, text_embeddings, attention_mask):

        mask = attention_mask.unsqueeze(-1).float()

        masked_embeddings = text_embeddings * mask

        text_vector = masked_embeddings.sum(dim=1)

        token_count = mask.sum(dim=1).clamp(min=1)

        text_vector = text_vector / token_count

        logits = self.classifier(text_vector)

        return logits
