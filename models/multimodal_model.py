
import torch
import torch.nn as nn

from models.audio_encoder import WhisperAudioEncoder
from models.text_encoder import TextEncoder
from models.otke import OTKE
from models.cross_attention import BidirectionalCrossAttention


class MultimodalClassifier(nn.Module):

    def __init__(self, freeze_encoders=True):
        super().__init__()

        # 1. Pretrained encoders
        self.audio_encoder = WhisperAudioEncoder(
            model_name="small",
            freeze=freeze_encoders
        )

        self.text_encoder = TextEncoder()

        if freeze_encoders:
            for parameter in self.text_encoder.parameters():
                parameter.requires_grad = False

        # 2. Project both modalities to 256 dimensions
        self.audio_projection = nn.Linear(768, 256)
        self.text_projection = nn.Linear(768, 256)

        # 3. OTKE audio aggregation
        self.otke = OTKE(
            hidden_size=256,
            num_prototypes=16
        )

        # 4. Bidirectional cross-attention
        self.cross_attention = BidirectionalCrossAttention(
            hidden_size=256,
            heads=4
        )

        # 5. Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(
        self,
        audio_features,
        input_ids,
        attention_mask
    ):

        # Whisper audio embeddings
        audio_embeddings = self.audio_encoder(
            audio_features
        )

        # Project audio embeddings
        audio_embeddings = self.audio_projection(
            audio_embeddings
        )

        # Aggregate audio representations
        audio_embeddings = self.otke(
            audio_embeddings
        )

        # BERT text embeddings
        text_embeddings = self.text_encoder(
            input_ids,
            attention_mask
        )

        # Project text embeddings
        text_embeddings = self.text_projection(
            text_embeddings
        )

        # Bidirectional cross-attention
        audio_output, text_output, audio_weights, text_weights = (
            self.cross_attention(
                audio_embeddings,
                text_embeddings,
                text_mask=attention_mask
            )
        )

        # Mean pooling
        audio_vector = audio_output.mean(dim=1)

        mask = attention_mask.unsqueeze(-1).float()

        text_vector = (
            (text_output * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        # Feature fusion
        combined = torch.cat(
            [audio_vector, text_vector],
            dim=1
        )

        # AD / HC prediction
        logits = self.classifier(combined)

        return logits, audio_weights, text_weights
