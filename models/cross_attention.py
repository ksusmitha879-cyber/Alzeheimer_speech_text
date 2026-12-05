import torch
import torch.nn as nn

class BidirectionalCrossAttention(nn.Module):

    def __init__(self, hidden_size=256, heads=4):
        super().__init__()

        self.audio_to_text = nn.MultiheadAttention(
            hidden_size,
            heads,
            batch_first=True
        )

        self.text_to_audio = nn.MultiheadAttention(
            hidden_size,
            heads,
            batch_first=True
        )

    def forward(self, audio, text):

        audio_context, audio_weights = self.audio_to_text(
            query=audio,
            key=text,
            value=text,
            need_weights=True
        )

        text_context, text_weights = self.text_to_audio(
            query=text,
            key=audio,
            value=audio,
            need_weights=True
        )

        return (
            audio_context,
            text_context,
            audio_weights,
            text_weights
        )