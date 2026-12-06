
import torch
import torch.nn as nn


class BidirectionalCrossAttention(nn.Module):

    def __init__(self, hidden_size=256, heads=4, dropout=0.1):
        super().__init__()

        self.audio_to_text = nn.MultiheadAttention(
            hidden_size,
            heads,
            dropout=dropout,
            batch_first=True
        )

        self.text_to_audio = nn.MultiheadAttention(
            hidden_size,
            heads,
            dropout=dropout,
            batch_first=True
        )

        self.audio_norm = nn.LayerNorm(hidden_size)
        self.text_norm = nn.LayerNorm(hidden_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, audio, text, audio_mask=None, text_mask=None):

        audio_context, audio_weights = self.audio_to_text(
            query=audio,
            key=text,
            value=text,
            key_padding_mask=(
                ~text_mask.bool() if text_mask is not None else None
            ),
            need_weights=True
        )

        text_context, text_weights = self.text_to_audio(
            query=text,
            key=audio,
            value=audio,
            key_padding_mask=(
                ~audio_mask.bool() if audio_mask is not None else None
            ),
            need_weights=True
        )

        audio_output = self.audio_norm(
            audio + self.dropout(audio_context)
        )

        text_output = self.text_norm(
            text + self.dropout(text_context)
        )

        return (
            audio_output,
            text_output,
            audio_weights,
            text_weights
        )
