

import torch
import torch.nn as nn
import torch.nn.functional as F


class OTKE(nn.Module):

    def __init__(
        self,
        hidden_size=768,
        num_prototypes=16,
        temperature=0.1,
        sinkhorn_iterations=10
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_prototypes = num_prototypes
        self.temperature = temperature
        self.sinkhorn_iterations = sinkhorn_iterations

        # Trainable reference points
        self.reference_points = nn.Parameter(
            torch.randn(num_prototypes, hidden_size) * 0.02
        )

    def forward(self, audio_features, audio_mask=None):

        # audio_features: [batch, time, hidden_size]
        batch_size, time_steps, hidden_size = audio_features.shape

        if audio_mask is None:
            audio_mask = torch.ones(
                batch_size,
                time_steps,
                device=audio_features.device
            )

        audio_mask = audio_mask.float()

        # Normalize audio features and reference points
        audio_norm = F.normalize(audio_features, dim=-1)
        reference_norm = F.normalize(
            self.reference_points,
            dim=-1
        )

        # Similarity between audio tokens and reference points
        scores = torch.matmul(
            audio_norm,
            reference_norm.T
        ) / self.temperature

        # Exclude padded audio positions
        scores = scores.masked_fill(
            audio_mask.unsqueeze(-1) == 0,
            -1e4
        )

        # Kernel matrix
        scores = scores - scores.max(dim=-1, keepdim=True).values
        kernel = torch.exp(scores)

        kernel = kernel * audio_mask.unsqueeze(-1)

        # Transport marginals
        valid_count = audio_mask.sum(dim=1, keepdim=True).clamp(min=1)

        row_marginal = audio_mask / valid_count

        column_marginal = torch.full(
            (batch_size, self.num_prototypes),
            1.0 / self.num_prototypes,
            device=audio_features.device
        )

        # Sinkhorn scaling
        u = torch.ones_like(row_marginal)
        v = torch.ones_like(column_marginal)

        for _ in range(self.sinkhorn_iterations):

            kv = torch.bmm(
                kernel,
                v.unsqueeze(-1)
            ).squeeze(-1).clamp(min=1e-8)

            u = row_marginal / kv

            ktu = torch.bmm(
                kernel.transpose(1, 2),
                u.unsqueeze(-1)
            ).squeeze(-1).clamp(min=1e-8)

            v = column_marginal / ktu

        # Transport assignment
        transport = (
            u.unsqueeze(-1)
            * kernel
            * v.unsqueeze(1)
        )

        # Aggregate audio features into fixed-size representations
        aggregated = torch.bmm(
            transport.transpose(1, 2),
            audio_features
        )

        column_mass = transport.sum(dim=1).unsqueeze(-1).clamp(min=1e-8)

        output = aggregated / column_mass

        return output
