"""Small dependency-free Conformer blocks for the experimental decoder."""

from __future__ import annotations

import torch
from torch import nn


class FeedForwardModule(nn.Module):
    def __init__(self, dimension: int, hidden_dimension: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, hidden_dimension),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, dimension),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class ConvolutionModule(nn.Module):
    def __init__(self, dimension: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("Conformer convolution kernel must be odd")
        self.normalization = nn.LayerNorm(dimension)
        self.pointwise_in = nn.Conv1d(dimension, dimension * 2, kernel_size=1)
        self.depthwise = nn.Conv1d(
            dimension,
            dimension,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dimension,
        )
        self.batch_normalization = nn.BatchNorm1d(dimension)
        self.pointwise_out = nn.Conv1d(dimension, dimension, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.normalization(inputs).transpose(1, 2)
        values = nn.functional.glu(self.pointwise_in(values), dim=1)
        values = self.depthwise(values)
        values = nn.functional.silu(self.batch_normalization(values))
        values = self.pointwise_out(values).transpose(1, 2)
        return self.dropout(values)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dimension: int,
        hidden_dimension: int,
        attention_heads: int,
        convolution_kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.feed_forward_in = FeedForwardModule(dimension, hidden_dimension, dropout)
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, attention_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.convolution = ConvolutionModule(dimension, convolution_kernel_size, dropout)
        self.feed_forward_out = FeedForwardModule(dimension, hidden_dimension, dropout)
        self.output_norm = nn.LayerNorm(dimension)

    def forward(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        values = inputs + 0.5 * self.feed_forward_in(inputs)
        normalized = self.attention_norm(values)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        values = values + self.attention_dropout(attended)
        values = values + self.convolution(values)
        values = values + 0.5 * self.feed_forward_out(values)
        return self.output_norm(values)


class ConformerEncoder(nn.Module):
    def __init__(
        self,
        dimension: int,
        hidden_dimension: int,
        attention_heads: int,
        layer_count: int,
        convolution_kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            ConformerBlock(
                dimension,
                hidden_dimension,
                attention_heads,
                convolution_kernel_size,
                dropout,
            )
            for _ in range(layer_count)
        )

    def forward(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        values = inputs
        for layer in self.layers:
            values = layer(values, padding_mask)
        return values
