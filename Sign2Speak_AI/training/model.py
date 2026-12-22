"""Small temporal Transformer for landmark sequences (CPU-friendly, ~0.5 M params)."""
from __future__ import annotations

import torch
import torch.nn as nn

from config import SEQ_LEN


class SignNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int, d: int = 128, layers: int = 2,
                 heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        self.proj = nn.Sequential(nn.Linear(n_features, d), nn.LayerNorm(d), nn.Dropout(dropout))
        self.conv = nn.Conv1d(d, d, 3, padding=1)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu",
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, n_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:     # x (B,T,F) raw features -> (B, 2d) embedding
        x = (x - self.mean) / self.std
        h = self.proj(x)
        h = h + torch.nn.functional.gelu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        h = self.encoder(h + self.pos)
        h = self.norm(h)
        return torch.cat([h.mean(1), h.max(1).values], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # logits
        return self.head(self.features(x))
