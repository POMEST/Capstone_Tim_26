"""Arsitektur Transformer Encoder 1D untuk klasifikasi penghalang kipas (NIM 123450046).

Masukan baku protokol Tim 26: jendela 1 detik bergrid 400 Hz dengan 7 kanal
(6 sumbu IMU ``ax..gz`` + 1 kanal ``arus``), berbentuk ``[B, 400, 7]``.
"""
from __future__ import annotations

import torch
from torch import nn
import numpy as np


def ke_waktu_pertama(X: np.ndarray, layout: str = "auto") -> np.ndarray:
    """Pastikan susunan array menjadi [N, T, C] (float32)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Masukan harus berdimensi 3 [N, T, C] atau [N, C, T], diterima {arr.shape}")
    if layout == "ntc":
        return arr
    if layout == "nct":
        return np.transpose(arr, (0, 2, 1))
    # auto: panjang waktu (400) lebih besar dari jumlah kanal (<= 16)
    if arr.shape[1] < arr.shape[2]:
        return np.transpose(arr, (0, 2, 1))
    return arr


def hitung_parameter(model: nn.Module) -> int:
    """Hitung jumlah parameter yang dapat dilatih."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class KipasTransformer(nn.Module):
    """Patch-based Transformer Encoder untuk sinyal multivariat kipas."""

    def __init__(
        self,
        in_channels: int = 7,
        seq_len: int = 400,
        num_classes: int = 4,
        patch_size: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        pool_mode: str = "cls",
    ) -> None:
        super().__init__()
        if seq_len % patch_size != 0:
            raise ValueError(f"seq_len ({seq_len}) harus habis dibagi patch_size ({patch_size})")
        if pool_mode not in ("cls", "mean"):
            raise ValueError(f"pool_mode harus 'cls' atau 'mean', diterima {pool_mode!r}")

        self.in_channels = in_channels
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.pool_mode = pool_mode

        # Patch embedding via Conv1d ber-stride = patch_size
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        n_pos = self.num_patches + (1 if pool_mode == "cls" else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, d_model))
        self.emb_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> Conv1d butuh [B, C, T]
        x = x.transpose(1, 2)
        tokens = self.patch_embed(x).transpose(1, 2)  # [B, N_patches, d_model]

        if self.pool_mode == "cls":
            cls = self.cls_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)

        tokens = self.emb_drop(tokens + self.pos_embed)
        encoded = self.encoder(tokens)
        feat = encoded[:, 0] if self.pool_mode == "cls" else encoded.mean(dim=1)
        return self.head(self.norm(feat))
