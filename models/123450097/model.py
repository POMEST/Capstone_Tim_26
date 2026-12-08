"""Arsitektur RNN (GRU/LSTM) untuk klasifikasi penghalang aliran udara kipas (NIM 123450097).

Masukan baku protokol Tim 26: jendela 1 detik bergrid 400 Hz dengan 7 kanal
(6 sumbu IMU ``ax, ay, az, gx, gy, gz`` + 1 kanal ``arus``), berbentuk ``[N, 400, 7]``.
Keluaran: logit klasifikasi 4 kelas (0%, 25%, 50%, 75% tutupan penghalang), bentuk ``[N, 4]``.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def ke_waktu_pertama(X: np.ndarray, layout: str = "auto") -> np.ndarray:
    """Pastikan susunan array menjadi float32 berdimensi [N, T, C]."""
    arr = np.asarray(X, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Masukan harus berdimensi 3 [N, T, C] atau [N, C, T], diterima {arr.shape}")
    if layout == "ntc":
        return arr
    if layout == "nct":
        return np.transpose(arr, (0, 2, 1)).copy()
    if arr.shape[1] < arr.shape[2]:
        return np.transpose(arr, (0, 2, 1)).copy()
    return arr


def hitung_parameter(model: nn.Module) -> int:
    """Hitung jumlah parameter yang dapat dilatih."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class KipasRNN(nn.Module):
    """Jaringan berulang (GRU/LSTM) atas urutan frame sinyal getaran + arus kipas."""

    def __init__(
        self,
        in_channels: int = 7,
        num_classes: int = 4,
        rnn_type: str = "gru",
        hidden_size: int = 64,
        num_layers: int = 2,
        patch_size: int = 4,
        proj_dim: int = 32,
        bidirectional: bool = True,
        dropout: float = 0.25,
        pool_mode: str = "mean_max",
    ) -> None:
        super().__init__()
        if rnn_type not in ("gru", "lstm"):
            raise ValueError(f"rnn_type harus 'gru' atau 'lstm', diterima {rnn_type!r}")
        if pool_mode not in ("mean_max", "mean", "last"):
            raise ValueError(f"pool_mode harus 'mean_max', 'mean', atau 'last', diterima {pool_mode!r}")
        if patch_size < 1:
            raise ValueError(f"patch_size minimal 1, diterima {patch_size}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.rnn_type = rnn_type
        self.patch_size = patch_size
        self.pool_mode = pool_mode

        if patch_size > 1:
            self.stem: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, proj_dim, kernel_size=patch_size, stride=patch_size),
                nn.GELU(),
            )
            rnn_input_dim = proj_dim
        else:
            self.stem = nn.Identity()
            rnn_input_dim = in_channels

        self.in_norm = nn.LayerNorm(rnn_input_dim)
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=rnn_input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * (2 if bidirectional else 1)
        feat_dim = out_dim * 2 if pool_mode == "mean_max" else out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Masukan KipasRNN harus 3D [N, T, C], diterima {tuple(x.shape)}")
        if self.patch_size > 1:
            h = self.stem(x.transpose(1, 2)).transpose(1, 2)
        else:
            h = x
        h = self.in_norm(h)
        seq_out, _ = self.rnn(h)

        if self.pool_mode == "mean_max":
            feat = torch.cat([seq_out.mean(dim=1), seq_out.amax(dim=1)], dim=1)
        elif self.pool_mode == "mean":
            feat = seq_out.mean(dim=1)
        else:
            feat = seq_out[:, -1, :]
        return self.head(feat)
