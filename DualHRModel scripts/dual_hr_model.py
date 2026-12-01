#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dual-output HR model:
- rgb_head predicts HR from RGB only
- depth_head predicts HR from Depth only

Input shapes:
  rgb   : (B, 3, T, H, W)
  depth : (B, 1, T, H, W) or None

Outputs:
  hr_rgb   : (B,)
  hr_depth : (B,) or None
"""

import torch
import torch.nn as nn


class FrameCNN(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, feat_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.out_dim = feat_ch * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalEncoderAttnPool(nn.Module):
    """
    Per-frame CNN + Transformer + attention pooling over time.
    Input : (B, C, T, H, W)
    Output: (B, d_model)
    """
    def __init__(
        self,
        in_ch: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cnn = FrameCNN(in_ch=in_ch, feat_ch=128)
        self.fc = nn.Linear(self.cnn.out_dim, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.attn_score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()     # (B,T,C,H,W)
        x = x.view(b * t, c, h, w)                    # (B*T,C,H,W)

        f = self.cnn(x).view(b * t, -1)
        f = self.fc(f).view(b, t, -1)                 # (B,T,D)

        f = self.tr(f)
        f = self.norm(f)

        scores = self.attn_score(f).squeeze(-1)       # (B,T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (f * weights).sum(dim=1)             # (B,D)
        return pooled


class RegressorHead(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(1)


class DualHRModel(nn.Module):
    """
    Two independent HR outputs:
      - hr_rgb   from RGB encoder/head
      - hr_depth from Depth encoder/head
    """
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.rgb_enc = TemporalEncoderAttnPool(in_ch=3, d_model=d_model)
        self.dep_enc = TemporalEncoderAttnPool(in_ch=1, d_model=d_model)

        self.rgb_head = RegressorHead(d_model=d_model)
        self.depth_head = RegressorHead(d_model=d_model)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor | None = None):
        rgb_emb = self.rgb_enc(rgb)
        hr_rgb = self.rgb_head(rgb_emb)

        hr_depth = None
        if depth is not None:
            dep_emb = self.dep_enc(depth)
            hr_depth = self.depth_head(dep_emb)

        return hr_rgb, hr_depth
