#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rgb_quality_model.py

RGB-only HR model used for:
1) RGB-only pretraining on rgb_only_windows dataset
2) Online RGB quality scoring inside the recorder

Expected input:
    x: (B, 3, T, H, W)
Default:
    T=90, H=W=96
Output:
    normalized HR scalar: (B,)
"""

import torch
import torch.nn as nn


class FrameCNN(nn.Module):
    def __init__(self, in_ch=3, feat_ch=128):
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

    def forward(self, x):
        return self.net(x)


class RGBQualityHRModel(nn.Module):
    """
    RGB-only 2D CNN + Transformer HR regressor.

    Input:
        rgb: (B, 3, T, H, W)

    Output:
        normalized HR: (B,)
    """
    def __init__(self, d_model=128, nhead=4, num_layers=2, dim_feedforward=256):
        super().__init__()

        self.cnn = FrameCNN(in_ch=3, feat_ch=128)
        self.fc = nn.Linear(self.cnn.out_dim, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.attn_score = nn.Linear(d_model, 1)

        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, rgb):
        B, C, T, H, W = rgb.shape

        x = rgb.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(B * T, C, H, W)

        f = self.cnn(x).view(B * T, -1)
        f = self.fc(f).view(B, T, -1)

        f = self.transformer(f)
        f = self.norm(f)

        scores = self.attn_score(f).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (f * weights).sum(dim=1)

        return self.head(pooled).squeeze(1)
