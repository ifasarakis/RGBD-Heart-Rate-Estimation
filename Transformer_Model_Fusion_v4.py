#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Transformer_Model_Fusion_v4.py

Fusion v4 for HR prediction with:
  1) RGB encoder:    2D CNN + Transformer + attention pooling
  2) Depth encoder:  2D CNN + Transformer + attention pooling
  3) Depth dropout:  randomly disables depth during training
  4) depth_available flag: lets the model know whether depth is valid/available
  5) RGB quality gate: controls how strongly RGB vs Depth contributes

Expected inputs:
  rgb              : (B, 3, T_rgb, H, W)
  depth            : (B, 1, T_depth, H, W) or None
  depth_available  : (B, 1) or (B,) where 1 = depth exists, 0 = no depth
  rgb_quality      : (B, 1) or (B,) in [0,1], where 1 = good RGB, 0 = bad RGB

Output:
  normalized HR: (B,)

Notes:
  - This model predicts normalized HR. Convert back to BPM outside:
        HR_bpm = pred_norm * hr_scale + hr_mean
  - For your current results, RGB is dominant in clean data, so the quality gate is biased
    to trust RGB when rgb_quality is high and allow depth to contribute when RGB quality drops.

Usage:
        from Transformer_Model_Fusion_v4 import FusionHRModelV4

        model = FusionHRModelV4(depth_dropout_p=0.5)

        pred = model(
            rgb,              # (B,3,T,H,W)
            depth,            # (B,1,T,H,W) or None
            depth_available,  # (B,1)
            rgb_quality       # (B,1), 0 bad - 1 good
        )
"""

import torch
import torch.nn as nn


# ============================================================
# Basic per-frame CNN
# ============================================================
class FrameCNN(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, feat_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.out_dim = feat_ch * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# Temporal encoder: CNN per frame + Transformer + attention pool
# ============================================================
class TemporalEncoderAttnPool(nn.Module):
    """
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
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.attn_score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape

        # (B,C,T,H,W) -> (B,T,C,H,W) -> (B*T,C,H,W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(b * t, c, h, w)

        f = self.cnn(x).view(b * t, -1)
        f = self.fc(f).view(b, t, -1)

        f = self.transformer(f)
        f = self.norm(f)

        # temporal attention pooling
        scores = self.attn_score(f).squeeze(-1)        # (B,T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (f * weights).sum(dim=1)              # (B,D)
        return pooled


# ============================================================
# Cross-attention fusion: RGB queries Depth
# ============================================================
class CrossAttentionFusion(nn.Module):
    """
    Uses RGB as Query and Depth as Key/Value.
    Inputs are embeddings, not full temporal sequences:
      rgb_emb   : (B,D)
      depth_emb : (B,D)
    Output:
      fused depth-conditioned feature: (B,D)
    """
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, rgb_emb: torch.Tensor, depth_emb: torch.Tensor) -> torch.Tensor:
        # Add sequence dim of length 1: (B,1,D)
        q = self.q(rgb_emb).unsqueeze(1)
        k = self.k(depth_emb).unsqueeze(1)
        v = self.v(depth_emb).unsqueeze(1)

        attn = torch.softmax(q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5), dim=-1)
        fused = (attn @ v).squeeze(1)
        return self.out(fused)


# ============================================================
# Fusion v4
# ============================================================
class FusionHRModelV4(nn.Module):
    """
    Transformer Fusion v4.

    Main idea:
      - RGB remains the primary signal.
      - Depth is used only when available and not dropped out.
      - RGB quality controls the fusion gate.

    Gate logic:
      rgb_gate   high when rgb_quality is high
      depth_gate high when rgb_quality is low AND depth is available
    """
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.1,
        depth_dropout_p: float = 0.5,
    ):
        super().__init__()
        self.depth_dropout_p = float(depth_dropout_p)

        self.rgb_enc = TemporalEncoderAttnPool(
            in_ch=3,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_ff=dim_ff,
            dropout=dropout,
        )
        self.depth_enc = TemporalEncoderAttnPool(
            in_ch=1,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_ff=dim_ff,
            dropout=dropout,
        )

        self.cross_fusion = CrossAttentionFusion(d_model=d_model)

        # Learnable gate correction using rgb_quality + depth_available.
        # This allows the model to refine the manual gate instead of relying only on hard rules.
        self.gate_net = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
            nn.Sigmoid(),
        )

        # Final regressor receives:
        # rgb_emb, gated_depth_emb, cross_attended_depth, rgb_quality, depth_available
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _as_column(x: torch.Tensor, batch_size: int, device) -> torch.Tensor:
        if x is None:
            return torch.ones(batch_size, 1, device=device)
        x = x.to(device).float()
        if x.ndim == 1:
            x = x.view(-1, 1)
        return x.clamp(0.0, 1.0)

    def _apply_depth_dropout(self, depth_available: torch.Tensor) -> torch.Tensor:
        if not self.training or self.depth_dropout_p <= 0.0:
            return depth_available
        keep = (torch.rand_like(depth_available) > self.depth_dropout_p).float()
        return depth_available * keep

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor | None = None,
        depth_available: torch.Tensor | None = None,
        rgb_quality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        rgb:             (B,3,T,H,W)
        depth:           (B,1,T,H,W) or None
        depth_available: (B,1) or (B,)
        rgb_quality:     (B,1) or (B,), 1=good RGB, 0=bad RGB
        """
        b = rgb.shape[0]
        device = rgb.device

        rgb_quality = self._as_column(rgb_quality, b, device)

        if depth is None:
            depth_available = torch.zeros(b, 1, device=device)
        else:
            depth_available = self._as_column(depth_available, b, device)

        # Depth dropout is applied only during training.
        depth_available = self._apply_depth_dropout(depth_available)

        rgb_emb = self.rgb_enc(rgb)

        if depth is None or torch.sum(depth_available).item() == 0:
            depth_emb = torch.zeros_like(rgb_emb)
        else:
            depth_emb = self.depth_enc(depth)
            depth_emb = depth_emb * depth_available

        # Manual quality gate:
        # good RGB => trust RGB
        # bad RGB + depth available => allow depth contribution
        manual_rgb_gate = rgb_quality
        manual_depth_gate = (1.0 - rgb_quality) * depth_available

        # Learnable gate correction
        gate_in = torch.cat([rgb_quality, depth_available], dim=1)
        learned_gates = self.gate_net(gate_in)
        learned_rgb_gate = learned_gates[:, 0:1]
        learned_depth_gate = learned_gates[:, 1:2] * depth_available

        # Combine manual + learned gates.
        rgb_gate = torch.clamp(0.7 * manual_rgb_gate + 0.3 * learned_rgb_gate, 0.0, 1.0)
        depth_gate = torch.clamp(0.7 * manual_depth_gate + 0.3 * learned_depth_gate, 0.0, 1.0)

        gated_rgb = rgb_emb * rgb_gate
        gated_depth = depth_emb * depth_gate

        cross_depth = self.cross_fusion(gated_rgb, gated_depth)
        cross_depth = cross_depth * depth_gate

        fused = torch.cat(
            [gated_rgb, gated_depth, cross_depth, rgb_quality, depth_available],
            dim=1,
        )
        return self.head(fused).squeeze(1)
