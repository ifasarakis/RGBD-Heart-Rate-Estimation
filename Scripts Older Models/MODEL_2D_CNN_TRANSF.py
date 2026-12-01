import torch
import torch.nn as nn


class HeartRateModel(nn.Module):
    """
    2D CNN + Transformer for heart-rate estimation.

    Expected input shape:
        x: (B, T, H, W, C)
           B = batch size
           T = temporal frames (e.g., 32)
           H, W = spatial resolution
           C = channels (4: RGB + Depth)

    Steps:
        1. reshape → (B*T, C, H, W)
        2. 2D CNN extracts spatial features per frame
        3. frame embeddings → (B, T, d_model)
        4. Transformer Encoder over time
        5. temporal pooling → regression → HR
    """

    def __init__(
        self,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256
    ):
        super().__init__()

        # -------------------------------------------------------
        # 2D CNN backbone
        # -------------------------------------------------------
        self.cnn2d = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 → 32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 → 16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))   # always → 4x4
        )

        cnn_feat_dim = 128 * 4 * 4  # flattened per-frame features

        # Project to transformer embedding
        self.frame_fc = nn.Linear(cnn_feat_dim, d_model)

        # -------------------------------------------------------
        # Transformer Encoder
        # -------------------------------------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Regression to HR
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, x):
        """
        x: (B, T, H, W, C)
        Output: (B, 1)
        """
        B, T, H, W, C = x.shape

        # Move channels before CNN → (B*T, C, H, W)
        x = x.view(B * T, H, W, C).permute(0, 3, 1, 2).contiguous()

        # CNN
        f = self.cnn2d(x)               # (B*T, 128, 4, 4)
        f = f.reshape(B * T, -1)        # (B*T, 2048)

        # Project features
        f = self.frame_fc(f)            # (B*T, d_model)

        # Reshape back into sequence
        seq = f.view(B, T, -1)          # (B, T, d_model)

        # Transformer encoder
        trans_out = self.transformer(seq)  # (B, T, d_model)

        # Temporal pooling
        pooled = trans_out.mean(dim=1)     # (B, d_model)

        # HR regression
        hr = self.regressor(pooled)        # (B, 1)
        
        return hr
