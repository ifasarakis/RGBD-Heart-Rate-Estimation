import torch
import torch.nn as nn

# =========================
# FRAME CNN
# =========================
class FrameCNN(nn.Module):
    def __init__(self, in_ch, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, feat, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4))
        )
        self.out_dim = feat*4*4

    def forward(self, x):
        return self.net(x)


# =========================
# TEMPORAL ENCODER
# =========================
class TemporalEncoder(nn.Module):
    def __init__(self, in_ch, d_model=128):
        super().__init__()
        self.cnn = FrameCNN(in_ch)
        self.fc = nn.Linear(self.cnn.out_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            batch_first=True
        )
        self.tr = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x):
        B,C,T,H,W = x.shape

        x = x.permute(0,2,1,3,4).contiguous()  # B,T,C,H,W
        x = x.view(B*T, C, H, W)

        f = self.cnn(x).view(B*T, -1)
        f = self.fc(f).view(B, T, -1)

        return self.tr(f)  # (B,T,D)


# =========================
# ATTENTION FUSION
# =========================
class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, rgb_feat, depth_feat):
        # rgb = query, depth = key/value
        Q = self.query(rgb_feat)
        K = self.key(depth_feat)
        V = self.value(depth_feat)

        attn = self.softmax(Q @ K.transpose(-2,-1) / (Q.shape[-1]**0.5))
        fused = attn @ V

        return fused.mean(dim=1)  # temporal pooling


# =========================
# FINAL MODEL
# =========================
class FusionHRModelV3(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()

        self.rgb_enc = TemporalEncoder(3, d_model)
        self.depth_enc = TemporalEncoder(1, d_model)

        self.fusion = CrossAttentionFusion(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, rgb, depth):
        rgb_feat = self.rgb_enc(rgb)      # (B,T,D)
        depth_feat = self.depth_enc(depth)

        fused = self.fusion(rgb_feat, depth_feat)

        return self.head(fused).squeeze(1)