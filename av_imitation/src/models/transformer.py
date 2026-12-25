import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class Transformer(nn.Module):
    def __init__(self, input_channels, output_steps, dropout=0.1, spatial_pool=(2, 4)):
        """
        Temporal Transformer policy with a per-frame CNN backbone.

        spatial_pool:
            (1, 1) -> legacy global average pooling (compatible with older checkpoints).
            (2, 4) -> 1x1 projection (64 -> 8) + bilinear pool to (2, 4) flattened to d_model=64,
                      preserving left-vs-right and near-vs-far spatial layout per frame.
        """
        super(Transformer, self).__init__()
        self.output_steps = output_steps
        self.img_channels = input_channels
        self.spatial_pool = tuple(int(v) for v in spatial_pool)
        self.d_model = 64

        self.backbone = nn.Sequential(
            nn.Conv2d(self.img_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        if self.spatial_pool == (1, 1):
            self.spatial_proj = None
        else:
            pool_area = self.spatial_pool[0] * self.spatial_pool[1]
            proj_c = max(1, self.d_model // pool_area)
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(64, proj_c, kernel_size=1),
                nn.ReLU(),
            )
            self.proj_linear = (
                nn.Identity()
                if proj_c * pool_area == self.d_model
                else nn.Linear(proj_c * pool_area, self.d_model)
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pos_encoder = PositionalEncoding(self.d_model, dropout)

        self.head = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.ReLU(),
            nn.Linear(64, output_steps * 2),
        )

    def _encode_frames(self, x):
        x = self.backbone(x)
        if self.spatial_pool == (1, 1):
            return x.mean(dim=[2, 3])
        x = self.spatial_proj(x)
        x = F.interpolate(x, size=self.spatial_pool, mode='bilinear', align_corners=False)
        x = x.flatten(1)
        return self.proj_linear(x)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        self.num_frames = T

        x = x.reshape(B * T, C, H, W)
        features = self._encode_frames(x)  # (B*T, d_model)
        features = features.view(B, T, self.d_model)
        features = self.pos_encoder(features)
        out = self.transformer_encoder(features)
        last_token = out[:, -1, :]
        pred = self.head(last_token)
        pred = pred.view(B, self.output_steps, 2)
        return pred


class TransformerOnnx(nn.Module):
    """ONNX-compatible version of Transformer (numerically identical to Transformer)."""

    def __init__(self, input_channels, output_steps, dropout=0.1, spatial_pool=(2, 4)):
        super(TransformerOnnx, self).__init__()
        self.output_steps = output_steps
        self.img_channels = input_channels
        self.spatial_pool = tuple(int(v) for v in spatial_pool)
        self.d_model = 64

        self.backbone_conv = nn.Sequential(
            nn.Conv2d(self.img_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        if self.spatial_pool == (1, 1):
            self.spatial_proj = None
        else:
            pool_area = self.spatial_pool[0] * self.spatial_pool[1]
            proj_c = max(1, self.d_model // pool_area)
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(64, proj_c, kernel_size=1),
                nn.ReLU(),
            )
            self.proj_linear = (
                nn.Identity()
                if proj_c * pool_area == self.d_model
                else nn.Linear(proj_c * pool_area, self.d_model)
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pos_encoder = PositionalEncoding(self.d_model, dropout)

        self.head = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.ReLU(),
            nn.Linear(64, output_steps * 2),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        x = self.backbone_conv(x)
        if self.spatial_pool == (1, 1):
            features = x.mean(dim=[2, 3])
        else:
            x = self.spatial_proj(x)
            x = F.interpolate(x, size=self.spatial_pool, mode='bilinear', align_corners=False)
            features = self.proj_linear(x.flatten(1))

        features = features.view(B, T, self.d_model)
        features = self.pos_encoder(features)
        out = self.transformer_encoder(features)
        last_token = out[:, -1, :]
        pred = self.head(last_token)
        pred = pred.view(B, self.output_steps, 2)
        return pred

    @classmethod
    def from_transformer(cls, transformer_model):
        """Create TransformerOnnx from a trained Transformer model by copying weights."""
        input_channels = transformer_model.img_channels
        output_steps = transformer_model.output_steps
        dropout = transformer_model.pos_encoder.dropout.p
        spatial_pool = getattr(transformer_model, 'spatial_pool', (1, 1))

        onnx_model = cls(input_channels, output_steps, dropout=dropout, spatial_pool=spatial_pool)
        onnx_model.backbone_conv.load_state_dict(transformer_model.backbone.state_dict())
        if onnx_model.spatial_proj is not None and transformer_model.spatial_proj is not None:
            onnx_model.spatial_proj.load_state_dict(transformer_model.spatial_proj.state_dict())
            if isinstance(onnx_model.proj_linear, nn.Linear):
                onnx_model.proj_linear.load_state_dict(transformer_model.proj_linear.state_dict())
        onnx_model.transformer_encoder.load_state_dict(transformer_model.transformer_encoder.state_dict())
        onnx_model.pos_encoder.load_state_dict(transformer_model.pos_encoder.state_dict())
        onnx_model.head.load_state_dict(transformer_model.head.state_dict())
        return onnx_model
