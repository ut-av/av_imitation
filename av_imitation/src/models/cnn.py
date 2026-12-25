import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self, input_channels, output_steps, dropout=0.1, spatial_pool=(2, 4)):
        """
        Convolutional imitation learning policy.

        spatial_pool:
            (1, 1) -> legacy global average pooling (compatible with older checkpoints).
            (H, W) with H*W > 1 -> lightweight 1x1 bottleneck (256 -> 64) followed by
            bilinear spatial pooling to (H, W), preserving left-vs-right lane/sidewalk
            position information critical for steering.
        """
        super(CNN, self).__init__()
        self.output_steps = output_steps
        self.spatial_pool = tuple(int(v) for v in spatial_pool)

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        if self.spatial_pool == (1, 1):
            self.spatial_proj = None
            head_in_dim = 256
        else:
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(256, 64, kernel_size=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            head_in_dim = 64 * self.spatial_pool[0] * self.spatial_pool[1]

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(head_in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_steps * 2),
        )

    def _pool(self, x):
        if self.spatial_pool == (1, 1):
            return x.mean(dim=[2, 3], keepdim=True)
        x = self.spatial_proj(x)
        return F.interpolate(x, size=self.spatial_pool, mode='bilinear', align_corners=False)

    def forward(self, x):
        # x: (B, T, C, H, W) or (B, Channels, H, W)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B, T * C, H, W)

        x = self.features(x)
        x = self._pool(x)
        x = self.head(x)
        x = x.view(-1, self.output_steps, 2)
        return x


class CNNOnnx(nn.Module):
    """ONNX-compatible version of CNN (numerically identical to CNN)."""

    def __init__(self, input_channels, output_steps, dropout=0.1, spatial_pool=(2, 4)):
        super(CNNOnnx, self).__init__()
        self.output_steps = output_steps
        self.spatial_pool = tuple(int(v) for v in spatial_pool)

        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        if self.spatial_pool == (1, 1):
            self.spatial_proj = None
            head_in_dim = 256
        else:
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(256, 64, kernel_size=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            head_in_dim = 64 * self.spatial_pool[0] * self.spatial_pool[1]

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(head_in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_steps * 2),
        )

    def forward(self, x):
        # x: (B, Channels, H, W)
        x = self.conv_layers(x)
        if self.spatial_pool == (1, 1):
            x = x.mean(dim=[2, 3], keepdim=True)
        else:
            x = self.spatial_proj(x)
            x = F.interpolate(x, size=self.spatial_pool, mode='bilinear', align_corners=False)
        x = self.head(x)
        x = x.view(-1, self.output_steps, 2)
        return x

    @classmethod
    def from_cnn(cls, cnn_model):
        """Create CNNOnnx from a trained CNN model by copying weights."""
        input_channels = cnn_model.features[0].in_channels
        output_steps = cnn_model.output_steps
        dropout = cnn_model.head[3].p
        spatial_pool = getattr(cnn_model, 'spatial_pool', (1, 1))

        onnx_model = cls(input_channels, output_steps, dropout=dropout, spatial_pool=spatial_pool)
        onnx_model.conv_layers.load_state_dict(cnn_model.features.state_dict())
        if onnx_model.spatial_proj is not None and cnn_model.spatial_proj is not None:
            onnx_model.spatial_proj.load_state_dict(cnn_model.spatial_proj.state_dict())
        onnx_model.head.load_state_dict(cnn_model.head.state_dict())
        return onnx_model
