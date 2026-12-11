import torch
import torch.nn as nn


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, drop2d=0.0):
        super().__init__()

        self.conv1 = ConvBNAct(in_channels, out_channels, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(drop2d) if drop2d > 0 else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.act(x + identity)
        x = self.drop(x)
        return x


class FruitVegCNN(nn.Module):
    """
    Strong custom CNN (trained from scratch).
    Uses residual convolution blocks + batch normalization +
    global average pooling so it is much more robust than a
    small 64x64 CNN with one large fully-connected layer.
    """

    def __init__(self, num_classes, dropout=0.35):
        super().__init__()

        self.stem = nn.Sequential(
            ConvBNAct(3, 32, 3, 2),
            ConvBNAct(32, 32, 3, 1),
        )

        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64, stride=2, drop2d=0.02),
            ResidualBlock(64, 64, stride=1, drop2d=0.02),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, drop2d=0.04),
            ResidualBlock(128, 128, stride=1, drop2d=0.04),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2, drop2d=0.06),
            ResidualBlock(256, 256, stride=1, drop2d=0.06),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(256, 384, stride=2, drop2d=0.08),
            ResidualBlock(384, 384, stride=1, drop2d=0.08),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(384, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.classifier(x)
