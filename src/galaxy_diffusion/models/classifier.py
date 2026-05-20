import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv → BN → Pool with residual shortcut (1×1 Conv → Pool)."""

    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.MaxPool2d(2, 2),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.MaxPool2d(2, 2),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class GalaxyCNN(nn.Module):
    """
    5-stage CNN for Galaxy10 DECaLS classification.
    Input: (B, 3, 256, 256) in [-1, 1].
    """

    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   32,  kernel_size=7, padding=3),  # → (B, 32,  128, 128)
            ConvBlock(32,  64,  kernel_size=3, padding=1),  # → (B, 64,   64,  64)
            ConvBlock(64,  128, kernel_size=3, padding=1),  # → (B, 128,  32,  32)
            ConvBlock(128, 256, kernel_size=3, padding=1),  # → (B, 256,  16,  16)
            ConvBlock(256, 512, kernel_size=3, padding=1),  # → (B, 512,   8,   8)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
