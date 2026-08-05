"""
距离分类 Baseline 模型（轻量 CNN）。

结构与实施方案一致：
    [B,13,F,T] -> Conv2D -> Conv2D -> AdaptivePool -> MLP -> 3 classes
参数量 < 1M，可在 RTX4050 上轻松训练。
"""
import torch
import torch.nn as nn


class DistanceClassifier(nn.Module):
    def __init__(self, in_channels=13, num_classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.flatten(1)
        return self.fc(x)


if __name__ == "__main__":
    m = DistanceClassifier()
    n = sum(p.numel() for p in m.parameters())
    out = m(torch.randn(4, 13, 257, 126))
    print("output:", tuple(out.shape), "params:", n)
