"""1D-CNN 骨干网络（频域信号分类）。

M0 阶段用于验证训练管线可跑通（过拟合测试）。
正式实验（M2+）中，UniCIL-FD 的共享编码器以此为基础扩展三模块。

输入: (batch, 1, FREQ_BINS)  频域幅度谱，单通道
输出: (batch, n_classes)     logits
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Conv1DBlock(nn.Module):
    """Conv1d + BN + ReLU + MaxPool 基础块。"""

    def __init__(self, in_ch, out_ch, kernel=3, pool=2):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class CNN1D(nn.Module):
    """ResNet-18 风格的轻量 1D-CNN。

    参数量约 ~1-2M，适配 CPU 训练。
    """

    def __init__(self, in_channels: int = 1, n_classes: int = 10, hidden: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            Conv1DBlock(in_channels, hidden, kernel=7, pool=2),      # /2
            Conv1DBlock(hidden, hidden * 2, kernel=5, pool=2),       # /4
            Conv1DBlock(hidden * 2, hidden * 4, kernel=3, pool=2),   # /8
            Conv1DBlock(hidden * 4, hidden * 8, kernel=3, pool=2),   # /16
        )
        self.gap = nn.AdaptiveAvgPool1d(1)   # 全局平均池化 -> 固定维度
        self.classifier = nn.Linear(hidden * 8, n_classes)

    def forward(self, x):
        # x: (batch, freq_bins) -> (batch, 1, freq_bins)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feat = self.features(x)
        feat = self.gap(feat).flatten(1)
        return self.classifier(feat)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = CNN1D(n_classes=10)
    x = torch.randn(4, 512)   # (batch, freq_bins)
    logits = model(x)
    print("input:", x.shape, "-> logits:", logits.shape)
    print("n_params:", model.n_params())
