"""
Upgraded 5-Block FPGA/MATLAB-Friendly 1D CNN for 8-Class Multi-Fading AMC (v2)
~96k parameters (~376 KB FP32 -> ~94 KB INT8): fits PYNQ BRAM & maps 1:1 to MATLAB.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SamePadConv1d(nn.Module):
    """Explicit asymmetric same padding matching MATLAB convolution2dLayer([1 K], Padding='same')."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 8):
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad_left, self.pad_right)))


class AMCCNNv2(nn.Module):
    """5-block deep 1D CNN for 8-class multi-fading AMC (FPGA & MATLAB native)."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.conv1 = SamePadConv1d(2, 32, kernel_size=8)
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = SamePadConv1d(32, 48, kernel_size=8)
        self.bn2 = nn.BatchNorm1d(48)

        self.conv3 = SamePadConv1d(48, 64, kernel_size=8)
        self.bn3 = nn.BatchNorm1d(64)

        self.conv4 = SamePadConv1d(64, 64, kernel_size=8)
        self.bn4 = nn.BatchNorm1d(64)

        self.conv5 = SamePadConv1d(64, 96, kernel_size=8)
        self.bn5 = nn.BatchNorm1d(96)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.pool(F.relu(self.bn5(self.conv5(x))))
        x = self.gap(x).squeeze(-1)
        x = self.drop(x)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
