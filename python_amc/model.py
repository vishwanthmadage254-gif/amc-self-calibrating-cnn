"""Lightweight, FPGA/MATLAB-compatible 1D CNN for Automatic Modulation Classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SamePadConv1d(nn.Module):
    """
    Conv1d with explicit asymmetric padding (3 left, 4 right for k=8) so that
    PyTorch, MATLAB convolution2dLayer([1 8], Padding='same'), ONNX, and PYNQ
    produce bit-aligned feature maps.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 8):
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


class AMCCNN(nn.Module):
    """Compact ~22k-param CNN (~86 KB FP32 / ~21.5 KB INT8) for PYNQ FPGA & MATLAB."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv1 = SamePadConv1d(2, 16, kernel_size=8)
        self.bn1 = nn.BatchNorm1d(16)

        self.conv2 = SamePadConv1d(16, 24, kernel_size=8)
        self.bn2 = nn.BatchNorm1d(24)

        self.conv3 = SamePadConv1d(24, 32, kernel_size=8)
        self.bn3 = nn.BatchNorm1d(32)

        self.conv4 = SamePadConv1d(32, 48, kernel_size=8)
        self.bn4 = nn.BatchNorm1d(48)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, 1024]
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x).squeeze(-1)
        x = self.drop(x)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
