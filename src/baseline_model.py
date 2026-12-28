"""
ERA 222 Deep Learning Final Project — Coursework Baseline Model (E0)
Exact independent reproduction of `Badminton1DCNN` (374,156 trainable parameters).

Input:  (B, 68, 30) float32 — Z-score normalized 2D COCO-17 skeletons (2 players x 17 joints x 2)
Output: (B, 12)     float32 — unnormalized logits for 12 singles badminton stroke classes
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from src.data_pipeline import STROKE_CLASSES
except ImportError:
    from data_pipeline import STROKE_CLASSES


class Badminton1DCNN(nn.Module):
    """Exact coursework baseline 1D-CNN architecture (374,156 trainable parameters)."""

    def __init__(
        self,
        in_channels: int = 68,
        num_classes: int = 12,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(output_size=1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = Badminton1DCNN(in_channels=68, num_classes=len(STROKE_CLASSES), dropout=0.3)
    n_params = count_parameters(model)
    dummy = torch.randn(4, 68, 30)
    out = model(dummy)
    assert out.shape == (4, 12), f"Unexpected output shape: {out.shape}"
    assert n_params == 374_156, f"Expected 374,156 baseline params, got {n_params:,}"
    print(f"Badminton1DCNN OK | Input={tuple(dummy.shape)} -> Output={tuple(out.shape)} | Params={n_params:,}")
