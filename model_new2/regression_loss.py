from __future__ import annotations

import math

import torch
import torch.nn as nn


class WingLoss(nn.Module):
    """Euclidean Wing loss retained from the reported training code."""

    def __init__(self, omega: float = 0.01, epsilon: float = 2.0):
        super().__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.constant = omega - omega * math.log1p(omega / epsilon)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        distance = (target - prediction).square().sum(dim=-1).clamp_min(1e-6).sqrt()
        loss = torch.where(
            distance < self.omega,
            self.omega * torch.log1p(distance / self.epsilon),
            distance - self.constant,
        )
        return loss.mean()


def focal_loss(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Historical focal-style existence loss used by both prediction branches."""
    positive = target.eq(1).float()
    negative = target.lt(1).float()
    negative_weight = (1 - target).pow(4)
    probability = probability.clamp(1e-5, 1 - 1e-5)

    positive_count = positive.sum()
    positive_loss = (
        probability.log() * (1 - probability).pow(2) * positive
    ).sum()
    negative_loss = (
        (1 - probability).log()
        * probability.pow(2)
        * negative_weight
        * negative
    ).mean()

    if positive_count == 0:
        return -negative_loss
    return -(positive_loss / positive_count + negative_loss / positive_count)
