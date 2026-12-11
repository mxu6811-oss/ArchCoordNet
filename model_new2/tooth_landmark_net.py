from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn

from config import config
from model_new2.jitblock import JiTBlock
from model_new2.loss import fixedLandmarkLoss, matchLandmarkLoss
from model_new2.transformer import Transformer

try:
    from timm.models.vision_transformer import Block
except ImportError:  # Lightweight fallback keeps CPU smoke tests self-contained.
    from model_new2.layers import Block


def dice_loss(score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Dice loss used for auxiliary point-score supervision."""
    target = target.float()
    smooth = 1e-5
    intersection = torch.sum(score * target)
    denominator = torch.sum(target * target) + torch.sum(score * score)
    return 1.0 - (2.0 * intersection + smooth) / (denominator + smooth)


class fixedLandmarkPredictor(nn.Module):
    def __init__(self, input_channels: int, key_nums: int = 5):
        super().__init__()
        self.heads = nn.Sequential(
            nn.Linear(input_channels, input_channels // 2),
            nn.LeakyReLU(),
            nn.Linear(input_channels // 2, key_nums * 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(x)


class matchLandmarkPredictor(nn.Module):
    def __init__(self, input_channels: int, candidate_slots: int = 5):
        super().__init__()
        self.candidate_slots = candidate_slots
        self.heads = nn.Sequential(
            nn.Linear(input_channels, input_channels // 2),
            nn.LeakyReLU(),
            nn.Linear(input_channels // 2, candidate_slots * 7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(x)


class HeatmapPredictor(nn.Module):
    def __init__(self, input_channels: int, num_points: int = 512):
        super().__init__()
        self.heatmap_head = nn.Sequential(
            nn.Linear(input_channels, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_points),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heatmap_head(x)


class ToothLandmark(nn.Module):
    """Full-arch 3D tooth landmark detector.

    The fixed tooth-slot sequence aligns inputs, masks, and outputs. Inter-tooth
    context is encoded from tooth-centroid tokens. No separate tooth-order
    embedding is added to the fusion condition.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        candidate_slots: int = 5,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        del num_heads  # The released architecture derives heads from embed_dim.

        self.candidate_slots = candidate_slots
        self.linear1 = nn.Linear(3, embed_dim)
        self.linear2 = nn.Linear(3, embed_dim)

        self.Tsencoders = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=embed_dim // 64,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.Tcencoders = nn.ModuleList(
            [
                Transformer(
                    dim=embed_dim,
                    num_heads=embed_dim // 64,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.trans_ = nn.ModuleList(
            [
                JiTBlock(
                    hidden_size=embed_dim,
                    num_heads=embed_dim // 64,
                    mlp_ratio=mlp_ratio,
                    attn_drop=0.0,
                    proj_drop=0.0,
                )
                for _ in range(depth)
            ]
        )

        self.linearMap = nn.Linear(embed_dim * 2, embed_dim * 4)
        self.linearMap1 = nn.Linear(embed_dim * 4, embed_dim * 4)
        self.norm = nn.LayerNorm(embed_dim * 4)
        self.linearh = nn.Linear(1, embed_dim)
        self.heat_out = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embed_dim, 1),
        )

        self.fixedlandmarks1 = fixedLandmarkPredictor(
            input_channels=embed_dim * 4,
            key_nums=config.fxid_tnums,
        )
        self.matchLandmarks = matchLandmarkPredictor(
            input_channels=embed_dim * 4,
            candidate_slots=candidate_slots,
        )
        self.heatmap_head = HeatmapPredictor(
            input_channels=embed_dim * 4,
            num_points=config.sam_points,
        )

        self.match_loss = matchLandmarkLoss()
        self.fixed_loss = fixedLandmarkLoss()

    def forward(
        self, p_points: torch.Tensor, trans_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        trans_mask = trans_mask > 0
        batch_size, tooth_count, point_count, _ = p_points.shape

        centroids = torch.mean(p_points, dim=-2)
        centered_points = p_points - centroids.unsqueeze(dim=-2)
        points = self.linear1(centered_points)
        centroid_tokens = self.linear2(centroids)

        channels = points.shape[-1]
        points = points.reshape(batch_size * tooth_count, point_count, channels)
        for block in self.Tsencoders:
            points = block(points)

        for block in self.Tcencoders:
            centroid_tokens = block(centroid_tokens, trans_mask)

        condition = centroid_tokens.reshape(
            batch_size * tooth_count, channels
        ).unsqueeze(1)
        fused = points
        for block in self.trans_:
            fused = block(fused, condition)

        point_scores = self.heat_out(fused)
        fused_with_scores = torch.cat([self.linearh(point_scores), fused], dim=-1)
        tooth_features = self.linearMap(fused_with_scores)
        tooth_features = torch.max(tooth_features, dim=1, keepdim=True)[0]
        tooth_features = self.linearMap1(tooth_features).squeeze(1)

        fixed_landmarks = self.fixedlandmarks1(tooth_features)
        matched_landmarks = self.matchLandmarks(tooth_features)
        heatmap = self.heatmap_head(tooth_features)

        return (
            fixed_landmarks.reshape(batch_size * tooth_count, -1),
            matched_landmarks.reshape(batch_size * tooth_count, -1),
            heatmap.reshape(batch_size * tooth_count, config.sam_points),
        )
