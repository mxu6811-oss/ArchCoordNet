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


class combinedLandmarkPredictor(nn.Module):
    def __init__(self, input_channels: int, candidate_slots: int):
        super().__init__()
        output_channels = config.fxid_tnums * 4 + candidate_slots * 7
        self.heads = nn.Sequential(
            nn.Linear(input_channels, input_channels // 2),
            nn.LeakyReLU(),
            nn.Linear(input_channels // 2, output_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(x)


class singleLandmarkPredictor(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.heads = nn.Sequential(
            nn.Linear(input_channels, input_channels // 2),
            nn.LeakyReLU(),
            nn.Linear(input_channels // 2, output_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(x)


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
        fixed_coordinate_loss: str = "wing",
        fixed_classification_loss: str = "focal",
        matched_coordinate_loss: str = "wing",
        matched_classification_loss: str = "focal",
        local_encoder: bool = True,
        global_encoder: bool = True,
        head_design: str = "fixed-matched",
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        del num_heads  # The released architecture derives heads from embed_dim.

        self.candidate_slots = candidate_slots
        self.local_encoder = local_encoder
        self.global_encoder = global_encoder
        self.head_design = head_design
        if not local_encoder and not global_encoder:
            raise ValueError("At least one encoder must be enabled")
        if head_design not in {
            "shared",
            "per-tooth",
            "per-landmark",
            "fixed-matched",
        }:
            raise ValueError(f"Unsupported head design: {head_design}")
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

        head_channels = embed_dim * 4
        if head_design == "fixed-matched":
            self.fixedlandmarks1 = fixedLandmarkPredictor(
                input_channels=head_channels,
                key_nums=config.fxid_tnums,
            )
            self.matchLandmarks = matchLandmarkPredictor(
                input_channels=head_channels,
                candidate_slots=candidate_slots,
            )
        elif head_design == "shared":
            self.shared_head = combinedLandmarkPredictor(
                input_channels=head_channels,
                candidate_slots=candidate_slots,
            )
        elif head_design == "per-tooth":
            self.tooth_heads = nn.ModuleList(
                [
                    combinedLandmarkPredictor(head_channels, candidate_slots)
                    for _ in range(config.tooth_nums)
                ]
            )
        else:
            self.fixed_landmark_heads = nn.ModuleList(
                [singleLandmarkPredictor(head_channels, 4) for _ in range(config.fxid_tnums)]
            )
            self.matched_landmark_heads = nn.ModuleList(
                [singleLandmarkPredictor(head_channels, 7) for _ in range(candidate_slots)]
            )
        self.match_loss = matchLandmarkLoss(
            coordinate_kind=matched_coordinate_loss,
            classification_kind=matched_classification_loss,
        )
        self.fixed_loss = fixedLandmarkLoss(
            coordinate_kind=fixed_coordinate_loss,
            classification_kind=fixed_classification_loss,
        )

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
        if self.local_encoder:
            for block in self.Tsencoders:
                points = block(points)

        if self.global_encoder:
            for block in self.Tcencoders:
                centroid_tokens = block(centroid_tokens, trans_mask)

        condition = centroid_tokens.reshape(
            batch_size * tooth_count, channels
        ).unsqueeze(1)
        fused = points
        for block in self.trans_:
            fused = block(fused, condition)

        point_scores = self.heat_out(fused)
        point_probabilities = point_scores.sigmoid().squeeze(-1)
        fused_with_scores = torch.cat([self.linearh(point_scores), fused], dim=-1)
        tooth_features = self.linearMap(fused_with_scores)
        tooth_features = torch.max(tooth_features, dim=1, keepdim=True)[0]
        tooth_features = self.linearMap1(tooth_features).squeeze(1)

        fixed_channels = config.fxid_tnums * 4
        if self.head_design == "fixed-matched":
            fixed_landmarks = self.fixedlandmarks1(tooth_features)
            matched_landmarks = self.matchLandmarks(tooth_features)
        elif self.head_design == "shared":
            combined = self.shared_head(tooth_features)
            fixed_landmarks = combined[:, :fixed_channels]
            matched_landmarks = combined[:, fixed_channels:]
        elif self.head_design == "per-tooth":
            features_by_tooth = tooth_features.reshape(
                batch_size, tooth_count, -1
            )
            combined = torch.stack(
                [
                    head(features_by_tooth[:, tooth_index])
                    for tooth_index, head in enumerate(self.tooth_heads)
                ],
                dim=1,
            ).reshape(batch_size * tooth_count, -1)
            fixed_landmarks = combined[:, :fixed_channels]
            matched_landmarks = combined[:, fixed_channels:]
        else:
            fixed_landmarks = torch.cat(
                [head(tooth_features) for head in self.fixed_landmark_heads], dim=-1
            )
            matched_landmarks = torch.cat(
                [head(tooth_features) for head in self.matched_landmark_heads], dim=-1
            )
        return (
            fixed_landmarks.reshape(batch_size * tooth_count, -1),
            matched_landmarks.reshape(batch_size * tooth_count, -1),
            point_probabilities.reshape(
                batch_size * tooth_count, config.sam_points
            ),
        )
