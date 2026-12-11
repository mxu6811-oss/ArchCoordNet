from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from model_new2.regression_loss import WingLoss, focal_loss


COORDINATE_LOSSES = ("wing", "smooth-l1")
CLASSIFICATION_LOSSES = ("focal", "bce")


def coordinate_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    kind: str,
    wing: WingLoss,
) -> torch.Tensor:
    if kind == "wing":
        return wing(prediction, target)
    if kind == "smooth-l1":
        return F.smooth_l1_loss(prediction, target)
    raise ValueError(f"Unsupported coordinate loss: {kind}")


def classification_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    kind: str,
) -> torch.Tensor:
    if kind == "focal":
        return focal_loss(logits.sigmoid(), target)
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits, target)
    raise ValueError(f"Unsupported classification loss: {kind}")


class matchLandmarkLoss(nn.Module):
    """Hungarian-matched cusp loss supporting any candidate-slot count."""

    def __init__(
        self,
        scale: float = 50.0,
        coordinate_kind: str = "wing",
        classification_kind: str = "focal",
    ):
        super().__init__()
        if coordinate_kind not in COORDINATE_LOSSES:
            raise ValueError(f"Unsupported coordinate loss: {coordinate_kind}")
        if classification_kind not in CLASSIFICATION_LOSSES:
            raise ValueError(f"Unsupported classification loss: {classification_kind}")
        self.scale = scale
        self.coordinate_kind = coordinate_kind
        self.classification_kind = classification_kind
        self.wing_loss = WingLoss()

    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = output.reshape(output.shape[0], -1, 7).float()
        target = target.reshape(target.shape[0], -1, 3).float()
        mask = mask.reshape(mask.shape[0], -1).bool()

        valid_indices = torch.nonzero(mask.any(dim=1), as_tuple=False).reshape(-1)
        if valid_indices.numel() == 0:
            zero = output.sum() * 0.0
            return zero, zero

        total_coord = output.new_zeros(())
        total_cls = output.new_zeros(())

        for index in valid_indices.tolist():
            predicted = output[index]
            pred_coords = predicted[:, :3]
            exists_logits = predicted[:, 6]
            gt_points = target[index][mask[index]]

            with torch.no_grad():
                distance_cost = torch.cdist(
                    pred_coords / self.scale,
                    gt_points / self.scale,
                    p=2,
                )
                class_cost = -exists_logits.unsqueeze(1).expand_as(distance_cost)
                cost = distance_cost + 0.5 * class_cost
                pred_idx, gt_idx = linear_sum_assignment(cost.detach().cpu().numpy())
                pred_idx = torch.as_tensor(pred_idx, device=output.device)
                gt_idx = torch.as_tensor(gt_idx, device=output.device)

            cls_target = torch.zeros_like(exists_logits)
            cls_target[pred_idx] = 1.0
            total_cls = total_cls + classification_loss(
                exists_logits, cls_target, self.classification_kind
            )
            total_coord = total_coord + coordinate_loss(
                pred_coords[pred_idx],
                gt_points[gt_idx],
                self.coordinate_kind,
                self.wing_loss,
            )

        count = valid_indices.numel()
        return total_coord / count, total_cls / count


class fixedLandmarkLoss(nn.Module):
    """Wing coordinate loss and focal existence loss for five fixed landmarks."""

    def __init__(
        self,
        coordinate_kind: str = "wing",
        classification_kind: str = "focal",
    ):
        super().__init__()
        if coordinate_kind not in COORDINATE_LOSSES:
            raise ValueError(f"Unsupported coordinate loss: {coordinate_kind}")
        if classification_kind not in CLASSIFICATION_LOSSES:
            raise ValueError(f"Unsupported classification loss: {classification_kind}")
        self.coordinate_kind = coordinate_kind
        self.classification_kind = classification_kind
        self.wing_loss = WingLoss()

    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = output.reshape(output.shape[0], 5, 4)
        target = target.reshape(target.shape[0], 5, 3).float()
        mask = mask.reshape(mask.shape[0], 5).bool()

        valid_teeth = mask.any(dim=1)
        if not torch.any(valid_teeth):
            zero = output.sum() * 0.0
            return zero, zero

        output = output[valid_teeth]
        target = target[valid_teeth]
        mask = mask[valid_teeth]

        coordinates = output[..., :3]
        logits = output[..., 3]
        coord_value = coordinate_loss(
            coordinates[mask], target[mask], self.coordinate_kind, self.wing_loss
        )
        cls_value = classification_loss(
            logits, mask.float(), self.classification_kind
        )
        return coord_value, cls_value
