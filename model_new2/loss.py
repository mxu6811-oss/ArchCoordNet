from __future__ import annotations

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from model_new2.regression_loss import WingLoss, focal_loss


class matchLandmarkLoss(nn.Module):
    """Hungarian-matched cusp loss supporting any candidate-slot count."""

    def __init__(self, scale: float = 50.0):
        super().__init__()
        self.scale = scale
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
            total_cls = total_cls + focal_loss(exists_logits.sigmoid(), cls_target)
            total_coord = total_coord + self.wing_loss(
                pred_coords[pred_idx], gt_points[gt_idx]
            )

        count = valid_indices.numel()
        return total_coord / count, total_cls / count


class fixedLandmarkLoss(nn.Module):
    """Wing coordinate loss and focal existence loss for five fixed landmarks."""

    def __init__(self):
        super().__init__()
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
        coordinate_loss = self.wing_loss(coordinates[mask], target[mask])
        classification_loss = focal_loss(logits.sigmoid(), mask.float())
        return coordinate_loss, classification_loss
