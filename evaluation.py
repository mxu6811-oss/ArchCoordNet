from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from config import config as cfg
from metrics import OFFICIAL_DISTANCE_THRESHOLDS_MM, cal_score


def chamfer_distance(points1: np.ndarray, points2: np.ndarray) -> float:
    """Code-aligned symmetric nearest-neighbor distance for one landmark set."""
    points1 = np.asarray(points1, dtype=np.float64).reshape(-1, 3)
    points2 = np.asarray(points2, dtype=np.float64).reshape(-1, 3)
    if len(points1) == 0 or len(points2) == 0:
        return float("nan")
    distances = np.linalg.norm(points1[:, None, :] - points2[None, :, :], axis=-1)
    return float(
        (distances.min(axis=1).sum() + distances.min(axis=0).sum())
        / (len(points1) + len(points2))
    )


def _safe_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(array)) if array.size and np.any(np.isfinite(array)) else float("nan")


@dataclass
class EvaluationResult:
    mAP_percent: float
    mAR_percent: float
    grouped_mAP_percent: float
    grouped_mAR_percent: float
    fixed_CD_mm: float
    matched_CD_mm: float
    BS_CD_mm: float
    combined_CD_mm: float
    AP_by_landmark: dict[str, float]
    AR_by_landmark: dict[str, float]
    scans: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    confidence_threshold: float = 0.3,
    distance_thresholds_mm=OFFICIAL_DISTANCE_THRESHOLDS_MM,
) -> EvaluationResult:
    classes = cfg.fxiedPorder + cfg.matchPorder
    ground_truth = {name: {} for name in classes}
    predictions = {name: {} for name in classes}
    fixed_scan_cd: list[float] = []
    matched_scan_cd: list[float] = []
    combined_scan_cd: list[float] = []

    model.eval()
    scan_count = 0
    for batch_points, batch_mask, batch_landmarks in data_loader:
        if batch_points.shape[0] != 1:
            raise ValueError("Evaluation uses batch_size=1 so each metric key is one scan")
        scan_count += 1
        points = batch_points.to(device=device, dtype=torch.float32)
        label_mask = batch_mask.to(device=device, dtype=torch.bool).squeeze(0)
        landmarks = batch_landmarks.to(device=device, dtype=torch.float32).squeeze(0)
        tooth_mask = label_mask.sum(dim=-1)

        fixed_output, matched_output, _ = model(points, tooth_mask.unsqueeze(0))
        fixed_output = fixed_output.reshape(cfg.tooth_nums, cfg.fxid_tnums, 4)
        matched_output = matched_output.reshape(cfg.tooth_nums, -1, 7)

        fixed_mask = label_mask[:, : cfg.fxid_tnums]
        cusp_mask = label_mask[:, cfg.fxid_tnums :]
        fixed_gt = landmarks[:, : cfg.fxid_tnums]
        cusp_gt = landmarks[:, cfg.fxid_tnums :]

        fixed_valid = fixed_mask.any(dim=1)
        cusp_valid = cusp_mask.any(dim=1)
        fixed_indices = torch.nonzero(fixed_valid, as_tuple=False).reshape(-1)
        cusp_indices = torch.nonzero(cusp_valid, as_tuple=False).reshape(-1)

        fixed_coords = fixed_output[..., :3]
        fixed_scores = fixed_output[..., 3].sigmoid()
        cusp_coords = matched_output[..., :3]
        cusp_scores = matched_output[..., 6].sigmoid()

        per_tooth_fixed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        fixed_distances: list[float] = []
        for tooth_index in fixed_indices.tolist():
            pred_mask = fixed_scores[tooth_index] >= confidence_threshold
            pred = fixed_coords[tooth_index][pred_mask].cpu().numpy()
            gt = fixed_gt[tooth_index][fixed_mask[tooth_index]].cpu().numpy()
            per_tooth_fixed[tooth_index] = (pred, gt)
            fixed_distances.append(chamfer_distance(pred, gt))
        fixed_scan_cd.append(_safe_mean(fixed_distances))

        per_tooth_cusp: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        cusp_distances: list[float] = []
        for tooth_index in cusp_indices.tolist():
            pred_mask = cusp_scores[tooth_index] >= confidence_threshold
            pred = cusp_coords[tooth_index][pred_mask].cpu().numpy()
            gt = cusp_gt[tooth_index][cusp_mask[tooth_index]].cpu().numpy()
            per_tooth_cusp[tooth_index] = (pred, gt)
            cusp_distances.append(chamfer_distance(pred, gt))
        matched_scan_cd.append(_safe_mean(cusp_distances))

        combined_distances: list[float] = []
        for tooth_index, (fixed_pred, fixed_reference) in per_tooth_fixed.items():
            if tooth_index in per_tooth_cusp:
                cusp_pred, cusp_reference = per_tooth_cusp[tooth_index]
                pred = np.concatenate([fixed_pred, cusp_pred], axis=0)
                gt = np.concatenate([fixed_reference, cusp_reference], axis=0)
            else:
                pred, gt = fixed_pred, fixed_reference
            combined_distances.append(chamfer_distance(pred, gt))
        combined_scan_cd.append(_safe_mean(combined_distances))

        valid_fixed_output = fixed_output[fixed_valid]
        valid_fixed_mask = fixed_mask[fixed_valid]
        valid_fixed_gt = fixed_gt[fixed_valid]
        for class_index, class_name in enumerate(cfg.fxiedPorder):
            class_coords = valid_fixed_output[:, class_index, :3].cpu().numpy()
            class_scores = valid_fixed_output[:, class_index, 3].sigmoid().cpu().numpy()
            predictions[class_name][scan_count] = list(zip(class_coords, class_scores))
            ground_truth[class_name][scan_count] = (
                valid_fixed_gt[:, class_index][valid_fixed_mask[:, class_index]]
                .cpu()
                .numpy()
            )

        predictions["Cusp"][scan_count] = list(
            zip(
                cusp_coords[cusp_valid].reshape(-1, 3).cpu().numpy(),
                cusp_scores[cusp_valid].reshape(-1).cpu().numpy(),
            )
        )
        ground_truth["Cusp"][scan_count] = cusp_gt[cusp_mask].cpu().numpy()

    all_metrics = cal_score(
        ground_truth,
        predictions,
        dist_thresholds_mm=distance_thresholds_mm,
    )
    ap = all_metrics["AP"]
    ar = all_metrics["AR"]
    macro_ap = float(np.mean(list(ap.values())))
    macro_ar = float(np.mean(list(ar.values())))
    grouped_ap = float(
        np.mean(
            [
                ap["Cusp"],
                ap["FacialPoint"],
                (ap["InnerPoint"] + ap["OuterPoint"]) / 2,
                (ap["Mesial"] + ap["Distal"]) / 2,
            ]
        )
    )
    grouped_ar = float(
        np.mean(
            [
                ar["Cusp"],
                ar["FacialPoint"],
                (ar["InnerPoint"] + ar["OuterPoint"]) / 2,
                (ar["Mesial"] + ar["Distal"]) / 2,
            ]
        )
    )
    fixed_cd = _safe_mean(fixed_scan_cd)
    matched_cd = _safe_mean(matched_scan_cd)
    return EvaluationResult(
        mAP_percent=100.0 * macro_ap,
        mAR_percent=100.0 * macro_ar,
        grouped_mAP_percent=100.0 * grouped_ap,
        grouped_mAR_percent=100.0 * grouped_ar,
        fixed_CD_mm=fixed_cd,
        matched_CD_mm=matched_cd,
        BS_CD_mm=fixed_cd + matched_cd,
        combined_CD_mm=_safe_mean(combined_scan_cd),
        AP_by_landmark={key: 100.0 * float(value) for key, value in ap.items()},
        AR_by_landmark={key: 100.0 * float(value) for key, value in ar.items()},
        scans=scan_count,
    )
