from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import KDTree
from torch.utils.data import DataLoader

from config import config as cfg
from data_load.load_test_data import TestData
from data_load.load_train_data import TrainData
from evaluation import evaluate_model
from metrics import LEGACY_DISTANCE_THRESHOLDS_MM, OFFICIAL_DISTANCE_THRESHOLDS_MM
from model_new2.tooth_landmark_net import ToothLandmark, dice_loss
from model_new2.loss import CLASSIFICATION_LOSSES, COORDINATE_LOSSES
from reproducibility import set_seed, temporary_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ArchCoordNet")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--eval-manifest", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=151)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=20260004)
    parser.add_argument("--candidate-slots", type=int, default=5)
    parser.add_argument("--local-encoder", choices=("on", "off"), default="on")
    parser.add_argument("--global-encoder", choices=("on", "off"), default="on")
    parser.add_argument(
        "--head-design",
        choices=("shared", "per-tooth", "per-landmark", "fixed-matched"),
        default="fixed-matched",
    )
    parser.add_argument(
        "--fixed-coordinate-loss", choices=COORDINATE_LOSSES, default="wing"
    )
    parser.add_argument(
        "--fixed-classification-loss", choices=CLASSIFICATION_LOSSES, default="focal"
    )
    parser.add_argument(
        "--matched-coordinate-loss", choices=COORDINATE_LOSSES, default="wing"
    )
    parser.add_argument(
        "--matched-classification-loss", choices=CLASSIFICATION_LOSSES, default="focal"
    )
    parser.add_argument("--heatmap-loss", choices=("on", "off"), default="on")
    parser.add_argument("--tooth-drop", choices=("on", "off"), default="on")
    parser.add_argument("--tooth-rotation", choices=("on", "off"), default="on")
    parser.add_argument("--global-rotation", choices=("on", "off"), default="on")
    parser.add_argument("--eval-start", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument(
        "--metric-protocol",
        choices=("official-0.1-3.0", "legacy-0.0-2.9"),
        default="official-0.1-3.0",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    return parser.parse_args()


def build_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("archcoordnet")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(run_dir / "console.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def build_heatmap(points: torch.Tensor, landmarks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Build point-aligned Gaussian targets around annotated landmarks."""
    point_array = points.detach().cpu().numpy()
    landmark_array = landmarks.detach().cpu().numpy()
    mask_array = mask.detach().cpu().numpy().astype(bool)
    heatmap = np.zeros((cfg.tooth_nums, cfg.sam_points), dtype=np.float32)

    for tooth_index in np.where(mask_array.sum(axis=-1) > 0)[0]:
        reference = landmark_array[tooth_index][mask_array[tooth_index]]
        distances, indices = KDTree(point_array[tooth_index]).query(reference, k=10)
        distances = distances.reshape(-1)
        indices = indices.reshape(-1)
        order = np.argsort(distances)
        indices = indices[order]
        distances = distances[order]
        _, first = np.unique(indices, return_index=True)
        selected_indices = indices[first]
        selected_distances = distances[first]
        weights = np.exp(-(selected_distances**2) / (2 * 0.7**2))
        heatmap[tooth_index, selected_indices] = weights
    return torch.from_numpy(heatmap).to(points.device)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    args: argparse.Namespace,
    metrics: dict | None,
) -> None:
    torch.save(
        {
            "model1": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "candidate_slots": args.candidate_slots,
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.candidate_slots < 5:
        raise ValueError("candidate-slots must be at least 5 for the retained annotation protocol")
    if args.local_encoder == "off" and args.global_encoder == "off":
        raise ValueError("At least one encoder must be enabled")
    if args.epochs < 1 or args.eval_every < 1:
        raise ValueError("epochs and eval-every must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise ValueError(f"Run directory is not empty: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(args.run_dir)
    (args.run_dir / "run_config.json").write_text(
        json.dumps(
            {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    set_seed(args.seed)
    device = torch.device(args.device)
    train_dataset = TrainData(
        args.train_dir,
        args.train_manifest,
        tooth_drop=args.tooth_drop == "on",
        tooth_rotation=args.tooth_rotation == "on",
        global_rotation=args.global_rotation == "on",
    )
    eval_dataset = TestData(args.eval_dir, args.eval_manifest)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False, num_workers=0)
    logger.info("Training samples: %d; evaluation samples: %d", len(train_dataset), len(eval_dataset))

    model = ToothLandmark(
        candidate_slots=args.candidate_slots,
        fixed_coordinate_loss=args.fixed_coordinate_loss,
        fixed_classification_loss=args.fixed_classification_loss,
        matched_coordinate_loss=args.matched_coordinate_loss,
        matched_classification_loss=args.matched_classification_loss,
        local_encoder=args.local_encoder == "on",
        global_encoder=args.global_encoder == "on",
        head_design=args.head_design,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_score = float("-inf")
    distance_thresholds = (
        OFFICIAL_DISTANCE_THRESHOLDS_MM
        if args.metric_protocol == "official-0.1-3.0"
        else LEGACY_DISTANCE_THRESHOLDS_MM
    )

    for epoch in range(args.epochs):
        model.train()
        totals = {"loss": 0.0, "fixed_coord": 0.0, "fixed_cls": 0.0, "cusp_coord": 0.0, "cusp_cls": 0.0, "heat": 0.0}

        for points, label_mask, landmarks in train_loader:
            points = points.to(device=device, dtype=torch.float32)
            label_mask = label_mask.to(device=device, dtype=torch.bool)
            landmarks = landmarks.to(device=device, dtype=torch.float32)
            tooth_mask = label_mask.sum(dim=-1)
            flat_mask = label_mask.reshape(-1, cfg.maxlandnums)
            flat_landmarks = landmarks.reshape(-1, cfg.maxlandnums, 3)
            fixed_mask = flat_mask[:, : cfg.fxid_tnums]
            cusp_mask = flat_mask[:, cfg.fxid_tnums :]
            fixed_gt = flat_landmarks[:, : cfg.fxid_tnums]
            cusp_gt = flat_landmarks[:, cfg.fxid_tnums :]
            heat_target = None
            if args.heatmap_loss == "on":
                heat_target = build_heatmap(points[0], landmarks[0], label_mask[0])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                fixed_output, cusp_output, heat_output = model(points, tooth_mask)
            fixed_coord, fixed_cls = model.fixed_loss(fixed_output.float(), fixed_gt, fixed_mask)
            cusp_coord, cusp_cls = model.match_loss(cusp_output.float(), cusp_gt, cusp_mask)
            valid_teeth = tooth_mask.reshape(-1) > 0
            if heat_target is None:
                heat_loss = heat_output.sum() * 0.0
            else:
                heat_loss = dice_loss(
                    heat_output[valid_teeth].float(), heat_target[valid_teeth]
                )
            loss = fixed_coord + fixed_cls + cusp_coord + cusp_cls + heat_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            for key, value in {
                "loss": loss,
                "fixed_coord": fixed_coord,
                "fixed_cls": fixed_cls,
                "cusp_coord": cusp_coord,
                "cusp_cls": cusp_cls,
                "heat": heat_loss,
            }.items():
                totals[key] += float(value.detach())

        scheduler.step()
        averages = {key: value / len(train_loader) for key, value in totals.items()}
        logger.info("epoch=%d/%d lr=%.8f train=%s", epoch + 1, args.epochs, optimizer.param_groups[0]["lr"], json.dumps(averages))

        should_evaluate = epoch + 1 >= args.eval_start and (epoch + 1) % args.eval_every == 0
        if should_evaluate:
            with temporary_seed(args.eval_seed):
                result = evaluate_model(
                    model,
                    eval_loader,
                    device,
                    args.confidence_threshold,
                    distance_thresholds_mm=distance_thresholds,
                )
            metrics = result.as_dict()
            score = (result.mAP_percent + result.mAR_percent) / 2.0
            logger.info("epoch=%d evaluation=%s", epoch + 1, json.dumps(metrics))
            if score > best_score:
                best_score = score
                save_checkpoint(args.run_dir / "best.pth", model, optimizer, scheduler, epoch, args, metrics)

    save_checkpoint(args.run_dir / "final_model.pth", model, optimizer, scheduler, args.epochs - 1, args, None)
    if not args.skip_final_eval:
        with temporary_seed(args.eval_seed):
            final_result = evaluate_model(
                model,
                eval_loader,
                device,
                args.confidence_threshold,
                distance_thresholds_mm=distance_thresholds,
            )
        (args.run_dir / "final_metrics.json").write_text(
            json.dumps(final_result.as_dict(), indent=2), encoding="utf-8"
        )
        logger.info("final evaluation=%s", json.dumps(final_result.as_dict()))


if __name__ == "__main__":
    main()
