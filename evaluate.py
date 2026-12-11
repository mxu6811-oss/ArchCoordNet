from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from checkpoint_utils import (
    load_model_state,
    model_kwargs_from_checkpoint,
    read_checkpoint,
    sha256_file,
)
from data_load.load_test_data import TestData
from evaluation import evaluate_model
from metrics import LEGACY_DISTANCE_THRESHOLDS_MM, OFFICIAL_DISTANCE_THRESHOLDS_MM
from model_new2.tooth_landmark_net import ToothLandmark
from reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ArchCoordNet checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20260004)
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument(
        "--metric-protocol",
        choices=("official-0.1-3.0", "legacy-0.0-2.9"),
        default="official-0.1-3.0",
        help="Distance-threshold grid. The legacy option is for archived-result reproduction only.",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    state, raw_checkpoint = read_checkpoint(args.checkpoint, map_location="cpu")
    model_kwargs = model_kwargs_from_checkpoint(state, raw_checkpoint)
    candidate_slots = model_kwargs["candidate_slots"]
    model = ToothLandmark(**model_kwargs).to(device)
    load_model_state(model, state)

    dataset = TestData(args.data_dir, manifest=args.manifest)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    # Model construction consumes RNG state; reset here so --seed controls only
    # evaluation-time point sampling, matching the archived evaluation protocol.
    set_seed(args.seed)
    distance_thresholds = (
        OFFICIAL_DISTANCE_THRESHOLDS_MM
        if args.metric_protocol == "official-0.1-3.0"
        else LEGACY_DISTANCE_THRESHOLDS_MM
    )
    result = evaluate_model(
        model,
        loader,
        device=device,
        confidence_threshold=args.confidence_threshold,
        distance_thresholds_mm=distance_thresholds,
    )
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch_zero_based": raw_checkpoint.get("epoch"),
        "data_dir": str(args.data_dir.resolve()),
        "manifest": str(args.manifest.resolve()) if args.manifest else None,
        "eval_seed": args.seed,
        "candidate_slots": candidate_slots,
        "model_configuration": model_kwargs,
        "confidence_threshold": args.confidence_threshold,
        "metric_protocol": args.metric_protocol,
        "distance_thresholds_mm": list(distance_thresholds),
        "metrics": result.as_dict(),
    }

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
