from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checkpoint_utils import load_model_state, model_kwargs_from_checkpoint, read_checkpoint, sha256_file
from config import config as cfg
from data_load.common import discover_npy_files
from model_new2.tooth_landmark_net import ToothLandmark
from revision_analysis.crown_geometry import (
    build_input,
    estimate_original_to_preprocessed,
    original_fixed_points,
    original_tooth_id,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fixed-landmark predictions for crown-width analysis")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--original-data-dir", type=Path, required=True,
                        help="Directory with the original per-arch OBJ files")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)

    state, raw_checkpoint = read_checkpoint(args.checkpoint)
    model = ToothLandmark(**model_kwargs_from_checkpoint(state, raw_checkpoint)).to(device)
    load_model_state(model, state)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_npy_files(args.data_dir, args.manifest)
    checkpoint_hash = sha256_file(args.checkpoint)
    with torch.inference_mode():
        for path in files:
            case_id = path.stem.removesuffix("_cv")
            output = args.output_dir / f"{case_id}_original_pred.json"
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}")
            sample = {int(key): value for key, value in np.load(path, allow_pickle=True).item().items()}
            points, tooth_mask, center, seed = build_input(sample, case_id)
            residual, transform = estimate_original_to_preprocessed(sample, args.original_data_dir / case_id)
            inverse_transform = np.linalg.inv(transform)
            fixed_output, _, _ = model(
                torch.as_tensor(points, device=device).unsqueeze(0),
                torch.as_tensor(tooth_mask, device=device).unsqueeze(0),
            )
            fixed_output = fixed_output.reshape(cfg.tooth_nums, cfg.fxid_tnums, 4).cpu().numpy()
            teeth = {}
            for tooth_index in np.flatnonzero(tooth_mask):
                slot = tooth_index + 1
                original_points = original_fixed_points(
                    fixed_output[tooth_index, :, :3], center, sample[slot][1], inverse_transform
                )
                teeth[str(original_tooth_id(slot))] = dict(zip(cfg.fxiedPorder, original_points.tolist()))
            payload = {
                "case_id": case_id,
                "source_sample": path.name,
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_epoch_zero_based": raw_checkpoint.get("epoch"),
                "point_sampling_seed": seed,
                "registration_mean_residual_mm": residual,
                "teeth": teeth,
            }
            with output.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
            print(output)


if __name__ == "__main__":
    main()
