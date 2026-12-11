"""Evaluate mesiodistal crown-width errors on the manuscript's 40-scan split.

This is a reproducible analysis helper, not part of the ArchCoordNet model.
It reads archived predictions and ground-truth annotation JSON files.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_ground_truth_widths(case_dir: Path) -> dict[int, float]:
    widths: dict[int, float] = {}
    for path in case_dir.glob("*.json"):
        if "pred" in path.name:
            continue
        try:
            tooth_id = int(path.stem)
        except ValueError:
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        mesial = [r["coord"] for r in records if r.get("class") == "Mesial"]
        distal = [r["coord"] for r in records if r.get("class") == "Distal"]
        if mesial and distal:
            mesial_mean = np.mean(np.asarray(mesial, dtype=float), axis=0)
            distal_mean = np.mean(np.asarray(distal, dtype=float), axis=0)
            widths[tooth_id] = float(np.linalg.norm(mesial_mean - distal_mean))
    return widths


def read_predicted_widths(path: Path) -> dict[int, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    widths: dict[int, float] = {}
    for tooth_key, records in payload["teeth"].items():
        if "Mesial" not in records or "Distal" not in records:
            continue
        mesial = np.asarray(records["Mesial"], dtype=float)
        distal = np.asarray(records["Distal"], dtype=float)
        widths[int(tooth_key)] = float(np.linalg.norm(mesial - distal))
    return widths


def mean_sd(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help="Directory containing newly exported prediction JSON files.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        help="Optional path for per-scan crown-width errors.",
    )
    args = parser.parse_args()

    tooth_errors: list[float] = []
    arch_maes: list[float] = []
    arch_rows: list[dict[str, object]] = []
    by_side: dict[str, list[float]] = {"upper": [], "lower": [], "other": []}
    missing_predictions: list[str] = []
    matched_arches = 0
    split_arches = sorted(args.test_dir.glob("*.npy"))

    for split_file in split_arches:
        case_id = split_file.stem.removesuffix("_cv")
        case_dir = args.data_dir / case_id
        pred_dir = args.prediction_dir if args.prediction_dir else case_dir
        pred_path = pred_dir / f"{case_id}_original_pred.json"
        if not pred_path.is_file():
            missing_predictions.append(case_id)
            continue

        gt = read_ground_truth_widths(case_dir)
        pred = read_predicted_widths(pred_path)
        errors = [abs(pred[tid] - gt[tid]) for tid in sorted(gt.keys() & pred.keys())]
        if not errors:
            missing_predictions.append(case_id)
            continue
        matched_arches += 1
        tooth_errors.extend(errors)
        arch_mae = float(np.mean(errors))
        side = case_id.rsplit("_", 1)[-1].lower()
        side_key = side if side in by_side else "other"
        arch_maes.append(arch_mae)
        by_side[side_key].append(arch_mae)
        arch_rows.append({
            "case_id": case_id,
            "side": side_key,
            "matched_teeth": len(errors),
            "arch_mae_mm": arch_mae,
        })

    if not tooth_errors:
        raise SystemExit("No matching prediction and ground-truth crown widths found.")

    tooth_mean, tooth_sd = mean_sd(tooth_errors)
    arch_mean, arch_sd = mean_sd(arch_maes)
    print(f"Split arches: {len(split_arches)}")
    print(f"Matched arches: {matched_arches}")
    print(f"Matched teeth: {len(tooth_errors)}")
    print(f"Tooth-level absolute error (mean ± SD, mm): {tooth_mean:.4f} ± {tooth_sd:.4f}")
    print(f"Arch-level MAE (mean ± SD, mm): {arch_mean:.4f} ± {arch_sd:.4f}")
    for side in ("upper", "lower"):
        side_values = by_side[side]
        if side_values:
            mean, sd = mean_sd(side_values)
            print(f"{side.capitalize()} arch MAE (n={len(side_values)}, mean ± SD, mm): {mean:.4f} ± {sd:.4f}")
    if missing_predictions:
        print("Missing/unmatched cases:", ", ".join(missing_predictions))
    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["case_id", "side", "matched_teeth", "arch_mae_mm"],
            )
            writer.writeheader()
            writer.writerows(arch_rows)
        print(f"Per-arch summary CSV: {args.csv_out}")


if __name__ == "__main__":
    main()
