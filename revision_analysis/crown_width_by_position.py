"""Summarize mesiodistal crown-width errors by FDI tooth position.

This analysis reuses archived prediction JSON files. It does not run the
network or retrain a model.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from crown_width_eval import read_ground_truth_widths, read_predicted_widths


def to_fdi(side: str, tooth_id: int) -> int:
    """Map the original per-arch tooth index (1-16) to FDI notation."""
    if not 1 <= tooth_id <= 16:
        raise ValueError(f"Unexpected tooth index: {tooth_id}")

    if side == "upper":
        return 10 + tooth_id if tooth_id <= 8 else 12 + tooth_id
    if side == "lower":
        return 40 + tooth_id if tooth_id <= 8 else 22 + tooth_id
    raise ValueError(f"Unsupported arch side: {side}")


def sample_sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    parser.add_argument(
        "--include-third-molars",
        action="store_true",
        help="Include FDI positions ending in 8. Excluded by default to match the reference study.",
    )
    args = parser.parse_args()

    errors_by_tooth: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    matched_arches = 0
    missing_cases: list[str] = []

    split_files = sorted(args.test_dir.glob("*.npy"))
    if not split_files:
        raise SystemExit(f"No .npy files found under {args.test_dir}")

    for split_file in split_files:
        case_id = split_file.stem.removesuffix("_cv")
        side = case_id.rsplit("_", 1)[-1].lower()
        if side not in {"upper", "lower"}:
            missing_cases.append(f"{case_id} (unknown side)")
            continue

        case_dir = args.data_dir / case_id
        pred_path = args.prediction_dir / f"{case_id}_original_pred.json"
        if not case_dir.is_dir() or not pred_path.is_file():
            missing_cases.append(case_id)
            continue

        gt = read_ground_truth_widths(case_dir)
        pred = read_predicted_widths(pred_path)
        common_ids = sorted(gt.keys() & pred.keys())
        if not common_ids:
            missing_cases.append(f"{case_id} (no matched teeth)")
            continue

        matched_arches += 1
        for tooth_id in common_ids:
            fdi = to_fdi(side, tooth_id)
            if not args.include_third_molars and fdi % 10 == 8:
                continue
            signed_error = pred[tooth_id] - gt[tooth_id]
            errors_by_tooth[(side, fdi, tooth_id)].append(signed_error)

    if not errors_by_tooth:
        raise SystemExit("No matching crown-width measurements found.")

    rows: list[dict[str, object]] = []
    for (side, fdi, tooth_id), signed_errors in sorted(
        errors_by_tooth.items(), key=lambda item: item[0][1]
    ):
        values = np.asarray(signed_errors, dtype=float)
        absolute = np.abs(values)
        rows.append(
            {
                "arch": side,
                "fdi_tooth": fdi,
                "internal_tooth_id": tooth_id,
                "n": len(values),
                "mae_mean_mm": float(np.mean(absolute)),
                "mae_sd_mm": sample_sd(absolute.tolist()),
                "signed_bias_mm": float(np.mean(values)),
                "signed_sd_mm": sample_sd(values.tolist()),
                "rmse_mm": float(np.sqrt(np.mean(values**2))),
            }
        )

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arch",
        "fdi_tooth",
        "internal_tooth_id",
        "n",
        "mae_mean_mm",
        "mae_sd_mm",
        "signed_bias_mm",
        "signed_sd_mm",
        "rmse_mm",
    ]
    with args.csv_out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Split arches: {len(split_files)}")
    print(f"Matched arches: {matched_arches}")
    print(f"FDI tooth positions: {len(rows)}")
    print("Per-position crown-width error (mean absolute error +/- SD, mm):")
    for row in rows:
        print(
            f"  FDI {row['fdi_tooth']}: n={row['n']}, "
            f"{row['mae_mean_mm']:.4f} +/- {row['mae_sd_mm']:.4f}, "
            f"bias={row['signed_bias_mm']:.4f}, RMSE={row['rmse_mm']:.4f}"
        )
    if missing_cases:
        print("Missing/unmatched cases:", ", ".join(missing_cases))
    print(f"CSV: {args.csv_out.resolve()}")


if __name__ == "__main__":
    main()
