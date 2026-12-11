from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


CONFIGURATIONS = (
    ("encoder", "global_only", ("--local-encoder", "off")),
    ("encoder", "local_only", ("--global-encoder", "off")),
    ("head", "shared", ("--head-design", "shared")),
    ("head", "per_tooth", ("--head-design", "per-tooth")),
    ("head", "per_landmark", ("--head-design", "per-landmark")),
    ("loss", "fixed_smooth_l1", ("--fixed-coordinate-loss", "smooth-l1")),
    ("loss", "fixed_bce", ("--fixed-classification-loss", "bce")),
    ("loss", "matched_smooth_l1", ("--matched-coordinate-loss", "smooth-l1")),
    ("loss", "matched_bce", ("--matched-classification-loss", "bce")),
    ("loss", "no_heatmap", ("--heatmap-loss", "off")),
    ("augmentation", "no_tooth_drop", ("--tooth-drop", "off")),
    ("augmentation", "no_tooth_rotation", ("--tooth-rotation", "off")),
    ("augmentation", "no_global_rotation", ("--global-rotation", "off")),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all corrected ArchCoordNet ablations sequentially"
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--baseline-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=151)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=20260004)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def metric_row(group: str, variant: str, payload: dict) -> dict[str, object]:
    metrics = payload["metrics"]
    return {
        "group": group,
        "variant": variant,
        "checkpoint_sha256": payload["checkpoint_sha256"],
        "mAP_percent": metrics["mAP_percent"],
        "mAR_percent": metrics["mAR_percent"],
        "BS_CD_mm": metrics["BS_CD_mm"],
        "fixed_CD_mm": metrics["fixed_CD_mm"],
        "matched_CD_mm": metrics["matched_CD_mm"],
        "Cusp_AP_percent": metrics["AP_by_landmark"]["Cusp"],
        "Cusp_AR_percent": metrics["AR_by_landmark"]["Cusp"],
    }


def write_summary(
    output_dir: Path, baseline: dict, rows: list[dict], seed: int
) -> None:
    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "official-0.1-3.0",
        "seed": seed,
        "baseline": baseline,
        "completed_runs": rows,
        "expected_run_count": len(CONFIGURATIONS),
    }
    (output_dir / "suite_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    fieldnames = list(rows[0].keys()) if rows else list(baseline.keys())
    with (output_dir / "suite_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(baseline)
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    baseline_payload = read_json(args.baseline_evaluation.resolve())
    if baseline_payload.get("metric_protocol") != "official-0.1-3.0":
        raise ValueError("Baseline evaluation does not use the official protocol")
    baseline = metric_row("baseline", "complete_model", baseline_payload)

    common_train = [
        sys.executable,
        str(project_root / "train.py"),
        "--train-dir", str(args.train_dir.resolve()),
        "--eval-dir", str(args.eval_dir.resolve()),
        "--train-manifest", str(args.train_manifest.resolve()),
        "--eval-manifest", str(args.eval_manifest.resolve()),
        "--epochs", str(args.epochs),
        "--seed", str(args.seed),
        "--eval-seed", str(args.eval_seed),
        "--eval-start", str(args.epochs + 1),
        "--eval-every", "20",
        "--metric-protocol", "official-0.1-3.0",
        "--device", args.device,
    ]

    if args.dry_run:
        for group, variant, extra in CONFIGURATIONS:
            run_dir = args.output_dir / group / variant
            print(" ".join(common_train + ["--run-dir", str(run_dir), *extra]))
        return

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    write_summary(output_dir, baseline, rows, args.seed)

    for index, (group, variant, extra) in enumerate(CONFIGURATIONS, start=1):
        run_dir = output_dir / group / variant
        print(
            f"===== START {index}/{len(CONFIGURATIONS)} {group}/{variant} "
            f"{datetime.now().astimezone().isoformat()} =====",
            flush=True,
        )
        train_command = common_train + ["--run-dir", str(run_dir), *extra]
        subprocess.run(train_command, cwd=project_root, check=True)

        evaluation_path = run_dir / "final_evaluation.json"
        evaluation_command = [
            sys.executable,
            str(project_root / "evaluate.py"),
            "--checkpoint", str(run_dir / "final_model.pth"),
            "--data-dir", str(args.eval_dir.resolve()),
            "--manifest", str(args.eval_manifest.resolve()),
            "--seed", str(args.eval_seed),
            "--metric-protocol", "official-0.1-3.0",
            "--device", args.device,
            "--output", str(evaluation_path),
        ]
        subprocess.run(evaluation_command, cwd=project_root, check=True)
        rows.append(metric_row(group, variant, read_json(evaluation_path)))
        write_summary(output_dir, baseline, rows, args.seed)
        print(
            f"===== DONE {index}/{len(CONFIGURATIONS)} {group}/{variant} =====",
            flush=True,
        )

    (output_dir / "ALL_RUNS_FINISHED.txt").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )
    print("===== ALL ABLATION RUNS FINISHED =====", flush=True)
    print(f"Summary JSON: {output_dir / 'suite_summary.json'}", flush=True)
    print(f"Summary CSV: {output_dir / 'suite_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
