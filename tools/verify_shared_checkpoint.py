from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify that main evaluation and crown-width predictions use one checkpoint"
    )
    parser.add_argument("--evaluation-json", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=40)
    args = parser.parse_args()

    evaluation = read_json(args.evaluation_json)
    expected_hash = evaluation.get("checkpoint_sha256")
    if not expected_hash:
        raise KeyError("Main evaluation JSON has no checkpoint_sha256")

    prediction_files = sorted(args.prediction_dir.glob("*_original_pred.json"))
    if len(prediction_files) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} prediction files, found {len(prediction_files)}"
        )

    mismatches = []
    for path in prediction_files:
        actual_hash = read_json(path).get("checkpoint_sha256")
        if actual_hash != expected_hash:
            mismatches.append((path.name, actual_hash))

    if mismatches:
        preview = ", ".join(f"{name}: {value}" for name, value in mismatches[:3])
        raise RuntimeError(f"Checkpoint mismatch in {len(mismatches)} files: {preview}")

    print("Shared checkpoint verification: OK")
    print(f"Checkpoint SHA256: {expected_hash}")
    print(f"Main evaluation: {args.evaluation_json.resolve()}")
    print(f"Crown-width predictions: {len(prediction_files)}")


if __name__ == "__main__":
    main()
