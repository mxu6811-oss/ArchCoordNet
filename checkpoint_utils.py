from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch


LEGACY_UNUSED_KEYS = {"datap", "w1", "encoder_embed"}
LEGACY_UNUSED_PREFIXES = (
    "match_loss.flow_model.",
    "fixed_loss.flow_model.",
    "heatmap_head.",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary")

    if "model1" in checkpoint:
        state = checkpoint["model1"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif all(torch.is_tensor(value) for value in checkpoint.values()):
        state = checkpoint
    else:
        raise KeyError("Checkpoint has no 'model1' or 'state_dict' entry")

    state = {key.removeprefix("module."): value for key, value in state.items()}
    if "encoder_embed" in state and torch.count_nonzero(state["encoder_embed"]).item():
        raise ValueError("This checkpoint uses a nonzero tooth-order embedding; it is not compatible with the released model.")
    state = {
        key: value for key, value in state.items()
        if key not in LEGACY_UNUSED_KEYS and not key.startswith(LEGACY_UNUSED_PREFIXES)
    }
    return state, checkpoint


def infer_candidate_slots(state: dict[str, torch.Tensor]) -> int:
    suffix = "matchLandmarks.heads.2.weight"
    matching = [value for key, value in state.items() if key.endswith(suffix)]
    if len(matching) != 1 or matching[0].shape[0] % 7:
        raise ValueError("Could not infer cusp candidate-slot count from checkpoint")
    return int(matching[0].shape[0] // 7)


def load_model_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)
