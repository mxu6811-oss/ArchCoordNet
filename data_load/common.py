from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from config import config as cfg


def discover_npy_files(root: str | Path, manifest: str | Path | None = None) -> list[Path]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    if manifest is None:
        files = sorted(root.rglob("*.npy"))
    else:
        manifest_path = Path(manifest).expanduser().resolve()
        entries = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        files = [(root / entry).resolve() for entry in entries]
        if any(Path(entry).is_absolute() for entry in entries) or any(
            not path.is_relative_to(root) or path.suffix != ".npy" for path in files
        ):
            raise ValueError("Manifest entries must be relative .npy paths within the data directory")
        if len(set(files)) != len(files):
            raise ValueError("Manifest contains duplicate data files")

    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Manifest contains missing files: {missing[:3]}")
    if not files:
        raise RuntimeError(f"No .npy samples found under {root}")
    return files


def _rotation_matrix(axis: np.ndarray, angle_degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    angle = np.deg2rad(angle_degrees)
    c, s = np.cos(angle), np.sin(angle)
    one_minus_c = 1.0 - c
    return np.asarray(
        [
            [x * x * one_minus_c + c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, y * y * one_minus_c + c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, z * z * one_minus_c + c],
        ],
        dtype=np.float32,
    )


def _random_rotation() -> np.ndarray:
    sign = np.sign(np.random.normal())
    sign = 1.0 if sign == 0 else sign
    axis = np.random.random(3) * 2.0 - 1.0 + 0.01
    angle = sign * cfg.Angles[np.random.randint(0, len(cfg.Angles))]
    return _rotation_matrix(axis, angle)


def _rotate_single_tooth(points: np.ndarray, landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = _random_rotation()
    center = np.mean(points, axis=0, keepdims=True)
    return (
        (rotation @ (points - center).T).T + center,
        (rotation @ (landmarks - center).T).T + center,
    )


def _drop_random_teeth(file_data: dict) -> dict:
    keys = np.asarray(list(file_data.keys()))
    if keys.size <= cfg.max_remove_nums * 2:
        return file_data
    remove_count = np.random.randint(0, cfg.max_remove_nums)
    shuffled = np.arange(keys.size)
    np.random.shuffle(shuffled)
    retained = set(keys[shuffled[remove_count:]].tolist())
    return {key: value for key, value in file_data.items() if key in retained}


def read_arch_sample(
    file_path: str | Path,
    training: bool,
    *,
    tooth_drop: bool = True,
    tooth_rotation: bool = True,
    global_rotation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    file_data = np.load(file_path, allow_pickle=True).item()
    if not isinstance(file_data, dict):
        raise TypeError(f"Expected a dictionary in {file_path}")
    if training and tooth_drop:
        file_data = _drop_random_teeth(file_data)

    target_slots = cfg.maxlandnums
    landmarks_out = np.zeros((cfg.tooth_nums, target_slots, 3), dtype=np.float32)
    landmark_mask = np.zeros((cfg.tooth_nums, target_slots), dtype=np.int64)
    # Preserve the historical loader's float64 point preprocessing; tensors are
    # converted to float32 only when moved into the model.
    points_out = np.zeros((cfg.tooth_nums, cfg.sam_points, 3), dtype=np.float64)

    for key, value in file_data.items():
        tooth_index = int(key) - 1
        if not 0 <= tooth_index < cfg.tooth_nums:
            raise ValueError(f"Tooth index {key} is outside 1..{cfg.tooth_nums} in {file_path}")

        raw_annotations = value[0]
        annotations = (
            list(raw_annotations.values())
            if isinstance(raw_annotations, dict)
            else list(raw_annotations)
        )
        mesh_points = np.asarray(value[1])
        if mesh_points.ndim != 2 or mesh_points.shape[1] != 3 or mesh_points.shape[0] == 0:
            raise ValueError(f"Invalid point array for tooth {key} in {file_path}")
        # The archived loader sampled every tooth before applying the annotation
        # capacity filter. Preserve that RNG consumption order for fixed-seed
        # historical evaluation, including teeth later excluded from metrics.
        sampled = mesh_points[
            np.random.randint(0, mesh_points.shape[0], size=cfg.sam_points)
        ]
        if len(annotations) > cfg.maxlandnums or sum(
            item[0] in cfg.matchPorder for item in annotations
        ) > target_slots - cfg.fxid_tnums:
            continue
        classes = [item[0] for item in annotations]
        coordinates = [np.asarray(item[1], dtype=np.float32) for item in annotations]

        fixed_classes = [name for name in cfg.fxiedPorder if name in classes]
        fixed_points = np.asarray(
            [coordinates[classes.index(name)] for name in fixed_classes], dtype=np.float32
        ).reshape(-1, 3)
        cusp_points = np.asarray(
            [coordinates[i] for i, name in enumerate(classes) if name in cfg.matchPorder],
            dtype=np.float32,
        ).reshape(-1, 3)
        merged = np.concatenate([fixed_points, cusp_points], axis=0)

        if training and tooth_rotation and np.random.randint(0, 3) == 0 and merged.size:
            sampled, merged = _rotate_single_tooth(sampled, merged)
            fixed_points = merged[: fixed_points.shape[0]]
            cusp_points = merged[fixed_points.shape[0] :]

        fixed_indices = [cfg.fxiedPorder.index(name) for name in fixed_classes]
        cusp_indices = list(range(cfg.fxid_tnums, cfg.fxid_tnums + len(cusp_points)))
        landmark_mask[tooth_index, fixed_indices] = 1
        landmark_mask[tooth_index, cusp_indices] = 1
        landmarks_out[tooth_index, fixed_indices] = fixed_points
        landmarks_out[tooth_index, cusp_indices] = cusp_points
        points_out[tooth_index] = sampled

    tooth_mask = landmark_mask.sum(axis=1) > 0
    if not np.any(tooth_mask):
        raise ValueError(f"No usable teeth remain in {file_path}")

    arch_center = np.mean(points_out[tooth_mask].reshape(-1, 3), axis=0, keepdims=True)
    points_out[tooth_mask] -= arch_center.reshape(1, 1, 3)
    landmarks_out[tooth_mask] -= arch_center.reshape(1, 1, 3)

    if training and global_rotation:
        rotation = _random_rotation()
        points_out = (rotation @ points_out.reshape(-1, 3).T).T.reshape(points_out.shape)
        landmarks_out = (rotation @ landmarks_out.reshape(-1, 3).T).T.reshape(landmarks_out.shape)

    return (
        torch.from_numpy(points_out),
        torch.from_numpy(landmark_mask),
        torch.from_numpy(landmarks_out),
    )
