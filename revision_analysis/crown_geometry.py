"""Sampling, tooth-ID mapping and surface snapping for crown-width analysis."""

from pathlib import Path
from zlib import crc32

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from config import config as cfg


def original_tooth_id(slot: int) -> int:
    return 9 - slot if slot <= 8 else slot


def build_input(sample: dict, case_id: str):
    seed = crc32(case_id.encode("utf-8"))
    rng = np.random.RandomState(seed)
    points = np.zeros((cfg.tooth_nums, cfg.sam_points, 3), dtype=np.float32)
    mask = np.zeros(cfg.tooth_nums, dtype=bool)
    for slot, (_, vertices, *_) in sorted(sample.items()):
        vertices = np.asarray(vertices, dtype=np.float32)
        if not len(vertices) or not 1 <= slot <= cfg.tooth_nums:
            continue
        indices = rng.choice(len(vertices), cfg.sam_points, replace=len(vertices) < cfg.sam_points)
        points[slot - 1] = vertices[indices]
        mask[slot - 1] = True
    if not mask.any():
        raise ValueError(f"No usable surfaces in {case_id}")
    center = points[mask].reshape(-1, 3).mean(axis=0, keepdims=True)
    points[mask] -= center
    return points, mask, center, seed


def estimate_original_to_preprocessed(sample: dict, case_dir: Path):
    """Fit matching vertex arrays; choose the tooth with the smallest residual."""
    best = None
    for slot, (_, vertices, *_) in sorted(sample.items()):
        mesh_file = case_dir / f"{original_tooth_id(slot)}.obj"
        if not mesh_file.is_file():
            continue
        mesh = trimesh.load(str(mesh_file), process=False)
        raw = np.asarray(mesh.vertices, dtype=np.float64)
        target = np.asarray(vertices, dtype=np.float64)
        if raw.shape != target.shape or len(raw) < 4:
            continue
        design = np.column_stack((raw, np.ones(len(raw))))
        weights, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < 4:
            continue
        residual = np.linalg.norm(design @ weights - target, axis=1).mean()
        if best is None or residual < best[0]:
            matrix = np.eye(4)
            matrix[:3] = weights.T
            best = (float(residual), matrix)
    if best is None:
        raise ValueError(f"No corresponding original/preprocessed vertex arrays in {case_dir}")
    return best


def original_fixed_points(predicted, center, vertices, inverse_transform):
    vertices = np.asarray(vertices, dtype=np.float64)
    _, nearest = cKDTree(vertices).query(predicted + center, k=1)
    snapped = vertices[nearest]
    return (inverse_transform @ np.column_stack((snapped, np.ones(len(snapped)))).T).T[:, :3]
