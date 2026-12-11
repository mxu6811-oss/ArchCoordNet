from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from data_load.common import discover_npy_files, read_arch_sample


class TrainData(Dataset):
    def __init__(
        self,
        file_root: str | Path,
        manifest: str | Path | None = None,
        *,
        tooth_drop: bool = True,
        tooth_rotation: bool = True,
        global_rotation: bool = True,
    ):
        self.files = discover_npy_files(file_root, manifest)
        self.tooth_drop = tooth_drop
        self.tooth_rotation = tooth_rotation
        self.global_rotation = global_rotation

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, item: int):
        return read_arch_sample(
            self.files[item],
            training=True,
            tooth_drop=self.tooth_drop,
            tooth_rotation=self.tooth_rotation,
            global_rotation=self.global_rotation,
        )
