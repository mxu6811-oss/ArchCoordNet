from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from data_load.common import discover_npy_files, read_arch_sample


class TestData(Dataset):
    def __init__(self, file_root: str | Path, manifest: str | Path | None = None):
        self.files = discover_npy_files(file_root, manifest)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, item: int):
        return read_arch_sample(self.files[item], training=False)
