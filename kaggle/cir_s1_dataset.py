"""Read CIRR metadata and sibling image folders mounted by Kaggle."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard


class KaggleCIRRDataset(CIRRDataset):
    """Read official metadata with colocated or sibling Kaggle image folders."""

    def __init__(self, root: Path, split: Literal["train", "val"]) -> None:
        if split == "train":
            DatasetSplitGuard.assert_trainable("CIRR", root)
        # The Kaggle mirror nests captions under CIRR/cirr and images under CIRR/train or CIRR/dev.
        self.image_roots = (root, root.parent) if root.name == "cirr" else (root,)
        self.file_names: dict[Path, set[str]] = {}
        self.resolved_images: dict[str, str] = {}
        super().__init__(root, split=split, for_training=split == "train")

    def _resolve_image_path(self, rel_path: str) -> str:
        relative = Path(rel_path)
        # The repository loader also calls this with bare reference IDs already mapped in the split.
        if not relative.suffix:
            return self._id_to_path.get(rel_path, str(self.root_dir / relative))
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError(f"Invalid CIRR image path in split: {rel_path}")
        if rel_path in self.resolved_images:
            return self.resolved_images[rel_path]
        for root in self.image_roots:
            parent = root / relative.parent
            if parent not in self.file_names:
                try:
                    with os.scandir(parent) as entries:
                        self.file_names[parent] = {entry.name for entry in entries if entry.is_file()}
                except FileNotFoundError:
                    self.file_names[parent] = set()
            if relative.name in self.file_names[parent]:
                selected = str(parent / relative.name)
                self.resolved_images[rel_path] = selected
                return selected
        return str(self.root_dir / relative)
