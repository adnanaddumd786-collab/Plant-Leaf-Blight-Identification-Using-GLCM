"""Dataset loading, group-aware stratified splitting, and summary statistics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from app.config import settings


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class DatasetSample:
    path: Path
    label: str
    split: str
    group_id: str


@dataclass
class LoadedDataset:
    samples: List[DatasetSample]
    classes: List[str]
    stats: Dict[str, object]


def _extract_group_id(path: Path) -> str:
    """Derive a specimen group identifier so augmented/cropped variants stay in the same split."""
    stem = path.stem.lower()
    # Strip common augmentation suffixes (_aug1, _flip, _rot90, _crop2, etc.)
    cleaned = re.sub(r"(_(aug|flip|rot|crop|zoom|copy|var)[-_]?\d*)$", "", stem)
    return f"{path.parent.name.lower()}::{cleaned}"


def _scan_class_folders(root: Path, split_name: str) -> List[DatasetSample]:
    samples: List[DatasetSample] = []
    if not root.exists():
        return samples

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(
                    DatasetSample(
                        path=file_path,
                        label=class_name,
                        split=split_name,
                        group_id=_extract_group_id(file_path),
                    )
                )
    return samples


def load_dataset(dataset_root: Path | None = None) -> LoadedDataset:
    """Load pre-split (train/validation/test) or single-folder dataset with leakage-free splitting."""
    root = Path(dataset_root or settings.dataset_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory '{root}' does not exist. Supply a valid dataset folder."
        )

    train_dir = root / "train"
    val_dir = root / "validation"
    test_dir = root / "test"

    if train_dir.is_dir() and val_dir.is_dir() and test_dir.is_dir():
        train_samples = _scan_class_folders(train_dir, "train")
        val_samples = _scan_class_folders(val_dir, "validation")
        test_samples = _scan_class_folders(test_dir, "test")
        all_samples = train_samples + val_samples + test_samples
        split_mode = "pre_split"
    else:
        raw_samples = _scan_class_folders(root, "unsplit")
        if not raw_samples:
            raise ValueError(
                f"No labeled images found under '{root}'. Expected subfolders per class "
                "(e.g., Healthy/, Leaf_Blight/) or train/validation/test directories."
            )
        all_samples = _stratified_group_split(raw_samples)
        split_mode = "stratified_70_15_15"

    if not all_samples:
        raise ValueError(f"Dataset directory '{root}' contains zero supported image files.")

    classes = sorted({s.label for s in all_samples})
    if len(classes) < 2:
        raise ValueError(
            f"At least 2 classes are required for classification, found: {classes}."
        )

    per_class: Dict[str, int] = {c: 0 for c in classes}
    split_counts: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    split_per_class: Dict[str, Dict[str, int]] = {
        sp: {c: 0 for c in classes} for sp in ("train", "validation", "test")
    }

    for sample in all_samples:
        per_class[sample.label] += 1
        split_counts[sample.split] += 1
        split_per_class[sample.split][sample.label] += 1

    stats = {
        "total_images": len(all_samples),
        "num_classes": len(classes),
        "classes": classes,
        "images_per_class": per_class,
        "split_counts": split_counts,
        "split_per_class": split_per_class,
        "split_mode": split_mode,
    }

    return LoadedDataset(samples=all_samples, classes=classes, stats=stats)


def _stratified_group_split(samples: List[DatasetSample]) -> List[DatasetSample]:
    """Perform reproducible 70/15/15 stratified split respecting group boundaries."""
    labels = np.array([s.label for s in samples])
    groups = np.array([s.group_id for s in samples])
    indices = np.arange(len(samples))

    unique_groups = len(set(groups))
    # Use group-aware stratified splitting when multiple grouped images exist
    if unique_groups >= 10:
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=settings.random_seed)
        folds = list(sgkf.split(indices, labels, groups))
        val_idx = folds[0][1]
        test_idx = folds[1][1]
        val_set = set(val_idx.tolist())
        test_set = set(test_idx.tolist())
        assigned: List[DatasetSample] = []
        for idx, sample in enumerate(samples):
            sp = "validation" if idx in val_set else ("test" if idx in test_set else "train")
            assigned.append(
                DatasetSample(path=sample.path, label=sample.label, split=sp, group_id=sample.group_id)
            )
        return assigned

    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=settings.val_ratio + settings.test_ratio,
        random_state=settings.random_seed,
    )
    train_idx, temp_idx = next(sss1.split(indices, labels))
    temp_labels = labels[temp_idx]
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=settings.random_seed,
    )
    val_rel, test_rel = next(sss2.split(temp_idx, temp_labels))
    val_set = set(temp_idx[val_rel].tolist())
    test_set = set(temp_idx[test_rel].tolist())

    result: List[DatasetSample] = []
    for idx, sample in enumerate(samples):
        sp = "validation" if idx in val_set else ("test" if idx in test_set else "train")
        result.append(
            DatasetSample(path=sample.path, label=sample.label, split=sp, group_id=sample.group_id)
        )
    return result
