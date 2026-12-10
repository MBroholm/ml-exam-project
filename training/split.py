"""Shuffle each class and copy its images into train, validation, and test sets."""

import random
import shutil
from pathlib import Path


def split_dataset(
    source: Path,
    destination: Path,
    seed: int = 42,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[Path, Path, Path]:
    """Create a split in a fresh destination and return its three directories."""
    if not (
        0 < validation_fraction < 1
        and 0 < test_fraction < 1
        and validation_fraction + test_fraction < 1
    ):
        raise ValueError(
            "Split fractions must be positive and leave room for training."
        )

    rng = random.Random(seed)
    # Refuse to mix a new split with files left over from an older split.
    destination.mkdir(parents=True, exist_ok=False)

    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue

        images = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        rng.shuffle(images)

        # Apply the same proportions to each class, rounding down to whole images.
        train_end = int(len(images) * (1 - validation_fraction - test_fraction))
        validation_end = int(len(images) * (1 - test_fraction))
        splits = {
            "train": images[:train_end],
            "validation": images[train_end:validation_end],
            "test": images[validation_end:],
        }

        for split_name, files in splits.items():
            folder = destination / split_name / class_dir.name
            folder.mkdir(parents=True)
            for image in files:
                shutil.copy2(image, folder / image.name)

    return (
        destination / "train",
        destination / "validation",
        destination / "test",
    )

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    source_dir = PROJECT_ROOT / "data" / "downloaded" / "Dataset"
    destination_dir = PROJECT_ROOT / "data" / "split" / "plant-disease-detection"
    split_dataset(source_dir, destination_dir)
